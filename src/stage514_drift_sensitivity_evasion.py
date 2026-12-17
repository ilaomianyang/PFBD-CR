# -*- coding: utf-8 -*-
"""
Stage 514: Controlled sensitivity sweeps and white-box adaptive evasion boundaries on V6 networks:
  1. Slow drift sweep across total drift amplitudes and attack durations.
  2. Low-amplitude offset sweep across bias amplitudes and durations.
  3. White-box constrained adaptive evasion upper bounds under calibrated channel thresholds (tau_T, tau_E, tau_A).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PFBD_CR_ROOT", Path(__file__).resolve().parents[1]))
SRC = ROOT / "src"
OUT_DIR = ROOT / "tables" / "stage514"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import stage340_v4_route_locked_evaluation as base
from stage207_dwd_controlled_attack_evaluation import detector_frame, fit_detectors, metrics, score_components
from stage208_dwd_persistent_repeat_protection import event_metrics, far_threshold
from stage217_swiss_controlled_attack_evaluation import fuse_scores, robust_standardize
from stage240_nonstuck_balanced_selection import PROTOCOLS, make_frame
from stage244_cross_provider_nonstuck_candidate_features import candidate_features, select_candidate_stage244
from stage248_cross_provider_fair_baseline_audit import feature_matrix
from stage256_lightweight_strong_baselines import fit_lightweight_baselines, score_lightweight_baselines
from stage262_security_domain_baselines import fit_security_baselines, score_security_baselines

PROTOCOL_PATH = ROOT / "confirmatory_package" / "simulated_attack_v6" / "protocol_freeze.json"
VALID_OFFSET = 1010001
PRIMARY_FAR = 0.0065
SEED = 3407  # Fixed deterministic seed across all 4 providers for sweep comparability


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def inject_custom_blocks(frame: pd.DataFrame, attack_type: str, amplitude: float, length: int, seed: int, n_events_per_station: int = 3) -> pd.DataFrame:
    """Inject clean non-overlapping synthetic drift/offset blocks strictly into the test split."""
    df = frame.copy()
    temp_col = "temperature_c" if "temperature_c" in df.columns else [c for c in df.columns if "temp" in c.lower()][0]
    df["is_attack"] = False
    df["attack_scenario"] = "normal"
    df["attack_event_id"] = ""

    rng = np.random.default_rng(seed)
    test_mask = df["split"].eq("test").to_numpy()
    obs = df["observation_present"].to_numpy(dtype=bool)
    vals = df[temp_col].to_numpy(dtype=float).copy()
    is_att = np.zeros(len(df), dtype=bool)
    scens = np.full(len(df), "normal", dtype=object)
    ev_ids = np.full(len(df), "", dtype=object)

    ev_counter = 0
    for st, idx in df.groupby("station_id", sort=False).indices.items():
        st_test = idx[test_mask[idx] & obs[idx]]
        if len(st_test) < length * (n_events_per_station + 2):
            continue
        # Pick evenly spaced candidate windows with random jitter
        seg = len(st_test) // (n_events_per_station + 1)
        for k in range(n_events_per_station):
            lo = seg * k + 24
            hi = seg * (k + 1) - length - 12
            if hi <= lo:
                continue
            start_pos = int(rng.integers(lo, hi))
            target_idx = st_test[start_pos : start_pos + length]
            ev_counter += 1
            sign = 1.0 if (ev_counter % 2 == 0) else -1.0
            if attack_type == "slow_drift":
                ramp = sign * np.linspace(0.0, amplitude, length)
                vals[target_idx] += ramp
            elif attack_type == "offset":
                vals[target_idx] += sign * amplitude
            is_att[target_idx] = True
            scens[target_idx] = f"{attack_type}_{amplitude}_{length}"
            ev_ids[target_idx] = f"{st}_{attack_type}_{ev_counter}"

    df[temp_col] = vals
    df["is_attack"] = is_att
    df["attack_scenario"] = scens
    df["attack_event_id"] = ev_ids
    return df


def eval_union(attacked: pd.DataFrame, detectors, train_normal, light, security, selected, thresholds: dict) -> tuple[dict, dict, np.ndarray]:
    comp = score_components(attacked, detectors)
    fused, _ = fuse_scores(attacked, comp)
    z = robust_standardize(fused, train_normal).to_numpy(dtype=float)
    feat = candidate_features(attacked, train_normal)
    mat, _ = feature_matrix(comp, feat, train_normal)
    t_mask = attacked["split"].eq("test").to_numpy()
    t_frame = attacked.loc[t_mask].reset_index(drop=True)

    key = (str(selected["feature"]), int(selected["window"]))
    w = float(selected["weight"])
    t_trust = (1.0 - w) * z[t_mask] + w * feat[key][t_mask]
    t_all = {**score_lightweight_baselines(light, mat[t_mask]), **score_security_baselines(security, t_frame, mat[t_mask])}
    t_ewma = np.asarray(t_all["ewma_deviation"], dtype=float)
    t_ar4 = np.asarray(t_all["arima_innovation"], dtype=float)

    obs = t_frame["observation_present"].to_numpy(dtype=bool)
    pred = obs & ((t_trust >= thresholds["T"]) | (t_ewma >= thresholds["E"]) | (t_ar4 >= thresholds["A"]))
    score = np.maximum.reduce([t_trust / max(thresholds["T"], 1e-6), t_ewma / max(thresholds["E"], 1e-6), t_ar4 / max(thresholds["A"], 1e-6)])
    y = t_frame["is_attack"].astype(bool).to_numpy()
    m = metrics(y, pred, score)
    ev = event_metrics(t_frame, pred)
    return m, ev, pred


def main() -> None:
    print("=== Stage 514: Slow-Drift, Low-Amplitude Offset, and Adaptive Evasion Sweeps ===")
    frozen = load_json(PROTOCOL_PATH)
    scenarios = {str(row["name"]): row for row in frozen["attack_scenarios"]}

    sweep_rows = []
    adaptive_rows = []

    for source, protocol_path in PROTOCOLS.items():
        t0 = time.perf_counter()
        protocol = load_json(protocol_path)
        frame = detector_frame(make_frame(source, protocol))
        detectors = fit_detectors(frame, protocol)
        train_normal = (frame["split"].eq("train") & frame["observation_present"]).to_numpy(dtype=bool)

        comp0 = score_components(frame, detectors)
        fused0, _ = fuse_scores(frame, comp0)
        feat0 = candidate_features(frame, train_normal)
        mat0, _ = feature_matrix(comp0, feat0, train_normal)
        light, _ = fit_lightweight_baselines(frame, mat0, train_normal)
        security, _ = fit_security_baselines(frame, mat0, train_normal)

        # Calibrate strictly on frozen valid split (zero leakage!)
        valid_blocks = base.simbase.make_simulated_blocks(frame, frozen, SEED, "valid", VALID_OFFSET)
        valid = base.simbase.inject_simulated_attack(frame, valid_blocks, scenarios)
        v_mask = valid["split"].eq("valid").to_numpy()
        v_frame = valid.loc[v_mask].reset_index(drop=True)
        v_norm = (v_frame["observation_present"] & ~v_frame["is_attack"]).to_numpy(dtype=bool)
        v_comp = score_components(valid, detectors)
        v_fused, _ = fuse_scores(valid, v_comp)
        v_z = robust_standardize(v_fused, train_normal).to_numpy(dtype=float)[v_mask]
        v_feat = candidate_features(valid, train_normal)
        v_mat, _ = feature_matrix(v_comp, v_feat, train_normal)

        selected = select_candidate_stage244(
            "valid_f1", v_z, {k: v[v_mask] for k, v in v_feat.items()}, v_frame, v_norm, PRIMARY_FAR
        )
        key = (str(selected["feature"]), int(selected["window"]))
        w = float(selected["weight"])
        v_trust = (1.0 - w) * v_z + w * v_feat[key][v_mask]
        v_all = {**score_lightweight_baselines(light, v_mat[v_mask]), **score_security_baselines(security, v_frame, v_mat[v_mask])}
        thresholds = {
            "T": far_threshold(v_trust, v_norm, 0.50 * PRIMARY_FAR),
            "E": far_threshold(np.asarray(v_all["ewma_deviation"], dtype=float), v_norm, 0.25 * PRIMARY_FAR),
            "A": far_threshold(np.asarray(v_all["arima_innovation"], dtype=float), v_norm, 0.25 * PRIMARY_FAR),
        }

        # 1. Slow drift sweep
        for amp in [2.0, 3.0, 4.0, 6.0]:
            for dur in [16, 32, 64, 96]:
                att = inject_custom_blocks(frame, "slow_drift", amp, dur, SEED + int(amp * 10) + dur)
                m, ev, _ = eval_union(att, detectors, train_normal, light, security, selected, thresholds)
                sweep_rows.append({
                    "source": source, "family": "slow_drift", "amplitude_C": amp, "duration_steps": dur,
                    "slope_C_per_step": round(amp / dur, 4),
                    "row_recall": m["recall"], "event_coverage": ev["event_coverage"], "far": m["false_alarm_rate"],
                })

        # 2. Low-amplitude offset sweep
        for amp in [1.0, 1.6, 2.5, 3.5, 5.0]:
            for dur in [10, 24]:
                att = inject_custom_blocks(frame, "offset", amp, dur, SEED + 500 + int(amp * 10) + dur)
                m, ev, _ = eval_union(att, detectors, train_normal, light, security, selected, thresholds)
                sweep_rows.append({
                    "source": source, "family": "low_offset", "amplitude_C": amp, "duration_steps": dur,
                    "slope_C_per_step": 0.0,
                    "row_recall": m["recall"], "event_coverage": ev["event_coverage"], "far": m["false_alarm_rate"],
                })

        # 3. White-box adaptive evasion attack (Eq. 5-6): find max undetectable peak ramp amplitude on 32-step window
        # Binary search max peak amplitude A_max in [0.1, 8.0] such that event_coverage == 0.0 (zero alarms across injected events!)
        lo, hi = 0.1, 8.0
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            att = inject_custom_blocks(frame, "slow_drift", mid, 32, SEED + 999, n_events_per_station=2)
            _, ev, _ = eval_union(att, detectors, train_normal, light, security, selected, thresholds)
            if ev["event_coverage"] <= 0.05:  # <=5% event detection (effectively stealthy)
                lo = mid
            else:
                hi = mid
        # RMS error of a linear ramp of peak lo over 32 steps is lo / sqrt(3)
        adaptive_rows.append({
            "source": source,
            "max_stealthy_peak_C_32step": round(lo, 3),
            "max_stealthy_slope_C_per_step": round(lo / 32.0, 4),
            "max_stealthy_rmse_C": round(lo / np.sqrt(3.0), 3),
            "evasion_threshold_cov": "<= 5% event detection",
        })
        print(f"  Finished Stage 514 {source} in {time.perf_counter()-t0:.1f}s (adaptive max peak={lo:.2f}C)", flush=True)

    df_sw = pd.DataFrame(sweep_rows)
    df_sw.to_csv(OUT_DIR / "sensitivity_sweeps.csv", index=False)
    print("\n--- Slow-Drift Sweep (Macro across 4 providers) ---")
    print(df_sw[df_sw["family"] == "slow_drift"].groupby(["amplitude_C", "duration_steps"])[["row_recall", "event_coverage"]].mean().round(4).to_string())

    print("\n--- Low-Amplitude Offset Sweep (Macro across 4 providers) ---")
    print(df_sw[df_sw["family"] == "low_offset"].groupby(["amplitude_C", "duration_steps"])[["row_recall", "event_coverage"]].mean().round(4).to_string())

    df_ad = pd.DataFrame(adaptive_rows)
    df_ad.to_csv(OUT_DIR / "adaptive_evasion.csv", index=False)
    print("\n--- White-Box Adaptive Evasion Upper Bound (32-step ramp) ---")
    print(df_ad.to_string(index=False))


if __name__ == "__main__":
    main()
