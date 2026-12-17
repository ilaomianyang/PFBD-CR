# -*- coding: utf-8 -*-
"""
Stage 515: Incremental component ablation and hyperparameter sensitivity on V6 networks:
  1. Strict incremental ablation path from pure physical residuals through morphology fusion and spatial gating.
  2. Individual morphology feature ranking across the 13-operator bank added onto the physical residual baseline.
  3. Sensitivity sweeps over fusion weight lambda and spatial neighborhood size |N_s|.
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
OUT_DIR = ROOT / "tables" / "stage515"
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
TEST_OFFSET = 1020001
PRIMARY_FAR = 0.0065


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def eval_score(v_s: np.ndarray, t_s: np.ndarray, v_norm: np.ndarray, t_frame: pd.DataFrame) -> dict:
    th = far_threshold(v_s, v_norm, PRIMARY_FAR)
    obs = t_frame["observation_present"].to_numpy(dtype=bool)
    y = t_frame["is_attack"].astype(bool).to_numpy()
    pred = obs & (t_s >= th)
    m = metrics(y, pred, t_s)
    ev = event_metrics(t_frame, pred)
    return {**m, **ev}


def spatial_residual_k_peers(frame: pd.DataFrame, train_normal: np.ndarray, k_peers: int | None) -> np.ndarray:
    """Compute spatial consensus residual using at most k_peers deterministic peer stations (or all peers if None)."""
    temp_col = "temperature_c" if "temperature_c" in frame.columns else [c for c in frame.columns if "temp" in c.lower()][0]
    tcol = "timestamp" if "timestamp" in frame.columns else [c for c in frame.columns if "time" in c.lower()][0]
    obs = frame["observation_present"].to_numpy(dtype=bool)
    vals = np.where(obs, frame[temp_col].to_numpy(dtype=float), np.nan)
    st_ids = sorted(frame["station_id"].astype(str).unique())

    if k_peers is None or k_peers >= len(st_ids) - 1:
        tmp = pd.DataFrame({"t": frame[tcol].to_numpy(), "v": vals})
        med = tmp.groupby("t", sort=False)["v"].transform("median").to_numpy(dtype=float)
    else:
        # Pivot to (timestamp x station) for fast k-peer median
        piv = pd.DataFrame({"t": frame[tcol].to_numpy(), "s": frame["station_id"].astype(str).to_numpy(), "v": vals})
        wide = piv.pivot(index="t", columns="s", values="v")
        med_cols = {}
        for i, st in enumerate(st_ids):
            others = [s for s in st_ids if s != st]
            chosen = others[:k_peers]
            med_cols[st] = wide[chosen].median(axis=1)
        med_df = pd.DataFrame(med_cols).stack(future_stack=True).rename("med").reset_index()
        med_df.columns = ["t", "s", "med"]
        m = piv.merge(med_df, on=["t", "s"], how="left")
        med = m["med"].to_numpy(dtype=float)

    raw_c = np.where(obs & np.isfinite(med), np.abs(vals - med), 0.0)
    tr = train_normal & obs
    med_c = float(np.nanmedian(raw_c[tr])) if tr.any() else 0.0
    mad_c = max(1.4826 * float(np.nanmedian(np.abs(raw_c[tr] - med_c))) if tr.any() else 0.5, 0.25)
    return np.where(obs, (raw_c - med_c) / mad_c, 0.0)


def main() -> None:
    print("=== Stage 515: Incremental Ablation, Feature Ranking, Lambda & Neighborhood Sensitivity ===")
    frozen = load_json(PROTOCOL_PATH)
    scenarios = {str(row["name"]): row for row in frozen["attack_scenarios"]}

    inc_rows = []
    feat_rows = []
    lam_rows = []
    nbr_rows = []

    for source, protocol_path in PROTOCOLS.items():
        t0 = time.perf_counter()
        protocol = load_json(protocol_path)
        frame = detector_frame(make_frame(source, protocol))
        detectors = fit_detectors(frame, protocol)
        train_normal = (frame["split"].eq("train") & frame["observation_present"]).to_numpy(dtype=bool)

        comp0 = score_components(frame, detectors)
        feat0 = candidate_features(frame, train_normal)
        mat0, _ = feature_matrix(comp0, feat0, train_normal)
        light, _ = fit_lightweight_baselines(frame, mat0, train_normal)
        security, _ = fit_security_baselines(frame, mat0, train_normal)

        for seed in base.SEEDS:
            valid_blocks = base.simbase.make_simulated_blocks(frame, frozen, seed, "valid", VALID_OFFSET)
            test_blocks = base.simbase.make_simulated_blocks(frame, frozen, seed, "test", TEST_OFFSET)
            valid = base.simbase.inject_simulated_attack(frame, valid_blocks, scenarios)
            test = base.simbase.inject_simulated_attack(frame, test_blocks, scenarios)

            v_mask = valid["split"].eq("valid").to_numpy()
            t_mask = test["split"].eq("test").to_numpy()
            v_frame = valid.loc[v_mask].reset_index(drop=True)
            t_frame = test.loc[t_mask].reset_index(drop=True)
            v_norm = (v_frame["observation_present"] & ~v_frame["is_attack"]).to_numpy(dtype=bool)

            v_comp = score_components(valid, detectors)
            t_comp = score_components(test, detectors)
            v_fused, _ = fuse_scores(valid, v_comp)
            t_fused, _ = fuse_scores(test, t_comp)
            v_z = robust_standardize(v_fused, train_normal).to_numpy(dtype=float)[v_mask]
            t_z = robust_standardize(t_fused, train_normal).to_numpy(dtype=float)[t_mask]
            v_feat = candidate_features(valid, train_normal)
            t_feat = candidate_features(test, train_normal)
            v_mat, _ = feature_matrix(v_comp, v_feat, train_normal)
            t_mat, _ = feature_matrix(t_comp, t_feat, train_normal)

            # 1a. Physics_Only (NO morphology!)
            inc_rows.append({"source": source, "seed": seed, "variant": "1_Physics_Only", **eval_score(v_z, t_z, v_norm, t_frame)})

            # 1b. Physics + Selected Morphology (direct incremental gain!)
            selected = select_candidate_stage244(
                "valid_f1", v_z, {k: v[v_mask] for k, v in v_feat.items()}, v_frame, v_norm, PRIMARY_FAR
            )
            key = (str(selected["feature"]), int(selected["window"]))
            w_sel = float(selected["weight"])
            v_pm = (1.0 - w_sel) * v_z + w_sel * v_feat[key][v_mask]
            t_pm = (1.0 - w_sel) * t_z + w_sel * t_feat[key][t_mask]
            inc_rows.append({"source": source, "seed": seed, "variant": "2_Physics_Plus_Morph", "sel_feat": f"{key[0]}_w{key[1]}_lam{w_sel}", **eval_score(v_pm, t_pm, v_norm, t_frame)})

            # 1c. Physics + Morph + EWMA/AR(4) Union
            v_all = {**score_lightweight_baselines(light, v_mat[v_mask]), **score_security_baselines(security, v_frame, v_mat[v_mask])}
            t_all = {**score_lightweight_baselines(light, t_mat[t_mask]), **score_security_baselines(security, t_frame, t_mat[t_mask])}
            th_T = far_threshold(v_pm, v_norm, 0.50 * PRIMARY_FAR)
            th_E = far_threshold(np.asarray(v_all["ewma_deviation"], dtype=float), v_norm, 0.25 * PRIMARY_FAR)
            th_A = far_threshold(np.asarray(v_all["arima_innovation"], dtype=float), v_norm, 0.25 * PRIMARY_FAR)
            obs_t = t_frame["observation_present"].to_numpy(dtype=bool)
            y_t = t_frame["is_attack"].astype(bool).to_numpy()
            pred_u = obs_t & ((t_pm >= th_T) | (np.asarray(t_all["ewma_deviation"], dtype=float) >= th_E) | (np.asarray(t_all["arima_innovation"], dtype=float) >= th_A))
            sc_u = np.maximum.reduce([t_pm / max(th_T, 1e-6), np.asarray(t_all["ewma_deviation"], dtype=float) / max(th_E, 1e-6), np.asarray(t_all["arima_innovation"], dtype=float) / max(th_A, 1e-6)])
            inc_rows.append({"source": source, "seed": seed, "variant": "3_Physics_Morph_Union", **metrics(y_t, pred_u, sc_u), **event_metrics(t_frame, pred_u)})

            # 1d. Spatial Gating ON (omega = 1 - exp(-c^2/2)) vs OFF (omega = 1.0) on the 3 physical components
            c_names = list(v_comp.columns)
            # Standardize each physical component on train_normal
            vz_h = robust_standardize(v_comp.iloc[:, 0], train_normal).to_numpy(dtype=float)[v_mask]
            vz_k = robust_standardize(v_comp.iloc[:, 1], train_normal).to_numpy(dtype=float)[v_mask]
            vz_c = robust_standardize(v_comp.iloc[:, 2], train_normal).to_numpy(dtype=float)[v_mask]
            tz_h = robust_standardize(t_comp.iloc[:, 0], train_normal).to_numpy(dtype=float)[t_mask]
            tz_k = robust_standardize(t_comp.iloc[:, 1], train_normal).to_numpy(dtype=float)[t_mask]
            tz_c = robust_standardize(t_comp.iloc[:, 2], train_normal).to_numpy(dtype=float)[t_mask]

            v_omega = 1.0 - np.exp(-0.5 * (np.maximum(vz_c, 0.0) ** 2))
            t_omega = 1.0 - np.exp(-0.5 * (np.maximum(tz_c, 0.0) ** 2))
            v_gated = (v_omega * vz_h + v_omega * vz_k + vz_c) / 3.0
            t_gated = (t_omega * tz_h + t_omega * tz_k + tz_c) / 3.0
            v_ungated = (vz_h + vz_k + vz_c) / 3.0
            t_ungated = (tz_h + tz_k + tz_c) / 3.0
            inc_rows.append({"source": source, "seed": seed, "variant": "4a_Gating_OFF_Phys", **eval_score(v_ungated, t_ungated, v_norm, t_frame)})
            inc_rows.append({"source": source, "seed": seed, "variant": "4b_Gating_ON_Phys", **eval_score(v_gated, t_gated, v_norm, t_frame)})

            # Run individual feature, lambda, and neighborhood sweeps on first 2 seeds to keep runtime concise
            if seed in base.SEEDS[:2]:
                # 2. Individual morphology features added onto Physics_Only at lambda = 0.50
                for fkey, fv in v_feat.items():
                    v_s = 0.5 * v_z + 0.5 * fv[v_mask]
                    t_s = 0.5 * t_z + 0.5 * t_feat[fkey][t_mask]
                    r = eval_score(v_s, t_s, v_norm, t_frame)
                    feat_rows.append({"source": source, "seed": seed, "feature": f"{fkey[0]}_w{fkey[1]}", **r})

                # 3. Fusion weight lambda sensitivity using selected feature
                for lam in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
                    v_s = (1.0 - lam) * v_z + lam * v_feat[key][v_mask]
                    t_s = (1.0 - lam) * t_z + lam * t_feat[key][t_mask]
                    r = eval_score(v_s, t_s, v_norm, t_frame)
                    lam_rows.append({"source": source, "seed": seed, "lambda": lam, **r})

                # 4. Neighborhood size |N_s| sensitivity (seed 0 only)
                if seed == base.SEEDS[0]:
                    for k_p in [2, 4, 6, None]:
                        vc_k = spatial_residual_k_peers(valid, train_normal, k_p)[v_mask]
                        tc_k = spatial_residual_k_peers(test, train_normal, k_p)[t_mask]
                        vb_k = (vz_h + vz_k + vc_k) / 3.0
                        tb_k = (tz_h + tz_k + tc_k) / 3.0
                        r = eval_score(vb_k, tb_k, v_norm, t_frame)
                        nbr_rows.append({"source": source, "k_peers": "All" if k_p is None else str(k_p), **r})

        print(f"  Finished Stage 515 {source} in {time.perf_counter()-t0:.1f}s", flush=True)

    df_inc = pd.DataFrame(inc_rows)
    df_inc.to_csv(OUT_DIR / "incremental_ablation.csv", index=False)
    print("\n--- Incremental Ablation (20 runs) ---")
    print(df_inc.groupby("variant")[["precision", "recall", "f1", "event_coverage", "false_alarm_rate"]].mean().round(4).to_string())

    df_f = pd.DataFrame(feat_rows)
    df_f.to_csv(OUT_DIR / "individual_morphology_features.csv", index=False)
    print("\n--- Individual Morphology Features Added to Physics_Only (lambda=0.50) ---")
    print(df_f.groupby("feature")[["precision", "recall", "f1", "event_coverage", "false_alarm_rate"]].mean().sort_values("event_coverage", ascending=False).round(4).to_string())

    df_l = pd.DataFrame(lam_rows)
    df_l.to_csv(OUT_DIR / "lambda_sensitivity.csv", index=False)
    print("\n--- Fusion Weight Lambda Sensitivity ---")
    print(df_l.groupby("lambda")[["precision", "recall", "f1", "event_coverage", "false_alarm_rate"]].mean().round(4).to_string())

    df_n = pd.DataFrame(nbr_rows)
    df_n.to_csv(OUT_DIR / "neighborhood_sensitivity.csv", index=False)
    print("\n--- Spatial Neighborhood Size |N_s| Sensitivity ---")
    print(df_n.groupby("k_peers")[["precision", "recall", "f1", "event_coverage", "false_alarm_rate"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
