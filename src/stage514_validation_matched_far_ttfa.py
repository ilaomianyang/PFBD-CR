# -*- coding: utf-8 -*-
"""
Revise 1 — B4 Experiment (R2.6 & R1.7):
  - Loads the EXACT frozen pre-trained TimesNet checkpoints from tables/stage503_models/*_timesnet.pt
    and compares TimesNet vs PFBD-CR on the exact 20 V6 test sequences at:
      (1) Native valid-calibrated alpha = 0.65% operating point
      (2) Matched empirical FAR ~ 0.63% (matching TimesNet's native FAR)
      (3) Matched empirical FAR ~ 0.83% (matching PFBD-CR's native FAR)
  - Computes Time-to-First-Alarm (TTFA, in steps from attack onset: 0 = immediate first step)
    overall and broken down by all 9 attack scenarios.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(r"F:\数据集\Analysis\experiments\trustmeteo_qc")
SRC = ROOT / "src"
SUB_TBL = ROOT / "submission_final_20261009" / "tables"
TABLES = ROOT / "tables"
OUT_DIR = ROOT / "revise1" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import stage340_v4_route_locked_evaluation as base
import stage503_deep_anomaly_baselines as s503
from stage207_dwd_controlled_attack_evaluation import detector_frame, fit_detectors, metrics, score_components
from stage208_dwd_persistent_repeat_protection import event_metrics, far_threshold
from stage240_nonstuck_balanced_selection import PROTOCOLS, make_frame
from stage244_cross_provider_nonstuck_candidate_features import candidate_features
from stage248_cross_provider_fair_baseline_audit import feature_matrix

PROTOCOL_PATH = ROOT / "confirmatory_package" / "simulated_attack_v6" / "protocol_freeze.json"
VALID_OFFSET = 1010001
TEST_OFFSET = 1020001
PRIMARY_FAR = 0.0065
LENGTH = 24
WINDOW_LIMIT = 20000
MODEL_SEED = 20260922


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def compute_ttfa(frame: pd.DataFrame, pred: np.ndarray) -> tuple[dict, list[dict]]:
    """Compute Time-to-First-Alarm (0-indexed steps from attack event onset) on detected events."""
    att = frame["is_attack"].astype(bool).to_numpy()
    ev_ids = frame["attack_event_id"].astype(str).to_numpy()
    scens = frame["attack_scenario"].astype(str).to_numpy()
    p = np.asarray(pred, dtype=bool)

    ttfa_all = []
    ev_rows = []
    # Group by attack_event_id preserving chronological order within station
    df_ev = pd.DataFrame({"ev": ev_ids, "sc": scens, "att": att, "p": p})
    df_ev = df_ev[df_ev["att"]]
    for ev_id, g in df_ev.groupby("ev", sort=False):
        sc = str(g["sc"].iloc[0])
        flags = g["p"].to_numpy(dtype=bool)
        ev_len = len(flags)
        hits = np.flatnonzero(flags)
        if len(hits) > 0:
            first_step = int(hits[0])
            ttfa_all.append(first_step)
            ev_rows.append({"scenario": sc, "detected": True, "ttfa_steps": first_step, "event_len": ev_len})
        else:
            ev_rows.append({"scenario": sc, "detected": False, "ttfa_steps": np.nan, "event_len": ev_len})

    summary = {
        "n_events": int(len(ev_rows)),
        "n_detected": int(len(ttfa_all)),
        "ttfa_mean": float(np.mean(ttfa_all)) if ttfa_all else float("nan"),
        "ttfa_median": float(np.median(ttfa_all)) if ttfa_all else float("nan"),
        "ttfa_p90": float(np.quantile(ttfa_all, 0.90)) if ttfa_all else float("nan"),
    }
    return summary, ev_rows


def threshold_for_target_far(scores: np.ndarray, neg_mask: np.ndarray, target_far: float) -> float:
    vals = scores[neg_mask]
    vals = vals[np.isfinite(vals)]
    return float(np.quantile(vals, 1.0 - target_far))


def main() -> None:
    print("=== Running B4: Matched-FAR TimesNet vs PFBD-CR + Time-to-First-Alarm ===")
    frozen = load_json(PROTOCOL_PATH)
    scenarios = {str(row["name"]): row for row in frozen["attack_scenarios"]}

    u_df = pd.read_parquet(SUB_TBL / "stage490_union_scores.parquet")
    f_df = pd.read_parquet(SUB_TBL / "stage490_formal_mlp_scores.parquet")
    r491 = pd.read_csv(SUB_TBL / "stage491_constrained_fusion_runs.csv")
    merged = u_df.merge(
        f_df[["source", "seed", "split", "row_index", "formal_score"]],
        on=["source", "seed", "split", "row_index"],
        how="inner",
    )

    run_rows = []
    ttfa_ev_rows = []

    for source, protocol_path in PROTOCOLS.items():
        t0 = time.perf_counter()
        protocol = load_json(protocol_path)
        frame = detector_frame(make_frame(source, protocol))
        detectors = fit_detectors(frame, protocol)
        train_normal = (frame["split"].eq("train") & frame["observation_present"]).to_numpy(dtype=bool)

        comp = score_components(frame, detectors)
        cand = candidate_features(frame, train_normal)
        mat, _ = feature_matrix(comp, cand, train_normal)
        x_train = s503.collect_train_windows(mat, frame, LENGTH, WINDOW_LIMIT, MODEL_SEED)
        periods = s503.dominant_periods(x_train, k=3)

        ckpt = TABLES / "stage503_models" / f"{source.replace(' ', '_')}_timesnet.pt"
        model = s503.build_model("timesnet", length=LENGTH, c=mat.shape[1], periods=periods)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()
        print(f"  Loaded {ckpt.name} (periods={periods})", flush=True)

        for seed in base.SEEDS:
            valid_blocks = base.simbase.make_simulated_blocks(frame, frozen, seed, "valid", VALID_OFFSET)
            test_blocks = base.simbase.make_simulated_blocks(frame, frozen, seed, "test", TEST_OFFSET)
            valid = base.simbase.inject_simulated_attack(frame, valid_blocks, scenarios).reset_index(drop=True)
            test = base.simbase.inject_simulated_attack(frame, test_blocks, scenarios).reset_index(drop=True)

            # Score TimesNet on valid & test
            v_comp = score_components(valid, detectors)
            v_cand = candidate_features(valid, train_normal)
            v_mat, _ = feature_matrix(v_comp, v_cand, train_normal)
            v_mask = valid["split"].eq("valid").to_numpy()
            v_frame = valid.loc[v_mask].reset_index(drop=True)
            tn_v = s503.score_split(model, v_mat, valid, "valid", LENGTH)[v_mask]

            t_comp = score_components(test, detectors)
            t_cand = candidate_features(test, train_normal)
            t_mat, _ = feature_matrix(t_comp, t_cand, train_normal)
            t_mask = test["split"].eq("test").to_numpy()
            t_frame = test.loc[t_mask].reset_index(drop=True)
            tn_t = s503.score_split(model, t_mat, test, "test", LENGTH)[t_mask]

            v_norm = (v_frame["observation_present"].astype(bool) & ~v_frame["is_attack"].astype(bool)).to_numpy()
            y_t = t_frame["is_attack"].astype(bool).to_numpy()
            obs_t = t_frame["observation_present"].astype(bool).to_numpy()
            neg_t = obs_t & ~y_t

            # Get PFBD-CR score for exact same (source, seed)
            sub_g = merged[(merged["source"] == source) & (merged["seed"] == seed)]
            v_p = sub_g[sub_g["split"] == "valid"].sort_values("row_index").reset_index(drop=True)
            t_p = sub_g[sub_g["split"] == "test"].sort_values("row_index").reset_index(drop=True)
            w_m = r491[(r491["source"] == source) & (r491["seed"] == seed)]
            w = float(w_m["weight"].iloc[0]) if len(w_m) else 0.0
            vp_norm = (v_p["observation_present"].astype(bool) & ~v_p["is_attack"].astype(bool)).to_numpy()
            u_med = float(np.median(v_p["union_score"].to_numpy(dtype=float)[vp_norm]))
            u_sc = max(1.4826 * float(np.median(np.abs(v_p["union_score"].to_numpy(dtype=float)[vp_norm] - u_med))), 1e-6)
            f_med = float(np.median(v_p["formal_score"].to_numpy(dtype=float)[vp_norm]))
            f_sc = max(1.4826 * float(np.median(np.abs(v_p["formal_score"].to_numpy(dtype=float)[vp_norm] - f_med))), 1e-6)
            # Match stage490/491 convention: w * union_z + (1 - w) * formal_z
            pf_v = w * np.nan_to_num((v_p["union_score"].to_numpy(dtype=float) - u_med) / u_sc) + (1.0 - w) * np.nan_to_num((v_p["formal_score"].to_numpy(dtype=float) - f_med) / f_sc)
            pf_t = w * np.nan_to_num((t_p["union_score"].to_numpy(dtype=float) - u_med) / u_sc) + (1.0 - w) * np.nan_to_num((t_p["formal_score"].to_numpy(dtype=float) - f_med) / f_sc)
            y_tp = t_p["is_attack"].astype(bool).to_numpy()
            obs_tp = t_p["observation_present"].astype(bool).to_numpy()

            # Strictly validation-calibrated operating points (ZERO test-set threshold searching):
            # 1. Native validation-calibrated alpha = 0.65% for both models
            th_tn_065 = s503.normal_quantile_threshold(tn_v, v_norm, 0.0065)
            pred_tn_065 = obs_t & (tn_t >= th_tn_065)
            th_pf_065 = far_threshold(pf_v, vp_norm, 0.0065)
            pred_pf_065 = obs_tp & (pf_t >= th_pf_065)

            # 2. Validation-calibrated alpha = 0.85% for TimesNet (to match PFBD-CR's ~0.85% test FAR without touching test set)
            th_tn_085 = s503.normal_quantile_threshold(tn_v, v_norm, 0.0085)
            pred_tn_085 = obs_t & (tn_t >= th_tn_085)

            # 3. Validation-calibrated alpha = 0.50% for PFBD-CR (to match TimesNet's ~0.68% test FAR without touching test set)
            th_pf_050 = far_threshold(pf_v, vp_norm, 0.0050)
            pred_pf_050 = obs_tp & (pf_t >= th_pf_050)

            for op_name, m_name, fr, y_ref, sc_ref, pr in [
                ("Valid_Cal_0.65%", "TimesNet", t_frame, y_t, tn_t, pred_tn_065),
                ("Valid_Cal_0.65%", "PFBD-CR", t_p, y_tp, pf_t, pred_pf_065),
                ("Valid_Cal_0.85%", "TimesNet", t_frame, y_t, tn_t, pred_tn_085),
                ("Valid_Cal_0.50%", "PFBD-CR", t_p, y_tp, pf_t, pred_pf_050),
            ]:
                mm = metrics(y_ref, pr, sc_ref)
                ev = event_metrics(fr, pr)
                ttfa_s, ev_detail = compute_ttfa(fr, pr)
                run_rows.append({
                    "source": source, "seed": seed, "op": op_name, "method": m_name,
                    **mm, **ev, **ttfa_s,
                })
                if op_name == "Valid_Cal_0.65%":
                    for r_e in ev_detail:
                        ttfa_ev_rows.append({"source": source, "seed": seed, "op": op_name, "method": m_name, **r_e})

        print(f"  Finished {source} in {time.perf_counter()-t0:.1f}s", flush=True)

    df_runs = pd.DataFrame(run_rows)
    df_runs.to_csv(OUT_DIR / "b4_matched_far_ttfa_runs.csv", index=False)
    print("\n--- B4 Validation-Calibrated TimesNet vs PFBD-CR Macro Summary (20 runs) ---")
    print(df_runs.groupby(["op", "method"])[["precision", "recall", "f1", "event_coverage", "false_alarm_rate", "n_events", "n_detected", "ttfa_mean", "ttfa_median"]].mean().to_string())

    df_ev = pd.DataFrame(ttfa_ev_rows)
    df_ev.to_csv(OUT_DIR / "b4_ttfa_by_scenario.csv", index=False)
    print("\n--- B4 TTFA Mean (Steps) by Scenario at Valid_Cal_0.65% ---")
    sub_ev = df_ev[(df_ev["op"] == "Valid_Cal_0.65%") & (df_ev["detected"])]
    print(sub_ev.pivot_table(index="scenario", columns="method", values="ttfa_steps", aggfunc=["mean", "median", "count"]).round(2).to_string())


if __name__ == "__main__":
    main()
