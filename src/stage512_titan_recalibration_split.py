# -*- coding: utf-8 -*-
"""
Stage 512: Operational QC comparison, causal rolling recalibration, and split calibration verification:
  1. Quantitative comparison with TITAN-style operational spatial QC (persistence, spatial buddy check, step, range).
  2. Strictly causal 14-day and 30-day rolling recalibration across KNMI and all four networks, plus station/network/pooled FAR scope.
  3. Split calibration (V0^(1) for channel scales, V0^(2) for unified threshold) with empirical mixing decay verification.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PFBD_CR_ROOT", Path(__file__).resolve().parents[1]))
SRC = ROOT / "src"
SUB_TBL = ROOT / "submission_final_20261009" / "tables"
OUT_DIR = ROOT / "tables" / "stage512"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import stage340_v4_route_locked_evaluation as base
from stage207_dwd_controlled_attack_evaluation import (
    detector_frame,
    fit_detectors,
    metrics,
    score_components,
)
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


def compute_titan_scores(frame: pd.DataFrame, train_normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Faithful TITAN-style operational meteorological QC detector (Lussana et al., 2018; Båserud et al., 2020):
      1. Climatological range check ([-45, +50] C)
      2. Persistence / dip-repeat check (run length of identical readings >= 6 steps)
      3. Temporal step-change / spike check (|Delta x| / MAD_train)
      4. Spatial Consistency Test / buddy check (|x_s - med_{j in N_s} x_j| / MAD_spatial_train)
    Returns:
      - titan_score: continuous max-standardized anomaly score (calibrated at alpha=0.65% for fair comparison)
      - titan_rule_flag: binary flag under fixed operational heuristic thresholds (|step_z|>=5 or |sct_z|>=4 or run>=6 or out-of-range)
    """
    n = len(frame)
    temp_col = "temperature_c" if "temperature_c" in frame.columns else [c for c in frame.columns if "temp" in c.lower()][0]
    vals = frame[temp_col].to_numpy(dtype=float)
    obs = frame["observation_present"].to_numpy(dtype=bool)
    st_ids = frame["station_id"].astype(str).to_numpy()

    # 1. Range check
    range_violation = np.where(obs & ((vals < -45.0) | (vals > 50.0)), 10.0, 0.0)

    # 2. Temporal step & persistence run length per station
    step_abs = np.zeros(n, dtype=float)
    run_len = np.zeros(n, dtype=float)
    df_tmp = pd.DataFrame({"st": st_ids, "v": vals, "obs": obs})
    for st, idx in df_tmp.groupby("st", sort=False).indices.items():
        v = vals[idx]
        o = obs[idx]
        dv = np.zeros(len(v), dtype=float)
        rl = np.zeros(len(v), dtype=float)
        cur_run = 0
        prev_v = np.nan
        for k in range(len(v)):
            if not o[k] or not np.isfinite(v[k]):
                cur_run = 0
                prev_v = np.nan
                continue
            if np.isfinite(prev_v):
                d = abs(v[k] - prev_v)
                dv[k] = d
                if d <= 1e-9:
                    cur_run += 1
                else:
                    cur_run = 1
            else:
                cur_run = 1
            rl[k] = cur_run
            prev_v = v[k]
        step_abs[idx] = dv
        run_len[idx] = rl

    # 3. Spatial consistency (SCT / buddy check): deviation from contemporaneous peer median
    tcol = "timestamp" if "timestamp" in frame.columns else [c for c in frame.columns if "time" in c.lower()][0]
    tmp_sp = pd.DataFrame({"t": frame[tcol].to_numpy(), "v": np.where(obs, vals, np.nan)})
    peer_med = tmp_sp.groupby("t", sort=False)["v"].transform("median").to_numpy(dtype=float)
    peer_cnt = tmp_sp.groupby("t", sort=False)["v"].transform("count").to_numpy(dtype=int)
    sct_abs = np.where((peer_cnt >= 2) & obs & np.isfinite(peer_med), np.abs(vals - peer_med), 0.0)

    # Fit robust scales strictly on train_normal
    tr = train_normal & obs
    med_step = float(np.nanmedian(step_abs[tr])) if tr.any() else 0.0
    mad_step = max(float(1.4826 * np.nanmedian(np.abs(step_abs[tr] - med_step))) if tr.any() else 0.5, 0.25)
    z_step = np.where(obs, np.maximum(0.0, (step_abs - med_step) / mad_step), 0.0)

    med_sct = float(np.nanmedian(sct_abs[tr])) if tr.any() else 0.0
    mad_sct = max(float(1.4826 * np.nanmedian(np.abs(sct_abs[tr] - med_sct))) if tr.any() else 0.5, 0.25)
    z_sct = np.where(obs, np.maximum(0.0, (sct_abs - med_sct) / mad_sct), 0.0)

    med_run = float(np.nanmedian(run_len[tr])) if tr.any() else 1.0
    mad_run = max(float(1.4826 * np.nanmedian(np.abs(run_len[tr] - med_run))) if tr.any() else 1.0, 1.0)
    z_run = np.where(obs, np.maximum(0.0, (run_len - med_run) / mad_run), 0.0)

    # Continuous TITAN composite score (max of standardized range, persistence, step, spatial)
    titan_score = np.maximum.reduce([range_violation, z_step, z_sct, z_run])
    # Fixed operational heuristic rule (classic TITAN/WMO defaults: step>=5 sigma, SCT>=4 sigma, persist>=6 steps, or range)
    titan_rule_flag = obs & ((range_violation > 0) | (z_step >= 5.0) | (z_sct >= 4.0) | (run_len >= 6.0))
    return titan_score, titan_rule_flag


def run_titan_and_split_calibration() -> None:
    print("=== Stage 512a: TITAN Operational QC & Split Calibration Mixing Audit ===")
    frozen = load_json(PROTOCOL_PATH)
    scenarios = {str(row["name"]): row for row in frozen["attack_scenarios"]}

    titan_rows = []
    split_cal_rows = []
    mixing_rows = []

    for source, protocol_path in PROTOCOLS.items():
        t0 = time.perf_counter()
        protocol = load_json(protocol_path)
        frame = detector_frame(make_frame(source, protocol))
        detectors = fit_detectors(frame, protocol)
        train_normal = (frame["split"].eq("train") & frame["observation_present"]).to_numpy(dtype=bool)

        components = score_components(frame, detectors)
        fused, _ = fuse_scores(frame, components)
        base_features = candidate_features(frame, train_normal)
        matrix, _ = feature_matrix(components, base_features, train_normal)
        light, _ = fit_lightweight_baselines(frame, matrix, train_normal)
        security, _ = fit_security_baselines(frame, matrix, train_normal)

        for seed in base.SEEDS:
            valid_blocks = base.simbase.make_simulated_blocks(frame, frozen, seed, "valid", VALID_OFFSET)
            test_blocks = base.simbase.make_simulated_blocks(frame, frozen, seed, "test", TEST_OFFSET)
            valid = base.simbase.inject_simulated_attack(frame, valid_blocks, scenarios)
            test = base.simbase.inject_simulated_attack(frame, test_blocks, scenarios)

            valid_mask = valid["split"].eq("valid").to_numpy(dtype=bool)
            test_mask = test["split"].eq("test").to_numpy(dtype=bool)
            valid_frame = valid.loc[valid_mask].reset_index(drop=True)
            test_frame = test.loc[test_mask].reset_index(drop=True)
            normal_v = (valid_frame["observation_present"] & ~valid_frame["is_attack"]).to_numpy(dtype=bool)
            y_test = test_frame["is_attack"].astype(bool).to_numpy()
            obs_test = test_frame["observation_present"].to_numpy(dtype=bool)

            # --- TITAN Operational Spatial QC ---
            titan_v_score, _ = compute_titan_scores(valid, train_normal)
            titan_t_score, titan_t_rule = compute_titan_scores(test, train_normal)
            tv = titan_v_score[valid_mask]
            tt = titan_t_score[test_mask]
            t_rule = titan_t_rule[test_mask]

            # (a) Calibrated TITAN at alpha = 0.65%
            th_titan = far_threshold(tv, normal_v, PRIMARY_FAR)
            pred_cal = obs_test & (tt >= th_titan)
            m_cal = metrics(y_test, pred_cal, tt)
            ev_cal = event_metrics(test_frame, pred_cal)
            titan_rows.append({"source": source, "seed": seed, "variant": "TITAN_Calibrated_0.65%", **m_cal, **ev_cal})

            # (b) Operational Heuristic TITAN (fixed thresholds)
            m_heur = metrics(y_test, t_rule, tt)
            ev_heur = event_metrics(test_frame, t_rule)
            titan_rows.append({"source": source, "seed": seed, "variant": "TITAN_Heuristic_Default", **m_heur, **ev_heur})

            # --- Split Calibration (V0^(1) for channel scales, V0^(2) for unified tau_U) ---
            v_comp = score_components(valid, detectors)
            t_comp = score_components(test, detectors)
            v_fused, _ = fuse_scores(valid, v_comp)
            t_fused, _ = fuse_scores(test, t_comp)
            v_z = robust_standardize(v_fused, train_normal).to_numpy(dtype=float)[valid_mask]
            t_z = robust_standardize(t_fused, train_normal).to_numpy(dtype=float)[test_mask]
            v_feat = candidate_features(valid, train_normal)
            t_feat = candidate_features(test, train_normal)
            v_mat, _ = feature_matrix(v_comp, v_feat, train_normal)
            t_mat, _ = feature_matrix(t_comp, t_feat, train_normal)

            selected = select_candidate_stage244(
                "valid_f1",
                v_z,
                {k: v[valid_mask] for k, v in v_feat.items()},
                valid_frame,
                normal_v,
                PRIMARY_FAR,
            )
            key = (str(selected["feature"]), int(selected["window"]))
            t_trust = (1.0 - float(selected["weight"])) * t_z + float(selected["weight"]) * t_feat[key][test_mask]
            v_trust = (1.0 - float(selected["weight"])) * v_z + float(selected["weight"]) * v_feat[key][valid_mask]

            v_light = score_lightweight_baselines(light, v_mat[valid_mask])
            t_light = score_lightweight_baselines(light, t_mat[test_mask])
            v_sec = score_security_baselines(security, valid_frame, v_mat[valid_mask])
            t_sec = score_security_baselines(security, test_frame, t_mat[test_mask])
            v_all = {**v_light, **v_sec}
            t_all = {**t_light, **t_sec}

            # Channel raw scores: T = trust_valid_f1, E = ewma_deviation, A = arima_innovation
            v_ch = {
                "T": v_trust,
                "E": np.asarray(v_all["ewma_deviation"], dtype=float),
                "A": np.asarray(v_all["arima_innovation"], dtype=float),
            }
            t_ch = {
                "T": t_trust,
                "E": np.asarray(t_all["ewma_deviation"], dtype=float),
                "A": np.asarray(t_all["arima_innovation"], dtype=float),
            }

            # Chronological split of valid_frame into V0^(1) (first 50% time) & V0^(2) (second 50% time)
            tcol = "timestamp" if "timestamp" in valid_frame.columns else [c for c in valid_frame.columns if "time" in c.lower()][0]
            ts_v = pd.to_datetime(valid_frame[tcol])
            t_mid = ts_v.quantile(0.5)
            v1_norm = normal_v & (ts_v <= t_mid).to_numpy()
            v2_norm = normal_v & (ts_v > t_mid).to_numpy()

            # (1) Single-split pivotal calibration (original): tau_j^0 and tau_U both on full normal_v
            tau0_full = {}
            for ch, b in (("T", 0.50 * PRIMARY_FAR), ("E", 0.25 * PRIMARY_FAR), ("A", 0.25 * PRIMARY_FAR)):
                q = float(np.nanquantile(v_ch[ch][normal_v], 1.0 - b))
                tau0_full[ch] = max(q, 1e-6)
            aU_v_full = np.maximum.reduce([v_ch[c] / tau0_full[c] for c in ("T", "E", "A")])
            aU_t_full = np.maximum.reduce([t_ch[c] / tau0_full[c] for c in ("T", "E", "A")])
            tauU_full = far_threshold(aU_v_full, normal_v, PRIMARY_FAR)
            pred_full = obs_test & (aU_t_full >= tauU_full)
            mf = metrics(y_test, pred_full, aU_t_full)
            ef = event_metrics(test_frame, pred_full)
            split_cal_rows.append({"source": source, "seed": seed, "calib_mode": "SingleSplit_FullV0", "n_cal": int(normal_v.sum()), **mf, **ef})

            # (2) Split Calibration: tau_j^0 on V0^(1), tau_U on V0^(2) (strictly zero in-sample reuse!)
            tau0_s1 = {}
            for ch, b in (("T", 0.50 * PRIMARY_FAR), ("E", 0.25 * PRIMARY_FAR), ("A", 0.25 * PRIMARY_FAR)):
                q = float(np.nanquantile(v_ch[ch][v1_norm], 1.0 - b))
                tau0_s1[ch] = max(q, 1e-6)
            aU_v2 = np.maximum.reduce([v_ch[c] / tau0_s1[c] for c in ("T", "E", "A")])
            aU_t_s = np.maximum.reduce([t_ch[c] / tau0_s1[c] for c in ("T", "E", "A")])
            tauU_s2 = far_threshold(aU_v2, v2_norm, PRIMARY_FAR)
            pred_split = obs_test & (aU_t_s >= tauU_s2)
            ms = metrics(y_test, pred_split, aU_t_s)
            es = event_metrics(test_frame, pred_split)
            split_cal_rows.append({"source": source, "seed": seed, "calib_mode": "SplitCalib_V01_V02", "n_cal": int(v2_norm.sum()), **ms, **es})

            # Empirical autocorrelation decay & Yu-1994 block bound on first seed per provider
            if seed == base.SEEDS[0]:
                # compute lag-k autocorrelation of indicator I[aU >= tauU_full] on clean valid rows per station
                ind = (aU_v_full >= tauU_full).astype(float)
                acfs = {lag: [] for lag in [1, 2, 3, 6, 12, 24]}
                for st, idx in valid_frame.groupby("station_id", sort=False).indices.items():
                    s_ind = ind[idx][normal_v[idx]]
                    if len(s_ind) < 100 or np.std(s_ind) < 1e-12:
                        continue
                    s_c = s_ind - np.mean(s_ind)
                    denom = float(np.dot(s_c, s_c))
                    for lag in acfs:
                        if len(s_c) > lag:
                            acfs[lag].append(float(np.dot(s_c[:-lag], s_c[lag:]) / denom))
                row_mix = {"source": source, "n_valid_clean": int(normal_v.sum())}
                tau_int_est = 1.0
                for lag in [1, 2, 3, 6, 12, 24]:
                    val = float(np.mean(acfs[lag])) if acfs[lag] else 0.0
                    row_mix[f"acf_lag{lag}"] = val
                # Sum positive acf up to lag 24 for tau_int estimate
                all_lags = []
                for lag in range(1, 25):
                    vals_l = []
                    for st, idx in valid_frame.groupby("station_id", sort=False).indices.items():
                        s_ind = ind[idx][normal_v[idx]]
                        if len(s_ind) > lag and np.std(s_ind) > 1e-12:
                            s_c = s_ind - np.mean(s_ind)
                            vals_l.append(float(np.dot(s_c[:-lag], s_c[lag:]) / np.dot(s_c, s_c)))
                    m_l = float(np.mean(vals_l)) if vals_l else 0.0
                    if m_l > 0:
                        tau_int_est += 2.0 * m_l
                row_mix["tau_int_est"] = tau_int_est
                mixing_rows.append(row_mix)

        print(f"  Finished {source} in {time.perf_counter()-t0:.1f}s", flush=True)

    df_titan = pd.DataFrame(titan_rows)
    df_titan.to_csv(OUT_DIR / "titan_runs.csv", index=False)
    print("\n--- TITAN Macro Summary (20 runs) ---")
    print(df_titan.groupby("variant")[["precision", "recall", "f1", "event_coverage", "average_precision", "false_alarm_rate", "roc_auc"]].mean().to_string())

    df_sc = pd.DataFrame(split_cal_rows)
    df_sc.to_csv(OUT_DIR / "split_calibration_runs.csv", index=False)
    print("\n--- Split Calibration Summary (20 runs) ---")
    print(df_sc.groupby("calib_mode")[["precision", "recall", "f1", "event_coverage", "false_alarm_rate"]].mean().to_string())
    print("\n--- Split Calibration By Provider ---")
    print(df_sc.groupby(["source", "calib_mode"])[["false_alarm_rate", "event_coverage", "f1"]].mean().to_string())

    df_mix = pd.DataFrame(mixing_rows)
    df_mix.to_csv(OUT_DIR / "empirical_mixing.csv", index=False)
    print("\n--- Empirical Indicator ACF & tau_int ---")
    print(df_mix.to_string(index=False))


def run_rolling_recalibration() -> None:
    print("\n=== Stage 512b: Strictly Causal Rolling Recalibration ===")
    import stage490_validation_score_fusion as s490
    u_df = pd.read_parquet(SUB_TBL / "stage490_union_scores.parquet")
    f_df = pd.read_parquet(SUB_TBL / "stage490_formal_mlp_scores.parquet")
    r491 = pd.read_csv(SUB_TBL / "stage491_constrained_fusion_runs.csv")

    m = u_df.merge(
        f_df[["source", "seed", "split", "row_index", "formal_score"]],
        on=["source", "seed", "split", "row_index"],
        how="inner",
    )

    steps_per_day = {"ECCC": 24, "KNMI": 24, "MeteoSwiss": 24, "NOAA ISD": 8}

    rows_roll = []
    station_scope_rows = []
    for (source, seed), grp in m.groupby(["source", "seed"], sort=False):
        v = grp[grp["split"] == "valid"].copy()
        t = grp[grp["split"] == "test"].copy()
        # Create true chronological step index within each station so rolling window advances across time (NOT station-by-station!)
        v["t_step"] = v.groupby("station_id", sort=False).cumcount()
        t["t_step"] = t.groupby("station_id", sort=False).cumcount()
        v = v.sort_values(["t_step", "station_id"]).reset_index(drop=True)
        t = t.sort_values(["t_step", "station_id"]).reset_index(drop=True)

        w_match = r491[(r491["source"] == source) & (r491["seed"] == seed)]
        w = float(w_match["weight"].iloc[0]) if len(w_match) else 0.0
        fallback = bool(w_match["fallback_to_union"].iloc[0]) if (len(w_match) and "fallback_to_union" in w_match.columns) else False

        v_norm = (v["observation_present"].astype(bool) & ~v["is_attack"].astype(bool)).to_numpy()
        # Standardize with stage490.robust_z fitted on valid normal rows only
        u_ref = v["union_score"].to_numpy(dtype=float)
        f_ref = v["formal_score"].to_numpy(dtype=float)
        u_med = float(np.median(u_ref[v_norm]))
        u_scale = max(1.4826 * float(np.median(np.abs(u_ref[v_norm] - u_med))), 1e-6)
        f_med = float(np.median(f_ref[v_norm]))
        f_scale = max(1.4826 * float(np.median(np.abs(f_ref[v_norm] - f_med))), 1e-6)

        uz_v = np.nan_to_num((u_ref - u_med) / u_scale)
        fz_v = np.nan_to_num((f_ref - f_med) / f_scale)
        uz_t = np.nan_to_num((t["union_score"].to_numpy(dtype=float) - u_med) / u_scale)
        fz_t = np.nan_to_num((t["formal_score"].to_numpy(dtype=float) - f_med) / f_scale)

        if fallback or w == 1.0:
            s_v = uz_v
            s_t = uz_t
        else:
            s_v = w * uz_v + (1.0 - w) * fz_v
            s_t = w * uz_t + (1.0 - w) * fz_t

        y_t = t["is_attack"].astype(bool).to_numpy()
        obs_t = t["observation_present"].astype(bool).to_numpy()
        t_steps = t["t_step"].to_numpy(dtype=int)
        max_step = int(t_steps.max()) + 1
        spd = steps_per_day[source]

        # Static V0 threshold (matching stage491 exact rule: fallback or w==1.0 -> union_prediction)
        if fallback or w == 1.0:
            pred_static = obs_t & t["union_prediction"].astype(bool).to_numpy()
        else:
            th_static = far_threshold(s_v, v_norm, PRIMARY_FAR)
            pred_static = obs_t & (s_t >= th_static)
        ms = metrics(y_t, pred_static, s_t)
        es = event_metrics(t, pred_static)
        rows_roll.append({"source": source, "seed": seed, "policy": "Static_V0_0.65%", **ms, **es})

        for st_id, st_idx in t.groupby("station_id", sort=False).indices.items():
            neg = obs_t[st_idx] & ~y_t[st_idx]
            if neg.sum() > 0:
                station_scope_rows.append({
                    "source": source, "seed": seed, "station_id": str(st_id), "policy": "Static_V0_0.65%",
                    "far": float(pred_static[st_idx][neg].mean()), "n_neg": int(neg.sum())
                })

        # Strictly causal rolling recalibration: advances day-by-day chronologically across all stations!
        # Uses trailing win_days of observed history (untruncated, avoiding self-truncation tail collapse!).
        # For robustness against attack bursts in the trailing window, we keep all observed scores (no label access!).
        v_steps = v["t_step"].to_numpy(dtype=int)
        v_max = int(v_steps.max()) + 1
        for win_days, alpha_target, label in [
            (14, 0.0065, "Rolling_14d_0.65%"),
            (30, 0.0065, "Rolling_30d_0.65%"),
            (30, 0.0050, "Rolling_30d_Safe0.50%"),
        ]:
            win_steps = win_days * spd
            # Seed trailing buffer from last win_steps of valid split (clean)
            seed_mask = v_norm & (v_steps >= v_max - win_steps)
            # Store tuples (global_step, score) in chronological order
            pred_r = np.zeros(len(t), dtype=bool)
            # Pre-index test rows by day
            day_ids = t_steps // spd
            n_days = int(day_ids.max()) + 1
            # Build list of daily observed score arrays
            daily_obs_scores = []
            # Seed with last win_days from valid
            v_day_ids = v_steps // spd
            v_n_days = int(v_day_ids.max()) + 1
            for d_idx in range(max(0, v_n_days - win_days), v_n_days):
                dm = v_norm & (v_day_ids == d_idx)
                daily_obs_scores.append(s_v[dm])

            for d_idx in range(n_days):
                buf = np.concatenate(daily_obs_scores[-win_days:]) if daily_obs_scores else s_v[v_norm]
                cur_th = float(np.quantile(buf, 1.0 - alpha_target)) if buf.size > 0 else float(np.quantile(s_v[v_norm], 1.0 - alpha_target))
                dm = day_ids == d_idx
                pred_r[dm] = obs_t[dm] & (s_t[dm] >= cur_th)
                # Causal update: append today's observed scores (unlabeled, untruncated) for tomorrow's threshold
                daily_obs_scores.append(s_t[dm & obs_t])

            mr = metrics(y_t, pred_r, s_t)
            er = event_metrics(t, pred_r)
            rows_roll.append({"source": source, "seed": seed, "policy": label, **mr, **er})

            if label == "Rolling_30d_0.65%":
                for st_id, st_idx in t.groupby("station_id", sort=False).indices.items():
                    neg = obs_t[st_idx] & ~y_t[st_idx]
                    if neg.sum() > 0:
                        station_scope_rows.append({
                            "source": source, "seed": seed, "station_id": str(st_id), "policy": label,
                            "far": float(pred_r[st_idx][neg].mean()), "n_neg": int(neg.sum())
                        })

    df_roll = pd.DataFrame(rows_roll)
    df_roll.to_csv(OUT_DIR / "rolling_recalibration_runs.csv", index=False)
    print("\n--- Rolling Recalibration By Provider ---")
    print(df_roll.groupby(["source", "policy"])[["false_alarm_rate", "event_coverage", "f1", "precision"]].mean().to_string())
    print("\n--- Rolling Recalibration Macro Across 4 Providers ---")
    print(df_roll.groupby("policy")[["false_alarm_rate", "event_coverage", "f1", "precision"]].mean().to_string())

    df_sc = pd.DataFrame(station_scope_rows)
    df_sc.to_csv(OUT_DIR / "station_far_scope.csv", index=False)
    print("\n--- Station-Level FAR Quantiles ---")
    for pol, g in df_sc.groupby("policy"):
        st_mean = g.groupby(["source", "station_id"])["far"].mean()
        print(f"  {pol}: mean={st_mean.mean():.4%}, median={st_mean.median():.4%}, p90={st_mean.quantile(0.9):.4%}, max={st_mean.max():.4%}, <=1% frac={(st_mean<=0.01).mean():.1%} ({(st_mean<=0.01).sum()}/{len(st_mean)})")


if __name__ == "__main__":
    run_rolling_recalibration()
    run_titan_and_split_calibration()
