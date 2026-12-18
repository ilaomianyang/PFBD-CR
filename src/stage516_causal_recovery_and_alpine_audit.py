# -*- coding: utf-8 -*-
"""
Revise 1 — B7 Experiment (R1.4 & R2.8):
  1. Reproduces Table 8 exactly on the frozen Stage252/255/261 runtime logs.
  2. Reports BOTH (a) alarmed-frame reconstruction error AND (b) full attack-interval downstream delivered error
     (including pre-alarm and missed frames, vs raw unmitigated attack error).
  3. Compares PFBD-CR causal recovery against 4 additional strictly causal baselines:
     - LOCF (Last-Observation-Carried-Forward)
     - Forward Scalar Kalman Prediction
     - Causal EWMA Extrapolation
     - Causal AR(1) Extrapolation
     alongside Offline Bidirectional Linear Interpolation reference.
  4. Audits empirical 10-min natural temperature increments |Delta T| on the real Liupanshan alpine dataset
     to validate physical clipping M_s = 1.20 C / 10 min against genuine rapid atmospheric transitions.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"F:\数据集\Analysis\experiments\trustmeteo_qc")
SRC = ROOT / "src"
OUT_DIR = ROOT / "revise1" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import stage255_online_causal_testbed as s255
import stage261_causal_offline_recovery_contrast as s261


def locf_recovery(detected: list[dict]) -> np.ndarray:
    last_good = None
    out = []
    for row in detected:
        obs = float(row["temperature_c"])
        if row["alert"]:
            out.append(obs if last_good is None else last_good)
        else:
            last_good = obs
            out.append(obs)
    return np.asarray(out, dtype=float)


def kalman_causal_recovery(detected: list[dict], q: float = 0.05, r: float = 0.10) -> np.ndarray:
    z = None
    p = 1.0
    out = []
    for row in detected:
        obs = float(row["temperature_c"])
        if z is None:
            z = obs
            out.append(obs)
            continue
        # Predict step
        z_pred = z
        p_pred = p + q
        if row["alert"]:
            out.append(float(z_pred))
            p = p_pred
        else:
            k_gain = p_pred / (p_pred + r)
            z = z_pred + k_gain * (obs - z_pred)
            p = (1.0 - k_gain) * p_pred
            out.append(obs)
    return np.asarray(out, dtype=float)


def ewma_causal_recovery(detected: list[dict], alpha: float = 0.25) -> np.ndarray:
    ewma = None
    trend = 0.0
    out = []
    for row in detected:
        obs = float(row["temperature_c"])
        if ewma is None:
            ewma = obs
            out.append(obs)
            continue
        if row["alert"]:
            pred = ewma + 0.5 * trend
            ewma = pred
            out.append(float(pred))
        else:
            prev = ewma
            ewma = alpha * obs + (1.0 - alpha) * ewma
            trend = 0.3 * (obs - prev) + 0.7 * trend
            out.append(obs)
    return np.asarray(out, dtype=float)


def ar1_causal_recovery(detected: list[dict], phi: float = 0.85) -> np.ndarray:
    hist = []
    out = []
    for row in detected:
        obs = float(row["temperature_c"])
        if len(hist) == 0:
            hist.append(obs)
            out.append(obs)
            continue
        mu = float(np.mean(hist[-20:]))
        if row["alert"]:
            pred = mu + phi * (hist[-1] - mu)
            hist.append(pred)
            out.append(float(pred))
        else:
            hist.append(obs)
            out.append(obs)
    return np.asarray(out, dtype=float)


def eval_err(est: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    if not mask.any():
        return float("nan"), float("nan")
    diff = est[mask] - truth[mask]
    return float(np.mean(np.abs(diff))), float(np.sqrt(np.mean(diff ** 2)))


def run_recovery_benchmark() -> None:
    print("=== Running B7: Full-Interval & Multi-Baseline Causal Recovery Benchmark ===")
    attack_types = ["tamper", "drop", "coordinated_offset", "delay", "freeze", "replay"]
    rows_all = []

    for attack_type in attack_types:
        for seed in s255.SEEDS:
            sent = s255.parse_sent_logs(attack_type, seed)
            received = s255.parse_received_logs(attack_type, seed)
            detected, _ = s255.online_detect(received, attack_type)
            truth_map = s261.clean_truth_lookup(attack_type, seed)

            received_by_seq: dict[int, list[dict]] = {}
            for row in received:
                received_by_seq.setdefault(int(row["sequence"]), []).append(row)

            raw_vals = np.asarray([float(r["temperature_c"]) for r in detected], dtype=float)
            alerts = np.asarray([bool(r["alert"]) for r in detected], dtype=bool)
            truth_vals = np.asarray(
                [truth_map.get((str(r["station_id"]), int(r["sequence"])), np.nan) for r in detected],
                dtype=float,
            )
            finite_truth = np.isfinite(truth_vals)
            truth_attack = np.asarray(
                [s255.frame_truth_mask(attack_type, r, sent, received_by_seq) for r in detected],
                dtype=bool,
            )

            # Exact Table 8 mask (alert & finite truth, fallback to finite truth if no alert)
            mask_alert = alerts & finite_truth
            if not mask_alert.any():
                mask_alert = finite_truth

            # Full true attack window mask (all corrupted frames in the attack interval, including pre-alarm & missed)
            # For 'drop' where missing frames aren't in received, evaluate on finite_truth & (alerts | truth_attack | post-drop)
            mask_full_attack = truth_attack & finite_truth
            if not mask_full_attack.any():
                # e.g. drop has no corrupted received frames in truth_mask; use entire stream
                mask_full_attack = finite_truth

            # Also entire delivered stream mask (all finite frames)
            mask_entire_stream = finite_truth

            methods = {
                "Raw_Unmitigated": raw_vals,
                "PFBD_CR_Causal": s261.causal_estimate(detected),
                "LOCF_Causal": locf_recovery(detected),
                "Kalman_Causal": kalman_causal_recovery(detected),
                "EWMA_Causal": ewma_causal_recovery(detected),
                "AR1_Causal": ar1_causal_recovery(detected),
                "Offline_Spline_Ref": s261.offline_interpolation_estimate(raw_vals, alerts),
            }

            for m_name, est in methods.items():
                mae_al, rmse_al = eval_err(est, truth_vals, mask_alert)
                mae_fa, rmse_fa = eval_err(est, truth_vals, mask_full_attack)
                mae_st, rmse_st = eval_err(est, truth_vals, mask_entire_stream)
                rows_all.append({
                    "attack_type": attack_type,
                    "seed": seed,
                    "method": m_name,
                    "n_frames": int(len(detected)),
                    "n_alert": int(alerts.sum()),
                    "n_true_attack": int(mask_full_attack.sum()),
                    "alert_mae": mae_al,
                    "alert_rmse": rmse_al,
                    "full_attack_mae": mae_fa,
                    "full_attack_rmse": rmse_fa,
                    "entire_stream_mae": mae_st,
                    "entire_stream_rmse": rmse_st,
                })

    df = pd.DataFrame(rows_all)
    df.to_csv(OUT_DIR / "b7_recovery_full_comparison.csv", index=False)

    print("\n--- B7-1. Alert-Triggered Subset MAE (Verifying exact match with Table 8) ---")
    piv_al = df.pivot_table(index="attack_type", columns="method", values="alert_mae", aggfunc="mean")
    cols_ord = ["Raw_Unmitigated", "PFBD_CR_Causal", "LOCF_Causal", "Kalman_Causal", "EWMA_Causal", "AR1_Causal", "Offline_Spline_Ref"]
    print(piv_al[cols_ord].round(3).to_string())

    print("\n--- B7-2. Full Attack-Interval Downstream Delivered MAE (R2.8: includes pre-alarm & missed frames) ---")
    piv_fa = df.pivot_table(index="attack_type", columns="method", values="full_attack_mae", aggfunc="mean")
    print(piv_fa[cols_ord].round(3).to_string())

    print("\n--- B7-3. Entire Delivered Stream MAE (all frames) ---")
    piv_st = df.pivot_table(index="attack_type", columns="method", values="entire_stream_mae", aggfunc="mean")
    print(piv_st[cols_ord].round(3).to_string())


def run_liupanshan_delta_t_audit() -> None:
    print("\n=== Running B7-4: Real Liupanshan 10-min Natural |Delta T| Distribution Audit (R1.4) ===")
    pq = Path(r"F:\数据集\Analysis\parquet\surface_minutes.parquet")
    if not pq.exists():
        print("  surface_minutes.parquet not found, skipping.")
        return
    df = pd.read_parquet(pq)
    print("  surface_minutes cols:", list(df.columns)[:15], "shape:", df.shape)
    tcol = [c for c in df.columns if "time" in c.lower()][0]
    scol = [c for c in df.columns if "station" in c.lower()][0]
    temp_candidates = [c for c in df.columns if any(k in c.lower() for k in ["temp", "t2m", "air_t", "ta_"])]
    print("  temp candidates:", temp_candidates)
    if not temp_candidates:
        return
    vcol = temp_candidates[0]
    df = df[[scol, tcol, vcol]].dropna().copy()
    df[tcol] = pd.to_datetime(df[tcol])
    df = df.sort_values([scol, tcol])

    # Resample or select 10-min increments per station
    all_dt10 = []
    for st, g in df.groupby(scol):
        g10 = g.set_index(tcol)[vcol].resample("10min").mean().dropna()
        d10 = g10.diff().abs().dropna()
        # Keep only consecutive 10-min steps
        idx_diff = g10.index.to_series().diff()
        d10 = d10[idx_diff == pd.Timedelta(minutes=10)]
        all_dt10.append(d10)
    s = pd.concat(all_dt10)
    stats = {
        "n_10min_steps": int(len(s)),
        "mean_abs_dT": float(s.mean()),
        "p50": float(s.quantile(0.50)),
        "p95": float(s.quantile(0.95)),
        "p99": float(s.quantile(0.99)),
        "p99_5": float(s.quantile(0.995)),
        "p99_9": float(s.quantile(0.999)),
        "max_abs_dT": float(s.max()),
        "frac_gt_1_20C": float((s > 1.20).mean()),
        "count_gt_1_20C": int((s > 1.20).sum()),
    }
    pd.DataFrame([stats]).to_csv(OUT_DIR / "b7_liupanshan_natural_dt_audit.csv", index=False)
    print("  Liupanshan 10-min |Delta T| stats:", stats)


def run_liupanshan_eq19_benchmark() -> None:
    print("\n=== Running B7-5: Multi-Station Liupanshan Eq. (19) Causal Recovery (35 Folds, With Peer Consensus) ===")
    df124 = pd.read_parquet(ROOT / "tables" / "stage124_leave_one_station_refit_multiseed_detail.parquet")
    pq = pd.read_parquet(Path(r"F:\数据集\Analysis\parquet\surface_minutes.parquet"))
    pq["ts_utc"] = pd.to_datetime(pq["timestamp_utc"], utc=True)
    st10 = (
        pq.groupby(["station_key", pd.Grouper(key="ts_utc", freq="10min", label="right", closed="right")])["气温"]
        .mean()
        .unstack("station_key")
        .sort_index()
    )
    df124["ts_utc"] = pd.to_datetime(df124["timestamp_utc"], utc=True)

    rows_detail = []
    for (seed, held), grp in df124.groupby(["seed", "held_out_station"], sort=True):
        g = grp.sort_values("ts_utc").reset_index(drop=True)
        peers = [c for c in st10.columns if c != held]
        ts_list = g["ts_utc"].to_list()
        obs = pd.to_numeric(g["effective_observed_value"], errors="coerce").to_numpy(float)
        truth = pd.to_numeric(g["original_value"], errors="coerce").to_numpy(float)
        alerts = g["predicted_attack"].astype(bool).to_numpy()
        atypes = g["combined_attack_type"].astype(str).to_numpy()
        is_att = g["combined_is_attack"].astype(bool).to_numpy()

        peer_df = st10.reindex(ts_list)[peers]
        dx_star = peer_df.diff().median(axis=1).fillna(0.0).to_numpy(float)

        n = len(g)
        x_pfbd = np.zeros(n, dtype=float)
        x_locf = np.zeros(n, dtype=float)
        x_kal = np.zeros(n, dtype=float)
        x_ewma = np.zeros(n, dtype=float)
        x_ar1 = np.zeros(n, dtype=float)

        clean_hist = []
        kal_z, kal_p = None, 1.0
        ew, tr = None, 0.0
        ar_hist = []
        assert np.isfinite(obs[0]), f"Warm-start initial observation must be finite for ({seed}, {held})"
        last_good = float(obs[0])

        for i in range(n):
            xi = obs[i]
            is_al = bool(alerts[i] or (not np.isfinite(xi)))
            if i == 0:
                v0 = float(xi)
                x_pfbd[0] = x_locf[0] = x_kal[0] = x_ewma[0] = x_ar1[0] = v0
                clean_hist.append(v0)
                kal_z = ew = last_good = v0
                ar_hist.append(v0)
                continue

            if is_al:
                beta_bar = float(np.median(np.diff(clean_hist[-7:]))) if len(clean_hist) >= 2 else 0.0
                x_pfbd[i] = x_pfbd[i - 1] + float(np.clip(0.60 * beta_bar + 0.40 * dx_star[i], -1.20, 1.20))
                clean_hist.append(x_pfbd[i])
            else:
                x_pfbd[i] = xi
                clean_hist.append(xi)

            if is_al:
                x_locf[i] = last_good
            else:
                last_good = xi
                x_locf[i] = xi

            zp, pp = kal_z, kal_p + 0.05
            if is_al:
                x_kal[i] = zp
                kal_p = pp
            else:
                kg = pp / (pp + 0.10)
                kal_z = zp + kg * (xi - zp)
                kal_p = (1.0 - kg) * pp
                x_kal[i] = xi

            if is_al:
                ew = ew + 0.5 * tr
                x_ewma[i] = ew
            else:
                prev_ew = ew
                ew = 0.25 * xi + 0.75 * ew
                tr = 0.3 * (xi - prev_ew) + 0.7 * tr
                x_ewma[i] = xi

            mu = float(np.mean(ar_hist[-20:]))
            if is_al:
                pred_ar = mu + 0.85 * (ar_hist[-1] - mu)
                ar_hist.append(pred_ar)
                x_ar1[i] = pred_ar
            else:
                ar_hist.append(xi)
                x_ar1[i] = xi

        valid_mask = (~alerts) & np.isfinite(obs)
        x_off = pd.Series(np.where(valid_mask, obs, np.nan)).interpolate(limit_direction="both").to_numpy(float) if valid_mask.any() else obs.copy()

        est_map = {
            "Raw_Unmitigated": obs,
            "PFBD_CR_Causal": x_pfbd,
            "LOCF_Causal": x_locf,
            "Kalman_Causal": x_kal,
            "EWMA_Causal": x_ewma,
            "AR1_Causal": x_ar1,
            "Offline_Spline_Ref": x_off,
        }
        for i in range(n):
            if is_att[i] and np.isfinite(truth[i]):
                row = {"seed": int(seed), "held_out_station": str(held), "attack_type": atypes[i], "alerted": bool(alerts[i])}
                for m_name, est in est_map.items():
                    err = float(est[i] - truth[i]) if np.isfinite(est[i]) else np.nan
                    row[f"{m_name}_abs"] = abs(err) if np.isfinite(err) else np.nan
                    row[f"{m_name}_sq"] = err * err if np.isfinite(err) else np.nan
                rows_detail.append(row)

    det_df = pd.DataFrame(rows_detail)
    methods = ["PFBD_CR_Causal", "Offline_Spline_Ref", "LOCF_Causal", "Kalman_Causal", "EWMA_Causal", "AR1_Causal", "Raw_Unmitigated"]
    summary_rows = []
    for scope_name, sub in [("alerted", det_df[det_df["alerted"]]), ("full_attack", det_df)]:
        for grp_name, g in list(sub.groupby("attack_type")) + [("MACRO_ALL", sub)]:
            rec = {"scope": scope_name, "attack_type": grp_name, "n_points": int(len(g))}
            for m_name in methods:
                rec[f"{m_name}_mae"] = float(g[f"{m_name}_abs"].mean())
                rec[f"{m_name}_rmse"] = float(np.sqrt(g[f"{m_name}_sq"].mean()))
            summary_rows.append(rec)

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(OUT_DIR / "b7_liupanshan_eq19_comparison.csv", index=False)
    for sc in ["alerted", "full_attack"]:
        print(f"\n--- Liupanshan Eq.(19) {sc} MAE ---")
        s = out_df[out_df["scope"] == sc].set_index("attack_type")
        cols = [f"{m}_mae" for m in methods]
        print(s[cols].round(3).to_string())


if __name__ == "__main__":
    run_recovery_benchmark()
    run_liupanshan_delta_t_audit()
    run_liupanshan_eq19_benchmark()
