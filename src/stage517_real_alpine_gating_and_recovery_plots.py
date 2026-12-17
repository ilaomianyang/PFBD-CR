# -*- coding: utf-8 -*-
"""
Replot Figure 7 (Real Liupanshan Synchronous Alpine Weather Gating Cases)
and Figure 8 (Real Liupanshan Multi-Station Eq. (19) Causal Recovery Trajectories)
strictly from real observations, real online alarms, and real peer consensus.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"F:\数据集\Analysis\experiments\trustmeteo_qc")
PARQUET_SM = Path(r"F:\数据集\Analysis\parquet\surface_minutes.parquet")
PARQUET_124 = ROOT / "tables" / "stage124_leave_one_station_refit_multiseed_detail.parquet"
OUT_FIG_DIR = Path(r"G:\Article2\Revise\Revise1\INS-SINGLE-R1\figs")
OUT_JSON = ROOT / "revise1" / "results" / "fig7_fig8_real_summary.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_fig7_real() -> dict:
    sm = pd.read_parquet(PARQUET_SM)
    sm["ts_bjt"] = pd.to_datetime(sm["timestamp_bjt"])
    sm10 = sm[sm["ts_bjt"].dt.minute % 10 == 0].drop_duplicates(["台站名", "ts_bjt"]).copy()
    piv = sm10.pivot(index="ts_bjt", columns="台站名", values="气温").sort_index()
    alpine = [c for c in piv.columns if c != "红寺堡镇政府"]
    piv = piv[alpine]

    target = "六盘山站"
    peers = [c for c in alpine if c != target]
    t_ser = piv[target]

    # Strictly causal 1-sided Hampel z-score (past 6 steps = 1 h)
    med_w = t_ser.shift(1).rolling(6, min_periods=4).median()
    mad_w = (t_ser.shift(1) - med_w).abs().rolling(6, min_periods=4).median() * 1.4826
    h_z = (t_ser - med_w).abs() / np.maximum(mad_w, 0.25)

    # Spatial differential consensus residual across real peers
    dT_i = t_ser.diff()
    dT_peers = piv[peers].diff()
    dT_p_med = dT_peers.median(axis=1)
    dT_p_mad = dT_peers.sub(dT_p_med, axis=0).abs().median(axis=1) * 1.4826
    sp_res = (dT_i - dT_p_med).abs() / np.maximum(dT_p_mad, 0.25)

    # Calibrate on first 50% of clean timeline (99th percentile -> 1% nominal)
    n_cal = len(piv) // 2
    tau_h = float(np.nanquantile(h_z.iloc[:n_cal], 0.99))
    gate = 1.0 / (1.0 + np.exp(-1.5 * (sp_res - 2.0)))
    g_score = h_z * gate
    tau_g = float(np.nanquantile(g_score.iloc[:n_cal], 0.99))

    cases = [
        ("Case 1: Diurnal Surge & Cooling (2022-07-18)", "2022-07-18 06:00", "2022-07-18 18:00"),
        ("Case 2: Rapid Morning Warming (2022-07-22)", "2022-07-22 02:00", "2022-07-22 16:00"),
        ("Case 3: Cold-Pool Breakup (2022-07-27)", "2022-07-27 02:00", "2022-07-27 14:00"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(11.5, 7.2), constrained_layout=True)
    summary = {"target_station": "Liupanshan Summit (53910)", "tau_h": round(tau_h, 3), "tau_g": round(tau_g, 3), "cases": []}

    c_lps = "#1f5a99"
    c_yjd = "#d95f02"
    c_ft = "#1b9e77"
    c_h = "#c0392b"
    c_sp = "#7f8c8d"
    c_gate = "#2980b9"
    c_gs = "#16a085"

    for col_idx, (title, t0, t1) in enumerate(cases):
        s_piv = piv.loc[t0:t1]
        s_hz = h_z.loc[t0:t1]
        s_sp = sp_res.loc[t0:t1]
        s_gt = gate.loc[t0:t1]
        s_gs = g_score.loc[t0:t1]

        fa_h = int((s_hz >= tau_h).sum())
        fa_g = int((s_gs >= tau_g).sum())

        summary["cases"].append({
            "title": title, "start_bjt": t0, "end_bjt": t1,
            "ungated_fa": fa_h, "gated_fa": fa_g,
            "max_h_z": round(float(s_hz.max()), 2),
            "max_g_score": round(float(s_gs.max()), 2),
        })

        # Row 0: Real 2-m air temperature across 3 alpine stations
        ax0 = axes[0, col_idx]
        ax0.plot(s_piv.index, s_piv["六盘山站"], color=c_lps, lw=1.7, label="Liupanshan Summit")
        ax0.plot(s_piv.index, s_piv["杨家店村"], color=c_yjd, lw=1.3, ls="--", label="Yangjiadian")
        ax0.plot(s_piv.index, s_piv["峰台林场"], color=c_ft, lw=1.3, ls=":", label="Fengtai Forest")
        ax0.set_title(title, fontweight="bold")
        if col_idx == 0:
            ax0.set_ylabel("2-m Temp (°C)")
            ax0.legend(loc="upper left", frameon=True, framealpha=0.9)
        ax0.grid(alpha=0.25, ls="--")
        ax0.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

        # Row 1: Un-gated causal Hampel z-score vs Spatial differential residual
        ax1 = axes[1, col_idx]
        ax1.plot(s_hz.index, s_hz, color=c_h, lw=1.5, label="Temporal Hampel $z_t$")
        ax1.plot(s_sp.index, s_sp, color=c_sp, lw=1.2, ls="--", label="Spatial diff. $S_t$")
        ax1.axhline(tau_h, color=c_h, lw=1.0, ls=":", alpha=0.85, label=f"$\\tau_H={tau_h:.2f}$")
        hits = s_hz[s_hz >= tau_h]
        if len(hits) > 0:
            ax1.scatter(hits.index, hits.values, color=c_h, s=26, zorder=5, label="Un-gated FA")
        ax1.set_ylim(0, 6.6)
        if col_idx == 0:
            ax1.set_ylabel("Raw Residual ($\\sigma$)")
            ax1.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1, fontsize=6.6)
        ax1.text(0.97, 0.90, f"Un-gated FA = {fa_h}", transform=ax1.transAxes,
                 ha="right", va="top", fontsize=7.6, color=c_h, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#fdecea", ec=c_h, lw=0.7))
        ax1.grid(alpha=0.25, ls="--")
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

        # Row 2: Spatial consensus gate g_t and Gated score vs tau_g
        ax2 = axes[2, col_idx]
        ax2.plot(s_gs.index, s_gs, color=c_gs, lw=1.6, label="Gated score $z_t \\cdot g_t$")
        ax2.axhline(tau_g, color="#2c3e50", lw=1.1, ls="--", label=f"$\\tau_g={tau_g:.2f}$")
        ax2.fill_between(s_gs.index, 0, s_gs, color=c_gs, alpha=0.14)
        ax2_r = ax2.twinx()
        ax2_r.plot(s_gt.index, s_gt, color=c_gate, lw=1.0, ls=":", alpha=0.8, label="Gate $g_t$")
        ax2_r.set_ylim(-0.05, 1.08)
        ax2_r.spines["top"].set_visible(False)
        if col_idx == 2:
            ax2_r.set_ylabel("Gate $g_t$", color=c_gate)
        else:
            ax2_r.set_yticklabels([])
        ax2.set_ylim(0, max(tau_g * 1.35, float(s_gs.max()) * 1.25))
        ax2.text(0.97, 0.88, f"Gated FA = {fa_g}", transform=ax2.transAxes,
                 ha="right", va="top", fontsize=7.8, color=c_gs, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#e8f8f5", ec=c_gs, lw=0.7))
        if col_idx == 0:
            ax2.set_ylabel("Gated Score")
            ax2.legend(loc="upper left", frameon=True, framealpha=0.88)
        ax2.set_xlabel(f"Time (BJT, {t0[:10]})")
        ax2.grid(alpha=0.25, ls="--")
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    fig.savefig(OUT_FIG_DIR / "fig_gating_case.pdf")
    fig.savefig(OUT_FIG_DIR / "fig_gating_case.png")
    plt.close(fig)
    return summary


def plot_fig8_real() -> dict:
    df124 = pd.read_parquet(PARQUET_124)
    pq = pd.read_parquet(PARQUET_SM)
    pq["ts_utc"] = pd.to_datetime(pq["timestamp_utc"], utc=True)
    st10 = (
        pq.groupby(["station_key", pd.Grouper(key="ts_utc", freq="10min", label="right", closed="right")])["气温"]
        .mean()
        .unstack("station_key")
        .sort_index()
    )
    df124["ts_utc"] = pd.to_datetime(df124["timestamp_utc"], utc=True)

    held = "liupanshan_meteo"
    seed = 3407
    g = df124[(df124["seed"] == seed) & (df124["held_out_station"] == held)].sort_values("ts_utc").reset_index(drop=True)
    peers = [c for c in st10.columns if c != held]
    ts_list = g["ts_utc"].to_list()

    obs = pd.to_numeric(g["effective_observed_value"], errors="coerce").to_numpy(float)
    truth = pd.to_numeric(g["original_value"], errors="coerce").to_numpy(float)
    alerts = g["predicted_attack"].astype(bool).to_numpy()

    peer_df = st10.reindex(ts_list)[peers]
    dx_star = peer_df.diff().median(axis=1).fillna(0.0).to_numpy(float)

    n = len(g)
    x_pfbd = np.zeros(n, dtype=float)
    x_locf = np.zeros(n, dtype=float)
    clean_hist = []
    first_finite_idx = int(np.flatnonzero(np.isfinite(obs))[0])
    last_good = float(obs[first_finite_idx])

    for i in range(n):
        xi = obs[i]
        is_al = bool(alerts[i] or (not np.isfinite(xi)))
        if i == 0:
            v0 = float(xi) if np.isfinite(xi) else last_good
            x_pfbd[0] = x_locf[0] = v0
            clean_hist.append(v0)
            last_good = v0
            continue
        if is_al:
            beta_bar = float(np.median(np.diff(clean_hist[-7:]))) if len(clean_hist) >= 2 else 0.0
            x_pfbd[i] = x_pfbd[i - 1] + float(np.clip(0.60 * beta_bar + 0.40 * dx_star[i], -1.20, 1.20))
            clean_hist.append(x_pfbd[i])
            x_locf[i] = last_good
        else:
            x_pfbd[i] = xi
            clean_hist.append(xi)
            last_good = xi
            x_locf[i] = xi

    valid_mask = (~alerts) & np.isfinite(obs)
    x_off = pd.Series(np.where(valid_mask, obs, np.nan)).interpolate(limit_direction="both").to_numpy(float)

    episodes = [
        ("(a) Stuck-at-Value Freeze", 157, 186),
        ("(b) Transmission Delay", 85, 111),
        ("(c) Temporal Replay", 372, 383),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.85), constrained_layout=True)
    summary = {"station": "Liupanshan Summit (53910, seed 3407)", "eta": 0.60, "M_s": 1.20, "episodes": []}

    for idx_ax, (ax, (title, i0, i1)) in enumerate(zip(axes, episodes)):
        pad = 6 if idx_ax < 2 else 4
        s0 = max(0, i0 - pad)
        s1 = min(n - 1, i1 + pad)
        idx = np.arange(s0, s1 + 1)
        t_bjt = (g.loc[idx, "ts_utc"] + pd.Timedelta(hours=8)).dt.tz_localize(None)

        att_sl = np.arange(i0, i1 + 1)
        al_sl = att_sl[alerts[att_sl]]

        mae_pfbd = float(np.mean(np.abs(x_pfbd[al_sl] - truth[al_sl])))
        mae_locf = float(np.mean(np.abs(x_locf[al_sl] - truth[al_sl])))
        mae_off = float(np.mean(np.abs(x_off[al_sl] - truth[al_sl])))

        summary["episodes"].append({
            "title": title,
            "start_bjt": str((g.loc[i0, "ts_utc"] + pd.Timedelta(hours=8)).tz_localize(None)),
            "end_bjt": str((g.loc[i1, "ts_utc"] + pd.Timedelta(hours=8)).tz_localize(None)),
            "n_attack": int(len(att_sl)),
            "n_alerted": int(len(al_sl)),
            "mae_pfbd": round(mae_pfbd, 3),
            "mae_locf": round(mae_locf, 3),
            "mae_offline_linear": round(mae_off, 3),
        })

        ax.axvspan(
            (g.loc[i0, "ts_utc"] + pd.Timedelta(hours=8)).tz_localize(None),
            (g.loc[i1, "ts_utc"] + pd.Timedelta(hours=8)).tz_localize(None),
            color="#f9e79f", alpha=0.35, label="Attack interval"
        )
        ax.plot(t_bjt, truth[idx], color="#2c3e50", lw=1.8, label="Clean truth")
        ax.plot(t_bjt, obs[idx], color="#c0392b", lw=1.2, ls=":", alpha=0.9, label="Compromised obs.")
        ax.plot(t_bjt, x_locf[idx], color="#7f8c8d", lw=1.2, ls="-.", alpha=0.85, label="LOCF")
        ax.plot(t_bjt, x_off[idx], color="#2980b9", lw=1.3, ls="--", alpha=0.9, label="Offline linear interp.")
        ax.plot(t_bjt, x_pfbd[idx], color="#16a085", lw=2.0, label="PFBD-CR Eq. (19)")

        if len(al_sl) > 0:
            al_t = (g.loc[al_sl, "ts_utc"] + pd.Timedelta(hours=8)).dt.tz_localize(None)
            ax.scatter(al_t, x_pfbd[al_sl], color="#16a085", s=14, zorder=6)

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Time (BJT)")
        ax.grid(alpha=0.25, ls="--")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        box_y, box_va = (0.05, "bottom") if idx_ax < 2 else (0.95, "top")
        ax.text(
            0.03, box_y,
            f"Alerted MAE (°C)\nPFBD-CR: {mae_pfbd:.3f}\nLOCF: {mae_locf:.3f}\nOffline: {mae_off:.3f}",
            transform=ax.transAxes, ha="left", va=box_va, fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bdc3c7", alpha=0.92),
        )

    axes[0].set_ylabel("2-m Air Temperature (°C)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=6, frameon=False, fontsize=7.8)

    fig.savefig(OUT_FIG_DIR / "fig_recovery_trajectories.pdf")
    fig.savefig(OUT_FIG_DIR / "fig_recovery_trajectories.png")
    plt.close(fig)
    return summary


if __name__ == "__main__":
    s7 = plot_fig7_real()
    s8 = plot_fig8_real()
    out = {"fig7": s7, "fig8": s8}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
