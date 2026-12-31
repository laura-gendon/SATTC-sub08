#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate 4 publication-quality 600-DPI figures for the SATTC temporal ablation report.

Uses repository-relative paths by default; pass ``--nb-results-dir`` to overlay
NeuroBridge sub-08 comparison curves and heatmaps.

Usage (from repo root):
  python scripts/sattc_temporal_sub08/plot_sattc_temporal_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "sattc_temporal_sub08"
DEFAULT_FIG_DIR = DEFAULT_RESULTS_DIR / "figures"

C_ATMS_RAW = "#0072B2"
C_ATMS_FULL = "#D55E00"
C_ATMS_NOSAW = "#009E73"
C_NB_INTRA = "#E69F00"
C_NB_INTER = "#CC79A7"

TW_KEYS = ["T0_0-52ms", "T1_52-152ms", "T2_152-300ms", "T3_300-500ms", "T4_500-800ms"]
TW_SHORT = ["T0", "T1", "T2", "T3", "T4"]
TW_LABELS = ["T0\n0–52", "T1\n52–152", "T2\n152–300", "T3\n300–500", "T4\n500–800"]
TW_LABELS_FULL = ["T0\n0–52 ms", "T1\n52–152 ms", "T2\n152–300 ms", "T3\n300–500 ms", "T4\n500–800 ms"]
TW_SPANS = [(0, 52), (52, 152), (152, 300), (300, 500), (500, 800)]
FB_KEYS = ["delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma"]
FB_LABELS = ["δ\n1–4", "θ\n4–8", "α\n8–13", "β\n13–30", "Low γ\n30–45", "γ\n45–70", "High γ\n70–100"]

ROI_DISPLAY = {
    "T0_0-52ms__delta": "T0×δ",
    "T0_0-52ms__theta": "T0×θ",
    "T0_0-52ms__alpha": "T0×α",
    "T0_0-52ms__beta": "T0×β",
    "T1_52-152ms__alpha": "T1×α",
    "T1_52-152ms__beta": "T1×β",
    "T2_152-300ms__delta": "T2×δ",
    "T2_152-300ms__theta": "T2×θ",
    "T2_152-300ms__alpha": "T2×α",
    "T2_152-300ms__beta": "T2×β",
    "T3_300-500ms__delta": "T3×δ",
    "T3_300-500ms__theta": "T3×θ",
}


def setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def pretty_roi(roi: str) -> str:
    if roi in ROI_DISPLAY:
        return ROI_DISPLAY[roi]
    tw, fb = roi.split("__", 1)
    return f"{tw.split('_')[0]}×{fb}"


def load_data(results_dir: Path, nb_results_dir: Path | None) -> dict:
    d: dict = {
        "meta": json.loads((results_dir / "run_metadata.json").read_text(encoding="utf-8")),
        "corr": json.loads((results_dir / "phase2_cross_arch_corr.json").read_text(encoding="utf-8")),
        "p1": pd.read_csv(results_dir / "phase1_windows_dc.csv"),
        "u100": pd.read_csv(results_dir / "phase1_uniform_100ms.csv"),
        "t2s": pd.read_csv(results_dir / "phase1_t2_split.csv"),
        "sl52": pd.read_csv(results_dir / "phase1_sliding_52ms.csv"),
        "p2_fft": pd.read_csv(results_dir / "phase2_fullepoch_fft_tukey.csv"),
        "p2_mr": pd.read_csv(results_dir / "phase2_multires_stft.csv"),
        "p3": pd.read_csv(results_dir / "phase3_dose_response.csv"),
        "p3c": pd.read_csv(results_dir / "phase3_paired_contrast.csv"),
        "has_nb": False,
    }
    if nb_results_dir is not None and nb_results_dir.is_dir():
        d["nb_p1"] = pd.read_csv(nb_results_dir / "phase1_window_group_dc_unified" / "per_subject_condition.csv")
        d["nb_u100"] = pd.read_csv(nb_results_dir / "revision_comment1_temporal" / "uniform_100ms_per_subject.csv")
        d["nb_t2s"] = pd.read_csv(nb_results_dir / "revision_comment1_temporal" / "t2_split_per_subject.csv")
        d["nb_sl52"] = pd.read_csv(nb_results_dir / "revision_comment1_temporal" / "sliding_52ms_per_subject.csv")
        d["nb_fft"] = pd.read_csv(nb_results_dir / "revision_comment2_tf" / "fullepoch_fft_tukey_per_subject.csv")
        d["nb_p3"] = pd.read_csv(nb_results_dir / "revision_comment2_tf" / "phase3_fullepoch_per_subject.csv")
        d["has_nb"] = True
    return d


def fig1_phase1(d: dict, fig_dir: Path) -> None:
    has_nb = d["has_nb"]
    fig = plt.figure(figsize=(14.0, 4.9))
    gs = GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.35], wspace=0.26)

    ax = fig.add_subplot(gs[0])
    x = np.arange(len(TW_SHORT))
    w = 0.26 if has_nb else 0.50

    atms_p1 = d["p1"][d["p1"]["eval_mode"] == "raw_cosine"].set_index("condition")
    atms_rel = [float(atms_p1.loc[k, "rel_top1_drop_pct"]) for k in TW_SHORT]
    atms_lo = [float(atms_p1.loc[k, "rel_top1_drop_pct"]) - float(atms_p1.loc[k, "ci95_lo_pct"] / atms_p1.loc[k, "baseline_top1"]) for k in TW_SHORT]
    atms_hi = [float(atms_p1.loc[k, "ci95_hi_pct"] / atms_p1.loc[k, "baseline_top1"]) - float(atms_p1.loc[k, "rel_top1_drop_pct"]) for k in TW_SHORT]

    offset = -w if has_nb else 0.0
    ax.bar(x + offset, atms_rel, width=w, color=C_ATMS_RAW, label="ATM-S raw (63-ch, ViT-H-14; 40.5%)", edgecolor="white", linewidth=0.5, yerr=[atms_lo, atms_hi], capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#374151"})
    if has_nb:
        nb_i_p1 = d["nb_p1"][(d["nb_p1"]["setting"] == "intra-subjects") & (d["nb_p1"]["subject"] == 8)].set_index("condition")
        nb_e_p1 = d["nb_p1"][(d["nb_p1"]["setting"] == "inter-subjects") & (d["nb_p1"]["subject"] == 8)].set_index("condition")
        ax.bar(x, [float(nb_i_p1.loc[k, "mean_top1_drop"] / nb_i_p1.loc[k, "mean_top1_baseline"] * 100.0) for k in TW_SHORT], width=w, color=C_NB_INTRA, label="NB intra s08 (17-ch, RN50; 69.6%)", edgecolor="white", linewidth=0.5)
        ax.bar(x + w, [float(nb_e_p1.loc[k, "mean_top1_drop"] / nb_e_p1.loc[k, "mean_top1_baseline"] * 100.0) for k in TW_SHORT], width=w, color=C_NB_INTER, label="NB inter s08 (63-ch, RN50; 19.9%)", edgecolor="white", linewidth=0.5)

    for idx, k in enumerate(TW_SHORT):
        st = str(atms_p1.loc[k, "sig_top1"])
        if st and st != "nan":
            ax.text(x[idx] + offset, atms_rel[idx] + atms_hi[idx] + 1.8, st, ha="center", va="bottom", fontsize=7.5, color=C_ATMS_RAW, fontweight="bold")

    ax.axhline(0, color="#9CA3AF", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(TW_LABELS, fontsize=8.0)
    ax.set_xlabel("Time Window (ms)")
    ax.set_ylim(-6, 94)
    ax.set_ylabel("Relative Top-1 Drop (% of baseline)")
    ax.set_title("A. Phase 1 Broad Windows (Unified DC-Mean)")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)

    ax = fig.add_subplot(gs[1])
    u_atms = d["u100"][d["u100"]["eval_mode"] == "raw_cosine"].sort_values("start_ms")
    centers = (u_atms["start_ms"].values + u_atms["end_ms"].values) * 0.5
    ax.plot(centers, u_atms["rel_top1_drop_pct"].values, "-o", color=C_ATMS_RAW, lw=2.0, ms=5.0, label="ATM-S raw")
    if has_nb:
        u_nb_i = d["nb_u100"][(d["nb_u100"]["setting"] == "intra-subjects") & (d["nb_u100"]["subject"] == 8)].sort_values("start_ms")
        u_nb_e = d["nb_u100"][(d["nb_u100"]["setting"] == "inter-subjects") & (d["nb_u100"]["subject"] == 8)].sort_values("start_ms")
        ax.plot(centers, (u_nb_i["top1_drop"] / u_nb_i["baseline_top1"] * 100.0).values, "-s", color=C_NB_INTRA, lw=1.8, ms=4.5, label="NB intra s08")
        ax.plot(centers, (u_nb_e["top1_drop"] / u_nb_e["baseline_top1"] * 100.0).values, "-^", color=C_NB_INTER, lw=1.8, ms=4.5, label="NB inter s08")
        rho_u = d["corr"]["phase1_vs_neurobridge"]["raw_cosine"]["nb_intra_sub08_u100"]["spearman_r"]
        rho_ue = d["corr"]["phase1_vs_neurobridge"]["raw_cosine"]["nb_inter_sub08_u100"]["spearman_r"]
        ax.text(0.97, 0.94, f"vs NB intra: ρ = {rho_u:.3f}\nvs NB inter: ρ = {rho_ue:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D1D5DB", alpha=0.92))
    ax.axvline(200, color="#DC2626", linestyle=":", lw=1.1, label="Next RSVP onset (200 ms)")
    ax.axhline(0, color="#9CA3AF", linewidth=0.8)
    ax.set_xticks(np.arange(0, 1001, 200))
    ax.set_xlim(0, 1000)
    ax.set_xlabel("Window Center (ms)")
    ax.set_ylabel("Relative Top-1 Drop (% of baseline)")
    ax.set_title("B. Equal-Length 100 ms Bins (0–1000 ms)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    ax = fig.add_subplot(gs[2])
    sl_atms = d["sl52"][d["sl52"]["eval_mode"] == "raw_cosine"].sort_values("start_ms")
    sc = (sl_atms["start_ms"].values + sl_atms["end_ms"].values) * 0.5
    for (s_ms, e_ms), col, nm in zip(TW_SPANS, ["#F3F4F6", "#DBEAFE", "#FEE2E2", "#FEF3C7", "#F3F4F6"], TW_SHORT):
        ax.axvspan(s_ms, e_ms, color=col, alpha=0.45, zorder=0)
        ax.text(0.5 * (s_ms + e_ms), 0.97, nm, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.2, color="#4B5563", fontweight="bold")
    ax.plot(sc, sl_atms["rel_top1_drop_pct"].values, "-", color=C_ATMS_RAW, lw=2.0, label="ATM-S raw")
    if has_nb:
        sl_nb_i = d["nb_sl52"][(d["nb_sl52"]["setting"] == "intra-subjects") & (d["nb_sl52"]["subject"] == 8)].sort_values("start_ms")
        sl_nb_e = d["nb_sl52"][(d["nb_sl52"]["setting"] == "inter-subjects") & (d["nb_sl52"]["subject"] == 8)].sort_values("start_ms")
        ax.plot(sc, (sl_nb_i["top1_drop"] / sl_nb_i["baseline_top1"] * 100.0).values, "--", color=C_NB_INTRA, lw=1.7, label="NB intra s08")
        ax.plot(sc, (sl_nb_e["top1_drop"] / sl_nb_e["baseline_top1"] * 100.0).values, ":", color=C_NB_INTER, lw=1.8, label="NB inter s08")
        rho_si = d["corr"]["phase1_vs_neurobridge"]["raw_cosine"]["nb_intra_sub08_sl52"]["spearman_r"]
        rho_se = d["corr"]["phase1_vs_neurobridge"]["raw_cosine"]["nb_inter_sub08_sl52"]["spearman_r"]
        ax.text(0.98, 0.67, f"vs NB intra: ρ = {rho_si:.3f}\nvs NB inter: ρ = {rho_se:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D1D5DB", alpha=0.92))
    ax.axvline(200, color="#DC2626", linestyle=":", lw=1.1)
    ax.axhline(0, color="#9CA3AF", linewidth=0.8)

    peak_idx = int(np.argmax(sl_atms["rel_top1_drop_pct"].values))
    ax.annotate(
        f"Peak: {int(sl_atms.iloc[peak_idx]['start_ms'])}–{int(sl_atms.iloc[peak_idx]['end_ms'])} ms\n({sl_atms.iloc[peak_idx]['top1_drop_pct']:+.1f} pp)",
        xy=(sc[peak_idx], sl_atms.iloc[peak_idx]["rel_top1_drop_pct"]),
        xytext=(sc[peak_idx] + 95, 17.5),
        fontsize=7.2,
        color=C_ATMS_RAW,
        arrowprops=dict(arrowstyle="->", color=C_ATMS_RAW, lw=0.9),
    )

    ins = ax.inset_axes([0.57, 0.25, 0.39, 0.27])
    t2_a = d["t2s"][d["t2s"]["eval_mode"] == "raw_cosine"].set_index("condition")
    vals_a = [float(t2_a.loc["T2a_152-200ms", "rel_top1_drop_pct"]), float(t2_a.loc["T2b_200-300ms", "rel_top1_drop_pct"])]
    xi = np.array([0, 1])
    ins.bar(xi - (0.18 if has_nb else 0.0), vals_a, width=(0.34 if has_nb else 0.55), color=C_ATMS_RAW, label="ATM-S")
    if has_nb:
        t2_ni = d["nb_t2s"][(d["nb_t2s"]["setting"] == "intra-subjects") & (d["nb_t2s"]["subject"] == 8)].set_index("condition")
        vals_ni = [
            float(t2_ni.loc["T2a_152-200ms", "top1_drop"] / t2_ni.loc["T2a_152-200ms", "baseline_top1"] * 100.0),
            float(t2_ni.loc["T2b_200-300ms", "top1_drop"] / t2_ni.loc["T2b_200-300ms", "baseline_top1"] * 100.0),
        ]
        ins.bar(xi + 0.18, vals_ni, width=0.34, color=C_NB_INTRA, label="NB-i")
    ins.set_xticks(xi)
    ins.set_xticklabels(["T2a\n152–200", "T2b\n200–300"], fontsize=6.4)
    ins.tick_params(axis="y", labelsize=6.2)
    ins.set_title("T2 SOA Split (% base)", fontsize=6.8, fontweight="bold", pad=2)
    ins.axhline(0, color="#9CA3AF", lw=0.6)
    ins.set_facecolor("#FAFAFA")

    ax.set_xticks(np.arange(0, 1001, 200))
    ax.set_xlim(0, 1000)
    ax.set_xlabel("Window Center (ms)")
    ax.set_ylabel("Relative Top-1 Drop (% of baseline)")
    ax.set_title("C. 52 ms Sliding Window (Stride 24 ms)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2, bbox_to_anchor=(0.99, 0.91))

    fig.suptitle("Phase 1 Temporal Importance Profile — ATM-S (SATTC sub-08)", fontsize=12.0, fontweight="bold", y=1.02)
    fig.savefig(fig_dir / "fig1_phase1_temporal_profile.png")
    plt.close(fig)


def _matrix_from_df(df: pd.DataFrame, val_col: str) -> np.ndarray:
    mat = np.zeros((len(TW_KEYS), len(FB_KEYS)), dtype=np.float64)
    lut = df.set_index(["time_window", "freq_band"])
    for i, tw in enumerate(TW_KEYS):
        for j, fb in enumerate(FB_KEYS):
            mat[i, j] = float(lut.loc[(tw, fb), val_col])
    return mat


def _sig_matrix(df: pd.DataFrame) -> np.ndarray:
    mat = np.full((len(TW_KEYS), len(FB_KEYS)), "", dtype=object)
    lut = df.set_index(["time_window", "freq_band"])
    for i, tw in enumerate(TW_KEYS):
        for j, fb in enumerate(FB_KEYS):
            v = lut.loc[(tw, fb), "sig_top1"]
            mat[i, j] = "" if pd.isna(v) else str(v)
    return mat


def fig2_phase2_heatmaps(d: dict, fig_dir: Path) -> None:
    df_atms_fft = d["p2_fft"][d["p2_fft"]["eval_mode"] == "raw_cosine"]
    df_atms_mr = d["p2_mr"][d["p2_mr"]["eval_mode"] == "raw_cosine"]
    c_op = d["corr"]["phase2_operator_check"]["raw_cosine"]

    if d["has_nb"]:
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
        df_nb_i = d["nb_fft"][(d["nb_fft"]["setting"] == "intra-subjects") & (d["nb_fft"]["subject"] == 8)].copy()
        df_nb_e = d["nb_fft"][(d["nb_fft"]["setting"] == "inter-subjects") & (d["nb_fft"]["subject"] == 8)].copy()
        df_nb_i["top1_drop_pct"] = df_nb_i["top1_drop"] * 100.0
        df_nb_e["top1_drop_pct"] = df_nb_e["top1_drop"] * 100.0
        c_ni = d["corr"]["phase2_vs_neurobridge"]["raw_cosine"]["nb_intra_sub08_fft35"]
        c_ne = d["corr"]["phase2_vs_neurobridge"]["raw_cosine"]["nb_inter_sub08_fft35"]
        panels = [
            (axes[0, 0], _matrix_from_df(df_atms_fft, "top1_drop_pct"), _sig_matrix(df_atms_fft),
             "A. ATM-S Raw — Full-Epoch FFT + Tukey\n(Baseline Top-1 = 40.50%, 63-ch, ViT-H-14)", True),
            (axes[0, 1], _matrix_from_df(df_atms_mr, "top1_drop_pct"), _sig_matrix(df_atms_mr),
             f"B. ATM-S Raw — Adaptive Multi-Res STFT\n(vs Panel A: ρ = {c_op['spearman_r']:.3f}, r = {c_op['pearson_r']:.3f})", True),
            (axes[1, 0], _matrix_from_df(df_nb_i, "top1_drop_pct"), None,
             f"C. NeuroBridge Intra sub-08 — FFT + Tukey\n(Base 69.60%, 17-ch, RN50 | vs A: ρ = {c_ni['spearman_r']:.3f}, r = {c_ni['pearson_r']:.3f})", False),
            (axes[1, 1], _matrix_from_df(df_nb_e, "top1_drop_pct"), None,
             f"D. NeuroBridge Inter sub-08 — FFT + Tukey\n(Base 19.90%, 63-ch, RN50 | vs A: ρ = {c_ne['spearman_r']:.3f}, r = {c_ne['pearson_r']:.3f})", False),
        ]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), constrained_layout=True)
        panels = [
            (axes[0], _matrix_from_df(df_atms_fft, "top1_drop_pct"), _sig_matrix(df_atms_fft),
             "A. ATM-S Raw — Full-Epoch FFT + Tukey\n(Baseline Top-1 = 40.50%, 63-ch, ViT-H-14)", True),
            (axes[1], _matrix_from_df(df_atms_mr, "top1_drop_pct"), _sig_matrix(df_atms_mr),
             f"B. ATM-S Raw — Adaptive Multi-Res STFT\n(vs Panel A: ρ = {c_op['spearman_r']:.3f}, r = {c_op['pearson_r']:.3f})", True),
        ]

    for ax, mat, sig, title, has_sig in panels:
        vmax = max(abs(float(mat.min())), abs(float(mat.max())), 5.0)
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.45 * vmax, vmax=vmax, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
        cbar.set_label("Top-1 Drop (pp)", fontsize=8.5)
        cbar.ax.tick_params(labelsize=7.5)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                st = sig[i, j] if has_sig and sig is not None else ""
                tc = "white" if val > 0.60 * vmax else "#111827"
                ax.text(j, i, f"{val:+.1f}" + (f"\n{st}" if st else ""), ha="center", va="center", fontsize=7.6, color=tc, fontweight="bold" if st else "normal")
        ax.set_xticks(np.arange(len(FB_LABELS)))
        ax.set_xticklabels(FB_LABELS, fontsize=8.0)
        ax.set_yticks(np.arange(len(TW_LABELS_FULL)))
        ax.set_yticklabels([l.replace("\n", " ") for l in TW_LABELS_FULL], fontsize=8.0)
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=8)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#D1D5DB")
            sp.set_linewidth(0.7)

    fig.suptitle("Phase 2 Time × Frequency Joint Ablation (35 Cells, Top-1 Drop in pp)\nStars (* q<0.05, ** q<0.01, *** q<0.001) denote BH-FDR-adjusted exact McNemar tests (N = 200 concepts)", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "fig2_phase2_tf_heatmaps.png")
    plt.close(fig)


def fig3_phase3_dose_response(d: dict, fig_dir: Path) -> None:
    rois = d["meta"]["phase3_selected_rois"]
    p3 = d["p3"][d["p3"]["eval_mode"] == "raw_cosine"]
    p3c = d["p3c"][d["p3c"]["eval_mode"] == "raw_cosine"].set_index("roi")
    nb_p3 = d["nb_p3"][d["nb_p3"]["subject"] == 8] if d["has_nb"] else None
    roi_colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6B7280"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), sharey=False)
    plt.subplots_adjust(wspace=0.25)

    ax = axes[0]
    for idx, roi in enumerate(rois):
        sub = p3[(p3["roi"] == roi) & (p3["perturbation"] == "scaling")].sort_values("param_value")
        ax.plot(sub["param_value"], sub["rel_top1_drop_pct"], "-o", color=roi_colors[idx % len(roi_colors)], lw=2.0, ms=4.5, label=f"ATM-S {pretty_roi(roi)}")
    if nb_p3 is not None:
        nb_sub = nb_p3[(nb_p3["roi"] == "T2_152-300ms__theta") & (nb_p3["perturbation"] == "scaling")].sort_values("param_value")
        if len(nb_sub) > 0:
            ax.plot(nb_sub["param_value"], nb_sub["top1_drop"] / nb_sub["baseline_top1"] * 100.0, "--s", color=C_NB_INTRA, lw=1.6, ms=3.8, alpha=0.85, label="NB intra s08 T2×θ")
    ax.axvline(1.0, color="#6B7280", linestyle=":", lw=1.0)
    ax.axhline(0.0, color="#9CA3AF", lw=0.8)
    ax.set_ylim(-6.5, 45.0)
    ax.set_xlabel("Amplitude Scaling Factor α (1.0 = unperturbed)")
    ax.set_ylabel("Relative Top-1 Drop (% of baseline)")
    ax.set_title("A. Amplitude Scaling Dose–Response")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9, ncol=1)

    ax = axes[1]
    for idx, roi in enumerate(rois):
        sub = p3[(p3["roi"] == roi) & (p3["perturbation"] == "phase_rand")].sort_values("param_value")
        y = sub["rel_top1_drop_pct"].values
        sd_rel = (sub["sd_top1_drop_mc_pct"] / (sub["baseline_top1"] * 100.0) * 100.0).values
        col = roi_colors[idx % len(roi_colors)]
        ax.plot(sub["param_value"], y, "-o", color=col, lw=2.0, ms=4.5, label=pretty_roi(roi))
        ax.fill_between(sub["param_value"], y - sd_rel, y + sd_rel, color=col, alpha=0.16)
    if nb_p3 is not None:
        nb_sub = nb_p3[(nb_p3["roi"] == "T2_152-300ms__theta") & (nb_p3["perturbation"] == "phase_rand")].sort_values("param_value")
        if len(nb_sub) > 0:
            ax.plot(nb_sub["param_value"], nb_sub["top1_drop"] / nb_sub["baseline_top1"] * 100.0, "--s", color=C_NB_INTRA, lw=1.6, ms=3.8, alpha=0.85, label="NB s08 T2×θ")
    ax.axhline(0.0, color="#9CA3AF", lw=0.8)
    ax.set_xlabel("Phase Randomization Ratio r (0 = intact, 1 = full)")
    ax.set_ylabel("Relative Top-1 Drop (% of baseline)")
    ax.set_title("B. Phase Randomization (±1 SD, 10 MC)")
    ax.grid(True, linestyle="--", alpha=0.3)
    lines = ["phase(1.0) vs scale(0.0) [pp]:"]
    for roi in rois:
        r_row = p3c.loc[roi]
        lines.append(f"  {pretty_roi(roi):6s}: {r_row['phase_1_mean_drop_pct']:+6.2f} vs {r_row['scaling_0_drop_pct']:+6.2f} (Δ={r_row['diff_phase_minus_scale_pct']:+5.2f})")
    ax.text(0.03, 0.96, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", fontsize=6.4, family="monospace", bbox=dict(boxstyle="round,pad=0.32", fc="#F9FAFB", ec="#D1D5DB", alpha=0.95))

    ax = axes[2]
    for idx, roi in enumerate(rois):
        sub = p3[(p3["roi"] == roi) & (p3["perturbation"] == "gaussian_noise")].sort_values("param_value", ascending=False)
        y = sub["rel_top1_drop_pct"].values
        sd_rel = (sub["sd_top1_drop_mc_pct"] / (sub["baseline_top1"] * 100.0) * 100.0).values
        col = roi_colors[idx % len(roi_colors)]
        ax.plot(sub["param_value"], y, "-o", color=col, lw=2.0, ms=4.5, label=pretty_roi(roi))
        ax.fill_between(sub["param_value"], y - sd_rel, y + sd_rel, color=col, alpha=0.16)
    if nb_p3 is not None:
        nb_sub = nb_p3[(nb_p3["roi"] == "T2_152-300ms__theta") & (nb_p3["perturbation"] == "gaussian_noise")].sort_values("param_value", ascending=False)
        if len(nb_sub) > 0:
            ax.plot(nb_sub["param_value"], nb_sub["top1_drop"] / nb_sub["baseline_top1"] * 100.0, "--s", color=C_NB_INTRA, lw=1.6, ms=3.8, alpha=0.85, label="NB s08 T2×θ")
    ax.invert_xaxis()
    ax.axhline(0.0, color="#9CA3AF", lw=0.8)
    ax.set_xlabel("In-Band Complex Gaussian Noise SNR (dB, worse →)")
    ax.set_ylabel("Relative Top-1 Drop (% of baseline)")
    ax.set_title("C. Gaussian Noise (±1 SD, 10 MC)")
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("Phase 3 Fine-Grained ROI Dose–Response — ATM-S Raw (sub-08)", fontsize=12.0, fontweight="bold", y=1.02)
    fig.savefig(fig_dir / "fig3_phase3_dose_response.png")
    plt.close(fig)


def fig4_sattc_calibration(d: dict, fig_dir: Path) -> None:
    fig = plt.figure(figsize=(14.0, 4.7))
    gs = GridSpec(1, 3, width_ratios=[0.95, 1.15, 1.2], wspace=0.28)
    modes = ["raw_cosine", "sattc_full", "sattc_nosaw"]
    mode_labels = ["Raw Cosine\n(None)", "Full SATTC\n(SAW+CSLS\n+PoE)", "SATTC-NoSAW\n(CSLS+PoE)"]
    mode_colors = [C_ATMS_RAW, C_ATMS_FULL, C_ATMS_NOSAW]

    ax = fig.add_subplot(gs[0])
    bases = d["meta"]["baselines"]
    x = np.arange(3)
    w = 0.34
    t1 = [bases[m]["top1_pct"] for m in modes]
    t5 = [bases[m]["top5_pct"] for m in modes]
    ax.bar(x - w / 2, t1, width=w, color=mode_colors, edgecolor="white", linewidth=0.6)
    ax.bar(x + w / 2, t5, width=w, color=mode_colors, alpha=0.45, edgecolor=mode_colors, linewidth=1.0, hatch="///")
    for idx in range(3):
        ax.text(x[idx] - w / 2, t1[idx] + 1.2, f"{t1[idx]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.text(x[idx] + w / 2, t5[idx] + 1.2, f"{t5[idx]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels, fontsize=8.0)
    ax.set_ylim(0, 95)
    ax.set_ylabel("Retrieval Accuracy (%, N = 200)")
    ax.set_title("A. Baseline Accuracy by Calibration Head")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#4B5563", label="Top-1"),
            mpatches.Patch(facecolor="#4B5563", alpha=0.40, hatch="///", edgecolor="#4B5563", label="Top-5"),
        ],
        loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5,
    )

    ax = fig.add_subplot(gs[1])
    x5 = np.arange(len(TW_SHORT))
    w5 = 0.26
    for idx, (m, col, lbl) in enumerate(zip(modes, mode_colors, ["Raw cosine", "Full SATTC", "SATTC-NoSAW"])):
        sub = d["p1"][d["p1"]["eval_mode"] == m].set_index("condition")
        ax.bar(x5 + (idx - 1) * w5, [float(sub.loc[k, "rel_top1_drop_pct"]) for k in TW_SHORT], width=w5, color=col, edgecolor="white", linewidth=0.5, label=lbl)
    ax.axhline(0, color="#9CA3AF", lw=0.8)
    ax.set_xticks(x5)
    ax.set_xticklabels(TW_LABELS, fontsize=7.9)
    ax.set_xlabel("Time Window (ms)")
    ax.set_ylabel("Relative Top-1 Drop (% of own baseline)")
    ax.set_title("B. Phase 1 Temporal Profile Across Heads")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)

    ax = fig.add_subplot(gs[2])
    conds = [f"{tw}__{fb}" for tw in TW_KEYS for fb in FB_KEYS]
    raw_v = np.array([float(d["p2_fft"][(d["p2_fft"]["eval_mode"] == "raw_cosine") & (d["p2_fft"]["condition"] == c)]["top1_drop_pct"].iloc[0]) for c in conds])
    full_v = np.array([float(d["p2_fft"][(d["p2_fft"]["eval_mode"] == "sattc_full") & (d["p2_fft"]["condition"] == c)]["top1_drop_pct"].iloc[0]) for c in conds])
    nosaw_v = np.array([float(d["p2_fft"][(d["p2_fft"]["eval_mode"] == "sattc_nosaw") & (d["p2_fft"]["condition"] == c)]["top1_drop_pct"].iloc[0]) for c in conds])
    c_rf = d["corr"]["phase2_calibration_check"]["raw_cosine_vs_sattc_full"]
    c_rn = d["corr"]["phase2_calibration_check"]["raw_cosine_vs_sattc_nosaw"]
    lim_lo = min(raw_v.min(), full_v.min(), nosaw_v.min()) - 2.0
    lim_hi = max(raw_v.max(), full_v.max(), nosaw_v.max()) + 2.0
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "--", color="#9CA3AF", lw=1.0, zorder=1, label="Identity (y = x)")
    ax.scatter(raw_v, full_v, color=C_ATMS_FULL, s=36, alpha=0.82, edgecolor="white", linewidth=0.5, label=f"Full SATTC (ρ={c_rf['spearman_r']:.3f}, r={c_rf['pearson_r']:.3f})")
    ax.scatter(raw_v, nosaw_v, color=C_ATMS_NOSAW, marker="^", s=40, alpha=0.85, edgecolor="white", linewidth=0.5, label=f"SATTC-NoSAW (ρ={c_rn['spearman_r']:.3f}, r={c_rn['pearson_r']:.3f})")
    for i in np.argsort(-raw_v)[:3]:
        ax.annotate(pretty_roi(conds[i]), (raw_v[i], nosaw_v[i]), textcoords="offset points", xytext=(-6, 6), ha="right", fontsize=6.8, color="#374151")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel("Raw Cosine Top-1 Drop (pp)")
    ax.set_ylabel("Calibrated Top-1 Drop (pp)")
    ax.set_title("C. Phase 2 35-Cell Consistency vs. Raw Cosine")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    fig.suptitle("Effect of SATTC Test-Time Calibration on Intra-Subject Retrieval & Temporal Dependency (sub-08)", fontsize=11.8, fontweight="bold", y=1.02)
    fig.savefig(fig_dir / "fig4_sattc_calibration_effect.png")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot SATTC sub-08 temporal ablation figures")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--nb-results-dir", type=Path, default=None, help="Optional NeuroBridge temporal_ablation/results directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_rc()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    d = load_data(args.results_dir, args.nb_results_dir)
    fig1_phase1(d, args.fig_dir)
    fig2_phase2_heatmaps(d, args.fig_dir)
    fig3_phase3_dose_response(d, args.fig_dir)
    fig4_sattc_calibration(d, args.fig_dir)
    print(f"[Done] Saved 4 figures at 600 DPI under {args.fig_dir}")


if __name__ == "__main__":
    main()
