#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated numerical verification for SATTC_Temporal_Ablation_Report.md
and sub08_sattc_temporal_summary.csv.

Runs strictly against repository-local files in ``results/sattc_temporal_sub08/``
without requiring external NeuroBridge CSVs (pass ``--nb-results-dir`` to also
cross-verify NeuroBridge reference values in Phase 3 prose).

Usage (from repo root):
  python scripts/sattc_temporal_sub08/verify_sattc_report_numbers.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "sattc_temporal_sub08"
EVAL_MODES = ("raw_cosine", "sattc_full", "sattc_nosaw")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SATTC temporal report and flat summary CSV")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--nb-results-dir", type=Path, default=None)
    args = parser.parse_args()

    results_dir: Path = args.results_dir
    report_path = results_dir / "SATTC_Temporal_Ablation_Report.md"
    flat_path = results_dir / "sub08_sattc_temporal_summary.csv"

    text = report_path.read_text(encoding="utf-8")
    meta = json.loads((results_dir / "run_metadata.json").read_text(encoding="utf-8"))
    corr = json.loads((results_dir / "phase2_cross_arch_corr.json").read_text(encoding="utf-8"))
    p1 = pd.read_csv(results_dir / "phase1_windows_dc.csv")
    u100 = pd.read_csv(results_dir / "phase1_uniform_100ms.csv")
    t2s = pd.read_csv(results_dir / "phase1_t2_split.csv")
    sl52 = pd.read_csv(results_dir / "phase1_sliding_52ms.csv")
    p2_fft = pd.read_csv(results_dir / "phase2_fullepoch_fft_tukey.csv")
    p3 = pd.read_csv(results_dir / "phase3_dose_response.csv")
    p3c = pd.read_csv(results_dir / "phase3_paired_contrast.csv")
    flat = pd.read_csv(flat_path)

    checks: list[tuple[str, str, bool]] = []

    def expect_str(label: str, needle: str) -> None:
        checks.append((label, needle, needle in text))

    def expect_eq(label: str, got: float, exp: float, tol: float = 1e-4) -> None:
        checks.append((label, f"{got} == {exp}", abs(got - exp) <= tol))

    # 1. Metadata & baselines
    expect_str("ckpt_sha256", meta["checkpoint_sha256"])
    expect_str("img_sha256", meta["image_features_sha256"])
    expect_str("n_params", f"{meta['model_meta']['n_params']:,}")
    expect_str("logit_scale_exp", f"{meta['model_meta']['logit_scale_exp']:.4f}")
    expect_str("elapsed_sec", f"{meta['elapsed_sec']:.2f}")
    for mode in EVAL_MODES:
        b = meta["baselines"][mode]
        expect_str(f"base_{mode}_t1", f"{b['top1_pct']:.2f}%")
        expect_str(f"base_{mode}_t5", f"{b['top5_pct']:.2f}%")
        expect_str(f"base_{mode}_hits1", f"{b['top1_hits']}/200")
        expect_str(f"base_{mode}_hits5", f"{b['top5_hits']}/200")

    # 2. Phase 1 T0-T4
    p1_raw = p1[p1["eval_mode"] == "raw_cosine"].set_index("condition")
    p1_ns = p1[p1["eval_mode"] == "sattc_nosaw"].set_index("condition")
    for tw in ("T0", "T1", "T2", "T3", "T4"):
        r = p1_raw.loc[tw]
        expect_str(f"p1_raw_{tw}_drop", f"{r['top1_drop_pct']:+.2f}")
        expect_str(f"p1_raw_{tw}_rel", f"{r['rel_top1_drop_pct']:.2f}%")
        expect_str(f"p1_raw_{tw}_per100", f"{r['per_100ms_drop_pct']:+.2f}")
        expect_str(f"p1_raw_{tw}_bc", f"{int(r['mcnemar_b_top1'])}/{int(r['mcnemar_c_top1'])}")
        expect_str(f"p1_ns_{tw}_drop", f"{p1_ns.loc[tw, 'top1_drop_pct']:+.2f}")
    expect_str("p1_raw_T2_t5", f"+{p1_raw.loc['T2', 'top5_drop_pct']:.2f}")
    expect_str("p1_raw_T1_t5", f"+{p1_raw.loc['T1', 'top5_drop_pct']:.2f}")

    # 3. Uniform 100ms, T2 split, sliding peak
    u_raw = u100[u100["eval_mode"] == "raw_cosine"].set_index("condition")
    expect_str("u1_drop", f"+{u_raw.loc['U1_100-200ms', 'top1_drop_pct']:.2f}")
    expect_str("u1_rel", f"{u_raw.loc['U1_100-200ms', 'rel_top1_drop_pct']:.2f}%")
    expect_str("u2_drop", f"+{u_raw.loc['U2_200-300ms', 'top1_drop_pct']:.2f}")
    expect_str("u2_rel", f"{u_raw.loc['U2_200-300ms', 'rel_top1_drop_pct']:.2f}%")

    t2_raw = t2s[t2s["eval_mode"] == "raw_cosine"].set_index("condition")
    t2_ns = t2s[t2s["eval_mode"] == "sattc_nosaw"].set_index("condition")
    expect_str("t2a_raw", f"+{t2_raw.loc['T2a_152-200ms', 'top1_drop_pct']:.2f}")
    expect_str("t2b_raw", f"+{t2_raw.loc['T2b_200-300ms', 'top1_drop_pct']:.2f}")
    expect_str("t2a_ns", f"+{t2_ns.loc['T2a_152-200ms', 'top1_drop_pct']:.2f}")
    expect_str("t2b_ns", f"+{t2_ns.loc['T2b_200-300ms', 'top1_drop_pct']:.2f}")

    peak_sl = sl52[sl52["eval_mode"] == "raw_cosine"].sort_values("top1_drop_pct", ascending=False).iloc[0]
    expect_str("sl_peak_name", peak_sl["condition"])
    expect_str("sl_peak_drop", f"+{peak_sl['top1_drop_pct']:.2f}")

    # 4. Phase 2 top-8 & marginals
    f_raw = p2_fft[p2_fft["eval_mode"] == "raw_cosine"].sort_values("top1_drop_pct", ascending=False)
    for i in range(8):
        r = f_raw.iloc[i]
        expect_str(f"p2_top{i+1}_cond", r["condition"])
        expect_str(f"p2_top{i+1}_drop", f"+{r['top1_drop_pct']:.2f}")
        expect_str(f"p2_top{i+1}_rel", f"{r['rel_top1_drop_pct']:.2f}%")
    for tw, val in corr["phase2_marginal_summary"]["raw_cosine"]["by_time_window"].items():
        expect_str(f"marg_tw_{tw}", f"{val:.3f}")
    for fb, val in corr["phase2_marginal_summary"]["raw_cosine"]["by_freq_band"].items():
        expect_str(f"marg_fb_{fb}", f"{val:.3f}")

    # 5. Correlations
    expect_str("op_raw_rho", f"{corr['phase2_operator_check']['raw_cosine']['spearman_r']:.4f}")
    expect_str("op_raw_r", f"{corr['phase2_operator_check']['raw_cosine']['pearson_r']:.4f}")
    expect_str("op_full_r", f"{corr['phase2_operator_check']['sattc_full']['pearson_r']:.4f}")
    expect_str("op_ns_rho", f"{corr['phase2_operator_check']['sattc_nosaw']['spearman_r']:.4f}")
    expect_str("op_ns_r", f"{corr['phase2_operator_check']['sattc_nosaw']['pearson_r']:.4f}")
    expect_str("cal_rf_r", f"{corr['phase2_calibration_check']['raw_cosine_vs_sattc_full']['pearson_r']:.4f}")
    expect_str("cal_rf_rho", f"{corr['phase2_calibration_check']['raw_cosine_vs_sattc_full']['spearman_r']:.4f}")
    expect_str("cal_rn_r", f"{corr['phase2_calibration_check']['raw_cosine_vs_sattc_nosaw']['pearson_r']:.4f}")
    expect_str("cal_rn_rho", f"{corr['phase2_calibration_check']['raw_cosine_vs_sattc_nosaw']['spearman_r']:.4f}")

    if corr.get("phase1_vs_neurobridge", {}).get("raw_cosine"):
        for nb_key in ("nb_intra_sub08", "nb_inter_sub08", "nb_intra_grp", "nb_inter_grp"):
            for suffix in ("p1", "u100", "sl52"):
                c = corr["phase1_vs_neurobridge"]["raw_cosine"][f"{nb_key}_{suffix}"]
                expect_str(f"p1_{nb_key}_{suffix}_r", f"{c['pearson_r']:.4f}")
                expect_str(f"p1_{nb_key}_{suffix}_rho", f"{c['spearman_r']:.4f}")
            for suffix in ("fft35", "mr35"):
                c = corr["phase2_vs_neurobridge"]["raw_cosine"][f"{nb_key}_{suffix}"]
                expect_str(f"p2_{nb_key}_{suffix}_r", f"{c['pearson_r']:.4f}")
                expect_str(f"p2_{nb_key}_{suffix}_rho", f"{c['spearman_r']:.4f}")

    # 6. Phase 3 contrast & key relative drops
    for _, r in p3c.iterrows():
        if r["eval_mode"] == "sattc_full" and r["roi"] != "T2_152-300ms__theta":
            continue
        expect_str(f"p3c_{r['eval_mode']}_{r['roi']}_sc", f"{r['scaling_0_drop_pct']:+.2f}")
        expect_str(f"p3c_{r['eval_mode']}_{r['roi']}_ph", f"{r['phase_1_mean_drop_pct']:+.2f}")
        expect_str(f"p3c_{r['eval_mode']}_{r['roi']}_sd", f"{r['phase_1_sd_mc_pct']:.2f}")
        expect_str(f"p3c_{r['eval_mode']}_{r['roi']}_diff", f"{r['diff_phase_minus_scale_pct']:+.2f}")

    p3_r = p3[(p3["eval_mode"] == "raw_cosine") & (p3["roi"] == "T2_152-300ms__theta")]
    for pert, val in (("scaling", 0.0), ("scaling", 2.0), ("phase_rand", 1.0), ("gaussian_noise", -10.0)):
        rel = float(p3_r[(p3_r["perturbation"] == pert) & (p3_r["param_value"] == val)]["rel_top1_drop_pct"].iloc[0])
        expect_str(f"p3_atms_theta_{pert}_{val}", f"{rel:.2f}%")

    if args.nb_results_dir is not None and args.nb_results_dir.is_dir():
        nb_p3 = pd.read_csv(args.nb_results_dir / "revision_comment2_tf" / "phase3_fullepoch_per_subject.csv")
        s8 = nb_p3[(nb_p3["subject"] == 8) & (nb_p3["roi"] == "T2_152-300ms__theta")]
        base_nb = float(s8["baseline_top1"].iloc[0]) * 100.0
        for pert, val in (("scaling", 0.0), ("scaling", 2.0), ("phase_rand", 1.0), ("gaussian_noise", -10.0)):
            dr = float(s8[(s8["perturbation"] == pert) & (s8["param_value"] == val)]["top1_drop"].iloc[0]) * 100.0
            expect_str(f"p3_nb_theta_{pert}_{val}", f"{dr/base_nb*100:.2f}%")

    # 7. Flat summary CSV integrity check (all 66 rows)
    checks.append(("flat_row_count", f"{len(flat)} == 66", len(flat) == 66))
    flat_lut = flat.set_index(["phase", "condition"])
    for m in EVAL_MODES:
        b = meta["baselines"][m]
        expect_eq(f"flat_base_{m}_t1", float(flat_lut.loc[("baseline", "original"), f"{m}_top1"]), float(b["top1"]) * 100.0)
        expect_eq(f"flat_base_{m}_t5", float(flat_lut.loc[("baseline", "original"), f"{m}_top5"]), float(b["top5"]) * 100.0)
        for ptag, df_src in (
            ("phase1_windows_dc", p1),
            ("phase1_uniform_100ms", u100),
            ("phase1_t2_split", t2s),
            ("phase2_fft_tukey", p2_fft),
        ):
            sub_m = df_src[df_src["eval_mode"] == m].set_index("condition")
            for cond in sub_m.index:
                expect_eq(f"flat_{ptag}_{cond}_{m}_t1", float(flat_lut.loc[(ptag, cond), f"{m}_top1"]), float(sub_m.loc[cond, "top1"]) * 100.0)
                expect_eq(f"flat_{ptag}_{cond}_{m}_d1", float(flat_lut.loc[(ptag, cond), f"{m}_top1_drop_pp"]), float(sub_m.loc[cond, "top1_drop_pct"]))

    # 8. Figures exist & referenced
    for fn in (
        "fig1_phase1_temporal_profile.png",
        "fig2_phase2_tf_heatmaps.png",
        "fig3_phase3_dose_response.png",
        "fig4_sattc_calibration_effect.png",
    ):
        checks.append((f"fig_exists_{fn}", fn, (results_dir / "figures" / fn).is_file()))
        expect_str(f"fig_ref_{fn}", f"figures/{fn}")

    failed = [c for c in checks if not c[2]]
    print(f"[Verify SATTC Temporal Package] {len(checks) - len(failed)}/{len(checks)} checks passed.")
    if failed:
        for lbl, detail, _ in failed[:20]:
            print(f"  FAIL: {lbl} ({detail})")
        return 1
    print("  ALL CHECKS PASSED (0 mismatches).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
