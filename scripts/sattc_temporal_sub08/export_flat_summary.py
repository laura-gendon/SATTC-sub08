#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export a flat summary CSV aligned with results/sattc_band_sub08/sub08_sattc_band_results.csv.

Zero-GPU deterministic aggregation reading the per-phase CSV/JSON outputs in
``results/sattc_temporal_sub08/`` and writing ``sub08_sattc_temporal_summary.csv``
(values in % scale formatted to 4 decimals).

Usage (from repo root):
  python scripts/sattc_temporal_sub08/export_flat_summary.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "sattc_temporal_sub08"
EVAL_MODES = ("raw_cosine", "sattc_full", "sattc_nosaw")
PHASE3_KEY_SPECS = (
    ("scaling", 0.0, "scaling_0.0"),
    ("scaling", 2.0, "scaling_2.0"),
    ("phase_rand", 1.0, "phase_rand_1.0"),
    ("gaussian_noise", -10.0, "gaussian_noise_-10.0"),
)


def fmt(val: float) -> str:
    return f"{float(val):.4f}"


def build_summary(results_dir: Path) -> list[dict[str, str]]:
    meta = json.loads((results_dir / "run_metadata.json").read_text(encoding="utf-8"))
    rows: list[dict[str, str]] = []

    # 1. Baseline (1 row)
    base_row: dict[str, str] = {"phase": "baseline", "condition": "original"}
    for m in EVAL_MODES:
        b = meta["baselines"][m]
        base_row[f"{m}_top1"] = fmt(float(b["top1"]) * 100.0)
        base_row[f"{m}_top5"] = fmt(float(b["top5"]) * 100.0)
        base_row[f"{m}_top1_drop_pp"] = fmt(0.0)
    rows.append(base_row)

    # 2. Phase 1 broad windows (5 rows), uniform 100ms (10 rows), T2 split (3 rows)
    for phase_tag, csv_name in (
        ("phase1_windows_dc", "phase1_windows_dc.csv"),
        ("phase1_uniform_100ms", "phase1_uniform_100ms.csv"),
        ("phase1_t2_split", "phase1_t2_split.csv"),
    ):
        df = pd.read_csv(results_dir / csv_name)
        conds = df[df["eval_mode"] == "raw_cosine"]["condition"].tolist()
        luts = {m: df[df["eval_mode"] == m].set_index("condition") for m in EVAL_MODES}
        for c in conds:
            r: dict[str, str] = {"phase": phase_tag, "condition": c}
            for m in EVAL_MODES:
                sr = luts[m].loc[c]
                r[f"{m}_top1"] = fmt(float(sr["top1"]) * 100.0)
                r[f"{m}_top5"] = fmt(float(sr["top5"]) * 100.0)
                r[f"{m}_top1_drop_pp"] = fmt(float(sr["top1_drop_pct"]))
            rows.append(r)

    # 3. Phase 2 35-cell full-epoch FFT+Tukey (35 rows)
    p2 = pd.read_csv(results_dir / "phase2_fullepoch_fft_tukey.csv")
    conds_35 = p2[p2["eval_mode"] == "raw_cosine"]["condition"].tolist()
    luts_p2 = {m: p2[p2["eval_mode"] == m].set_index("condition") for m in EVAL_MODES}
    for c in conds_35:
        r = {"phase": "phase2_fft_tukey", "condition": c}
        for m in EVAL_MODES:
            sr = luts_p2[m].loc[c]
            r[f"{m}_top1"] = fmt(float(sr["top1"]) * 100.0)
            r[f"{m}_top5"] = fmt(float(sr["top5"]) * 100.0)
            r[f"{m}_top1_drop_pp"] = fmt(float(sr["top1_drop_pct"]))
        rows.append(r)

    # 4. Phase 3 key levels (3 ROIs x 4 key levels = 12 rows)
    p3 = pd.read_csv(results_dir / "phase3_dose_response.csv")
    rois = meta["phase3_selected_rois"]
    for roi in rois:
        for pert, pval, ptag in PHASE3_KEY_SPECS:
            r = {"phase": "phase3_key", "condition": f"{roi}__{ptag}"}
            for m in EVAL_MODES:
                sub = p3[(p3["eval_mode"] == m) & (p3["roi"] == roi) & (p3["perturbation"] == pert) & (p3["param_value"] == pval)]
                assert len(sub) == 1, f"Expected 1 row for {m} {roi} {pert} {pval}, got {len(sub)}"
                sr = sub.iloc[0]
                r[f"{m}_top1"] = fmt(float(sr["mean_top1"]) * 100.0)
                r[f"{m}_top5"] = fmt(float(sr["mean_top5"]) * 100.0)
                r[f"{m}_top1_drop_pp"] = fmt(float(sr["mean_top1_drop_pct"]))
            rows.append(r)

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Export flat SATTC temporal summary CSV")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    rows = build_summary(args.results_dir)
    out_path = args.results_dir / "sub08_sattc_temporal_summary.csv"
    fieldnames = ["phase", "condition"] + [
        f"{m}_{col}" for m in EVAL_MODES for col in ("top1", "top5", "top1_drop_pp")
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Done] Wrote {len(rows)} rows to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
