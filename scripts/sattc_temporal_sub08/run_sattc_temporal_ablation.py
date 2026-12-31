#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Main runner for the cross-architecture Temporal Ablation on ATM-S (SATTC sub-08).

Runs all three temporal ablation phases on THINGS-EEG2 sub-08 (N=200 test concepts,
63 channels, 250 Hz, 0-1000 ms) using the frozen sub-08_final.pth checkpoint and
OpenCLIP ViT-H-14 test image features, evaluating all three scoring heads on the
exact same perturbed embeddings:
  - raw_cosine   (primary: L2-normalized cosine similarity)
  - sattc_full   (official SATTC default: SAW + Auto-ImgWhiten + Ada-CSLS + MNN-PoE)
  - sattc_nosaw  (whitening disabled: Ada-CSLS + MNN-PoE only)

Optionally computes cross-architecture correlations against precomputed NeuroBridge
sub-08 (intra 17-ch EEGProject+RN50 & inter 63-ch TSConv+RN50) and 10-subject group
means when ``--nb-results-dir`` is provided.

Usage (from repo root):
  python scripts/sattc_temporal_sub08/run_sattc_temporal_ablation.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from atms_model import load_atms_checkpoint  # noqa: E402
from sattc_calibration import (  # noqa: E402
    EVAL_MODES,
    SATTCConfig,
    eval_similarity_matrix,
    score_all_heads,
    subject_adaptive_whiten,
)
from temporal_operators import (  # noqa: E402
    ALPHA_LEVELS,
    BAND_ORDER,
    PHASE_RAND_LEVELS,
    SHORT_TW_NAMES,
    SLIDING_52MS_WINDOWS,
    SNR_LEVELS_DB,
    T2_SPLIT_WINDOWS,
    TIME_WINDOWS,
    TW_ORDER,
    UNIFORM_100MS_WINDOWS,
    apply_fullepoch_perturbation,
    bh_adjust,
    extract_band_reflect_fft,
    mcnemar_exact,
    op_dc_mean,
    op_fullepoch_fft_tukey,
    op_multires_stft,
    paired_bootstrap_ci,
    sig_stars,
)

DEFAULT_CKPT = REPO_ROOT / "data" / "checkpoints" / "sub-08_final.pth"
DEFAULT_EEG_TEST = REPO_ROOT / "data" / "things_eeg" / "preprocessed_eeg" / "sub-08" / "test.npy"
DEFAULT_IMG_FEATS = REPO_ROOT / "data" / "things_eeg" / "image_feature" / "ViT-H-14_features_test.pt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "sattc_temporal_sub08"

SUBJECT_ID = 8
EXPECTED_RAW_TOP1 = 0.405  # 81 / 200
EXPECTED_RAW_TOP5 = 0.740  # 148 / 200
MC_REPEATS = 10
RNG_BASE_SEED = 20261230


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_sub08_eeg(path: Path) -> np.ndarray:
    raw = np.load(str(path), allow_pickle=True)
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raw = raw.item()["preprocessed_eeg_data"]
    if raw.ndim == 5:
        avg = raw.mean(axis=(1, 2))
    elif raw.ndim == 4:
        avg = raw.mean(axis=1)
    else:
        raise ValueError(f"Unexpected test.npy shape: {raw.shape}")
    assert avg.shape == (200, 63, 250), f"Unexpected averaged shape: {avg.shape}"
    return avg.astype(np.float32)


def load_img_features(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    img_feats = obj["img_features"].float().to(device)
    assert tuple(img_feats.shape) == (200, 1024), f"Unexpected img_features shape: {img_feats.shape}"
    img_norm = F.normalize(img_feats, dim=1, eps=1e-12)
    cfg = SATTCConfig()
    img_whitened = subject_adaptive_whiten(
        img_feats, shrink=cfg.global_whiten_auto_shrink, diag=cfg.global_whiten_auto_diag
    )
    return img_feats, img_norm, img_whitened


@torch.inference_mode()
def evaluate_eeg_all_heads(
    eeg_np: np.ndarray,
    model: torch.nn.Module,
    sids: torch.Tensor,
    img_feats: torch.Tensor,
    img_norm: torch.Tensor,
    img_whitened: torch.Tensor,
    logit_scale_exp: float,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    x = torch.from_numpy(eeg_np).to(device, non_blocking=True)
    eeg_feats = model(x, subject_ids=sids)
    sims = score_all_heads(eeg_feats, img_feats, img_norm, img_whitened, logit_scale_exp)
    return {mode: eval_similarity_matrix(sims[mode]) for mode in EVAL_MODES}


def compute_corr(x: list[float], y: list[float]) -> dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return {"pearson_r": float("nan"), "pearson_p": float("nan"), "spearman_r": float("nan"), "spearman_p": float("nan")}
    pr, pp = pearsonr(xa, ya)
    sr, sp = spearmanr(xa, ya)
    return {
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(pp),
        "spearman_r": round(float(sr), 4),
        "spearman_p": float(sp),
    }


def make_phase1_row(
    mode: str,
    condition: str,
    start_sample: int,
    end_sample: int,
    start_ms: int,
    end_ms: int,
    duration_ms: int,
    base: dict[str, Any],
    abl: dict[str, Any],
    boot_seed: int,
) -> dict[str, Any]:
    d1 = base["top1"] - abl["top1"]
    d5 = base["top5"] - abl["top5"]
    rel1 = (d1 / base["top1"] * 100.0) if base["top1"] > 0 else 0.0
    rel5 = (d5 / base["top5"] * 100.0) if base["top5"] > 0 else 0.0
    per100_abs = d1 / (duration_ms / 100.0)
    per100_rel = rel1 / (duration_ms / 100.0)
    mc1 = mcnemar_exact(base["ok1"], abl["ok1"])
    mc5 = mcnemar_exact(base["ok5"], abl["ok5"])
    lo1, hi1 = paired_bootstrap_ci(base["ok1"], abl["ok1"], seed=boot_seed)
    lo5, hi5 = paired_bootstrap_ci(base["ok5"], abl["ok5"], seed=boot_seed + 1)
    return {
        "eval_mode": mode,
        "condition": condition,
        "start_sample": start_sample,
        "end_sample": end_sample,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": duration_ms,
        "baseline_top1": round(base["top1"], 6),
        "baseline_top5": round(base["top5"], 6),
        "top1": round(abl["top1"], 6),
        "top5": round(abl["top5"], 6),
        "top1_drop": round(d1, 6),
        "top5_drop": round(d5, 6),
        "top1_drop_pct": round(d1 * 100.0, 4),
        "top5_drop_pct": round(d5 * 100.0, 4),
        "rel_top1_drop_pct": round(rel1, 4),
        "rel_top5_drop_pct": round(rel5, 4),
        "per_100ms_drop_pct": round(per100_abs * 100.0, 4),
        "per_100ms_rel_pct": round(per100_rel, 4),
        "ci95_lo_pct": round(lo1 * 100.0, 4),
        "ci95_hi_pct": round(hi1 * 100.0, 4),
        "top5_ci95_lo_pct": round(lo5 * 100.0, 4),
        "top5_ci95_hi_pct": round(hi5 * 100.0, 4),
        "mcnemar_b_top1": mc1["mcnemar_b"],
        "mcnemar_c_top1": mc1["mcnemar_c"],
        "mcnemar_p_top1": mc1["mcnemar_p"],
        "mcnemar_b_top5": mc5["mcnemar_b"],
        "mcnemar_c_top5": mc5["mcnemar_c"],
        "mcnemar_p_top5": mc5["mcnemar_p"],
    }


def apply_fdr_by_mode(rows: list[dict[str, Any]], p_col: str, q_col: str) -> None:
    for mode in EVAL_MODES:
        idxs = [i for i, r in enumerate(rows) if r["eval_mode"] == mode]
        ps = [float(rows[i][p_col]) for i in idxs]
        qs = bh_adjust(ps)
        for i, q in zip(idxs, qs):
            rows[i][q_col] = q
            if q_col == "q_fdr_top1":
                rows[i]["sig_top1"] = sig_stars(q)
            elif q_col == "q_fdr_top5":
                rows[i]["sig_top5"] = sig_stars(q)


def load_neurobridge_refs(nb_results_root: Path) -> dict[str, Any]:
    """Load precomputed NeuroBridge sub-08 (intra/inter) and 10-subj means (read-only)."""
    refs: dict[str, Any] = {}

    p1 = pd.read_csv(nb_results_root / "phase1_window_group_dc_unified" / "per_subject_condition.csv")
    u100 = pd.read_csv(nb_results_root / "revision_comment1_temporal" / "uniform_100ms_per_subject.csv")
    sl52 = pd.read_csv(nb_results_root / "revision_comment1_temporal" / "sliding_52ms_per_subject.csv")
    fft35 = pd.read_csv(nb_results_root / "revision_comment2_tf" / "fullepoch_fft_tukey_per_subject.csv")
    mr35 = pd.read_csv(nb_results_root / "revision_comment2_tf" / "multires_stft_per_subject.csv")

    for setting, short in (("intra-subjects", "nb_intra"), ("inter-subjects", "nb_inter")):
        s_p1 = p1[(p1["setting"] == setting) & (p1["subject"] == 8)].set_index("condition")
        g_p1 = p1[p1["setting"] == setting].groupby("condition")["mean_top1_drop"].mean()
        refs[f"{short}_sub08_p1"] = [float(s_p1.loc[SHORT_TW_NAMES[t], "mean_top1_drop"]) * 100.0 for t in TW_ORDER]
        refs[f"{short}_grp_p1"] = [float(g_p1.loc[SHORT_TW_NAMES[t]]) * 100.0 for t in TW_ORDER]

        u_names = [w["name"] for w in UNIFORM_100MS_WINDOWS]
        s_u = u100[(u100["setting"] == setting) & (u100["subject"] == 8)].set_index("condition")
        g_u = u100[u100["setting"] == setting].groupby("condition")["top1_drop"].mean()
        refs[f"{short}_sub08_u100"] = [float(s_u.loc[n, "top1_drop"]) * 100.0 for n in u_names]
        refs[f"{short}_grp_u100"] = [float(g_u.loc[n]) * 100.0 for n in u_names]

        sl_names = [w["name"] for w in SLIDING_52MS_WINDOWS]
        s_sl = sl52[(sl52["setting"] == setting) & (sl52["subject"] == 8)].set_index("condition")
        g_sl = sl52[sl52["setting"] == setting].groupby("condition")["top1_drop"].mean()
        refs[f"{short}_sub08_sl52"] = [float(s_sl.loc[n, "top1_drop"]) * 100.0 for n in sl_names]
        refs[f"{short}_grp_sl52"] = [float(g_sl.loc[n]) * 100.0 for n in sl_names]

        conds_35 = [f"{tw}__{fb}" for tw in TW_ORDER for fb in BAND_ORDER]
        s_f = fft35[(fft35["setting"] == setting) & (fft35["subject"] == 8)].set_index("condition")
        g_f = fft35[fft35["setting"] == setting].groupby("condition")["top1_drop"].mean()
        refs[f"{short}_sub08_fft35"] = [float(s_f.loc[c, "top1_drop"]) * 100.0 for c in conds_35]
        refs[f"{short}_grp_fft35"] = [float(g_f.loc[c]) * 100.0 for c in conds_35]

        s_m = mr35[(mr35["setting"] == setting) & (mr35["subject"] == 8)].set_index("condition")
        g_m = mr35[mr35["setting"] == setting].groupby("condition")["top1_drop"].mean()
        refs[f"{short}_sub08_mr35"] = [float(s_m.loc[c, "top1_drop"]) * 100.0 for c in conds_35]
        refs[f"{short}_grp_mr35"] = [float(g_m.loc[c]) * 100.0 for c in conds_35]

    return refs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SATTC / ATM-S sub-08 temporal ablation runner")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="Path to sub-08_final.pth")
    parser.add_argument("--eeg-test", type=Path, default=DEFAULT_EEG_TEST, help="Path to sub-08/test.npy")
    parser.add_argument("--img-feats", type=Path, default=DEFAULT_IMG_FEATS, help="Path to ViT-H-14_features_test.pt")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for CSV/JSON results")
    parser.add_argument(
        "--nb-results-dir",
        type=Path,
        default=None,
        help="Optional NeuroBridge temporal_ablation/results directory for cross-architecture correlations",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Torch device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    results_dir = args.output_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"[SATTC Temporal Ablation] device={device} | results={_display_path(results_dir)}")

    model, model_meta = load_atms_checkpoint(args.ckpt, device, num_subjects=9, use_swl=False)
    print(
        f"  Loaded ATMS strictly: {model_meta['n_keys']} keys, "
        f"{model_meta['n_params']:,} params, exp(logit_scale)={model_meta['logit_scale_exp']:.4f}"
    )
    eeg = load_sub08_eeg(args.eeg_test)
    img_feats, img_norm, img_whitened = load_img_features(args.img_feats, device)
    sids = torch.full((eeg.shape[0],), SUBJECT_ID, dtype=torch.long, device=device)

    base = evaluate_eeg_all_heads(
        eeg, model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
    )
    print("\n=== Baseline Verification (THINGS-EEG2 sub-08, 200 concepts) ===")
    for m in EVAL_MODES:
        print(
            f"  {m:14s}: Top-1 = {base[m]['top1']*100:.2f}% ({int(base[m]['ok1'].sum())}/200) | "
            f"Top-5 = {base[m]['top5']*100:.2f}% ({int(base[m]['ok5'].sum())}/200)"
        )
    assert abs(base["raw_cosine"]["top1"] - EXPECTED_RAW_TOP1) < 1e-6, f"Raw Top-1 mismatch: {base['raw_cosine']['top1']}"
    assert abs(base["raw_cosine"]["top5"] - EXPECTED_RAW_TOP5) < 1e-6, f"Raw Top-5 mismatch: {base['raw_cosine']['top5']}"
    print("  [PASS] raw_cosine baseline matches reported 40.50% / 74.00% exactly.")

    # Phase 1
    print("\n=== Phase 1: Broad Windows & Duration Controls ===")
    p1_rows: list[dict[str, Any]] = []
    for idx, (tw_key, (s, e)) in enumerate(TIME_WINDOWS.items()):
        s_ms, e_ms = int(round(s * 1000 / 250.0)), int(round(e * 1000 / 250.0))
        res = evaluate_eeg_all_heads(
            op_dc_mean(eeg, s, e), model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
        )
        for m in EVAL_MODES:
            p1_rows.append(
                make_phase1_row(
                    m, SHORT_TW_NAMES[tw_key], s, e, s_ms, e_ms, e_ms - s_ms,
                    base[m], res[m], RNG_BASE_SEED + 100 + idx * 10 + EVAL_MODES.index(m),
                )
            )
    apply_fdr_by_mode(p1_rows, "mcnemar_p_top1", "q_fdr_top1")
    apply_fdr_by_mode(p1_rows, "mcnemar_p_top5", "q_fdr_top5")
    write_csv(results_dir / "phase1_windows_dc.csv", p1_rows)

    u100_rows: list[dict[str, Any]] = []
    for idx, w in enumerate(UNIFORM_100MS_WINDOWS):
        res = evaluate_eeg_all_heads(
            op_dc_mean(eeg, w["start"], w["end"]), model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
        )
        for m in EVAL_MODES:
            u100_rows.append(
                make_phase1_row(
                    m, w["name"], w["start"], w["end"], w["start_ms"], w["end_ms"], w["duration_ms"],
                    base[m], res[m], RNG_BASE_SEED + 200 + idx * 10 + EVAL_MODES.index(m),
                )
            )
    apply_fdr_by_mode(u100_rows, "mcnemar_p_top1", "q_fdr_top1")
    apply_fdr_by_mode(u100_rows, "mcnemar_p_top5", "q_fdr_top5")
    write_csv(results_dir / "phase1_uniform_100ms.csv", u100_rows)

    t2s_rows: list[dict[str, Any]] = []
    for idx, w in enumerate(T2_SPLIT_WINDOWS):
        res = evaluate_eeg_all_heads(
            op_dc_mean(eeg, w["start"], w["end"]), model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
        )
        for m in EVAL_MODES:
            t2s_rows.append(
                make_phase1_row(
                    m, w["name"], w["start"], w["end"], w["start_ms"], w["end_ms"], w["duration_ms"],
                    base[m], res[m], RNG_BASE_SEED + 300 + idx * 10 + EVAL_MODES.index(m),
                )
            )
    apply_fdr_by_mode(t2s_rows, "mcnemar_p_top1", "q_fdr_top1")
    apply_fdr_by_mode(t2s_rows, "mcnemar_p_top5", "q_fdr_top5")
    write_csv(results_dir / "phase1_t2_split.csv", t2s_rows)

    sl_rows: list[dict[str, Any]] = []
    for idx, w in enumerate(SLIDING_52MS_WINDOWS):
        res = evaluate_eeg_all_heads(
            op_dc_mean(eeg, w["start"], w["end"]), model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
        )
        for m in EVAL_MODES:
            sl_rows.append(
                make_phase1_row(
                    m, w["name"], w["start"], w["end"], w["start_ms"], w["end_ms"], w["duration_ms"],
                    base[m], res[m], RNG_BASE_SEED + 400 + idx * 10 + EVAL_MODES.index(m),
                )
            )
    apply_fdr_by_mode(sl_rows, "mcnemar_p_top1", "q_fdr_top1")
    apply_fdr_by_mode(sl_rows, "mcnemar_p_top5", "q_fdr_top5")
    write_csv(results_dir / "phase1_sliding_52ms.csv", sl_rows)

    # Phase 2
    print("\n=== Phase 2: 35-Cell Time x Frequency Joint Ablation ===")
    band_caches: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for fb_name in BAND_ORDER:
        xb, Xb, mask, _ = extract_band_reflect_fft(eeg, fb_name)
        band_caches[fb_name] = (xb, Xb, mask)

    fft_rows: list[dict[str, Any]] = []
    mr_rows: list[dict[str, Any]] = []
    cond_idx = 0
    for tw_key in TW_ORDER:
        tw = TIME_WINDOWS[tw_key]
        for fb_name in BAND_ORDER:
            cond = f"{tw_key}__{fb_name}"
            xb = band_caches[fb_name][0]
            eeg_fft = op_fullepoch_fft_tukey(eeg, tw, fb_name, x_band=xb)
            eeg_mr = op_multires_stft(eeg, tw, fb_name)
            res_fft = evaluate_eeg_all_heads(
                eeg_fft, model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
            )
            res_mr = evaluate_eeg_all_heads(
                eeg_mr, model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
            )
            for m in EVAL_MODES:
                for target_list, res, offset in ((fft_rows, res_fft, 1000), (mr_rows, res_mr, 2000)):
                    d1 = base[m]["top1"] - res[m]["top1"]
                    d5 = base[m]["top5"] - res[m]["top5"]
                    mc1 = mcnemar_exact(base[m]["ok1"], res[m]["ok1"])
                    mc5 = mcnemar_exact(base[m]["ok5"], res[m]["ok5"])
                    lo1, hi1 = paired_bootstrap_ci(
                        base[m]["ok1"], res[m]["ok1"], seed=RNG_BASE_SEED + offset + cond_idx * 10 + EVAL_MODES.index(m)
                    )
                    target_list.append(
                        {
                            "eval_mode": m,
                            "condition": cond,
                            "time_window": tw_key,
                            "freq_band": fb_name,
                            "baseline_top1": round(base[m]["top1"], 6),
                            "baseline_top5": round(base[m]["top5"], 6),
                            "top1": round(res[m]["top1"], 6),
                            "top5": round(res[m]["top5"], 6),
                            "top1_drop": round(d1, 6),
                            "top5_drop": round(d5, 6),
                            "top1_drop_pct": round(d1 * 100.0, 4),
                            "top5_drop_pct": round(d5 * 100.0, 4),
                            "rel_top1_drop_pct": round((d1 / base[m]["top1"] * 100.0) if base[m]["top1"] > 0 else 0.0, 4),
                            "ci95_lo_pct": round(lo1 * 100.0, 4),
                            "ci95_hi_pct": round(hi1 * 100.0, 4),
                            "mcnemar_b_top1": mc1["mcnemar_b"],
                            "mcnemar_c_top1": mc1["mcnemar_c"],
                            "mcnemar_p_top1": mc1["mcnemar_p"],
                            "mcnemar_b_top5": mc5["mcnemar_b"],
                            "mcnemar_c_top5": mc5["mcnemar_c"],
                            "mcnemar_p_top5": mc5["mcnemar_p"],
                        }
                    )
            cond_idx += 1

    for target_list in (fft_rows, mr_rows):
        apply_fdr_by_mode(target_list, "mcnemar_p_top1", "q_fdr_top1")
        apply_fdr_by_mode(target_list, "mcnemar_p_top5", "q_fdr_top5")

    write_csv(results_dir / "phase2_fullepoch_fft_tukey.csv", fft_rows)
    write_csv(results_dir / "phase2_multires_stft.csv", mr_rows)

    raw_fft_sorted = sorted(
        [r for r in fft_rows if r["eval_mode"] == "raw_cosine"], key=lambda x: -x["top1_drop_pct"]
    )

    # Correlations
    conds_35 = [f"{tw}__{fb}" for tw in TW_ORDER for fb in BAND_ORDER]
    u_names = [w["name"] for w in UNIFORM_100MS_WINDOWS]
    sl_names = [w["name"] for w in SLIDING_52MS_WINDOWS]

    def vec_p1(rows: list[dict[str, Any]], mode: str, keys: list[str]) -> list[float]:
        d = {r["condition"]: float(r["top1_drop_pct"]) for r in rows if r["eval_mode"] == mode}
        return [d[k] for k in keys]

    def vec_p2(rows: list[dict[str, Any]], mode: str) -> list[float]:
        d = {r["condition"]: float(r["top1_drop_pct"]) for r in rows if r["eval_mode"] == mode}
        return [d[c] for c in conds_35]

    corr_out: dict[str, Any] = {
        "phase2_operator_check": {},
        "phase2_calibration_check": {},
        "phase2_vs_neurobridge": {},
        "phase1_vs_neurobridge": {},
        "phase2_marginal_summary": {},
    }

    for m in EVAL_MODES:
        corr_out["phase2_operator_check"][m] = compute_corr(vec_p2(fft_rows, m), vec_p2(mr_rows, m))

    for pair in (("raw_cosine", "sattc_full"), ("raw_cosine", "sattc_nosaw"), ("sattc_full", "sattc_nosaw")):
        corr_out["phase2_calibration_check"][f"{pair[0]}_vs_{pair[1]}"] = compute_corr(
            vec_p2(fft_rows, pair[0]), vec_p2(fft_rows, pair[1])
        )

    if args.nb_results_dir is not None and args.nb_results_dir.is_dir():
        refs = load_neurobridge_refs(args.nb_results_dir)
        for m in EVAL_MODES:
            corr_out["phase2_vs_neurobridge"][m] = {}
            corr_out["phase1_vs_neurobridge"][m] = {}
            v_fft = vec_p2(fft_rows, m)
            v_mr = vec_p2(mr_rows, m)
            v_p1 = vec_p1(p1_rows, m, [SHORT_TW_NAMES[t] for t in TW_ORDER])
            v_u100 = vec_p1(u100_rows, m, u_names)
            v_sl = vec_p1(sl_rows, m, sl_names)
            for nb_key in ("nb_intra_sub08", "nb_inter_sub08", "nb_intra_grp", "nb_inter_grp"):
                corr_out["phase2_vs_neurobridge"][m][f"{nb_key}_fft35"] = compute_corr(v_fft, refs[f"{nb_key}_fft35"])
                corr_out["phase2_vs_neurobridge"][m][f"{nb_key}_mr35"] = compute_corr(v_mr, refs[f"{nb_key}_mr35"])
                corr_out["phase1_vs_neurobridge"][m][f"{nb_key}_p1"] = compute_corr(v_p1, refs[f"{nb_key}_p1"])
                corr_out["phase1_vs_neurobridge"][m][f"{nb_key}_u100"] = compute_corr(v_u100, refs[f"{nb_key}_u100"])
                corr_out["phase1_vs_neurobridge"][m][f"{nb_key}_sl52"] = compute_corr(v_sl, refs[f"{nb_key}_sl52"])
    else:
        print("  [Info] --nb-results-dir not provided; skipping external NeuroBridge cross-architecture correlations.")

    for m in EVAL_MODES:
        sub_rows = [r for r in fft_rows if r["eval_mode"] == m]
        by_tw = {tw: round(float(np.mean([r["top1_drop_pct"] for r in sub_rows if r["time_window"] == tw])), 3) for tw in TW_ORDER}
        by_fb = {fb: round(float(np.mean([r["top1_drop_pct"] for r in sub_rows if r["freq_band"] == fb])), 3) for fb in BAND_ORDER}
        corr_out["phase2_marginal_summary"][m] = {"by_time_window": by_tw, "by_freq_band": by_fb}

    (results_dir / "phase2_cross_arch_corr.json").write_text(json.dumps(corr_out, indent=2), encoding="utf-8")

    # Phase 3
    print("\n=== Phase 3: ROI Dose-Response Perturbations ===")
    atms_top2 = [r["condition"] for r in raw_fft_sorted[:2]]
    rois: list[str] = []
    for c in atms_top2 + ["T2_152-300ms__theta", "T2_152-300ms__beta", "T1_52-152ms__alpha"]:
        if c not in rois:
            rois.append(c)

    p3_rows: list[dict[str, Any]] = []
    contrast_store: dict[tuple[str, str, str], list[np.ndarray]] = {}
    contrast_rows: list[dict[str, Any]] = []

    for r_idx, roi in enumerate(rois):
        tw_key, fb_name = roi.split("__", 1)
        tw = TIME_WINDOWS[tw_key]
        cache = band_caches[fb_name]

        for a_idx, a in enumerate(ALPHA_LEVELS):
            rng = np.random.default_rng(RNG_BASE_SEED + 5000 + r_idx * 100 + a_idx)
            pert = apply_fullepoch_perturbation(eeg, tw, fb_name, "scaling", float(a), rng, cache)
            res = evaluate_eeg_all_heads(
                pert, model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
            )
            for m in EVAL_MODES:
                d1 = base[m]["top1"] - res[m]["top1"]
                d5 = base[m]["top5"] - res[m]["top5"]
                mc1 = mcnemar_exact(base[m]["ok1"], res[m]["ok1"])
                if abs(a - 0.0) < 1e-9:
                    contrast_store[(roi, m, "scaling_0")] = [res[m]["ok1"]]
                p3_rows.append(
                    {
                        "eval_mode": m,
                        "roi": roi,
                        "time_window": tw_key,
                        "freq_band": fb_name,
                        "perturbation": "scaling",
                        "param_name": "alpha",
                        "param_value": float(a),
                        "n_mc": 1,
                        "baseline_top1": round(base[m]["top1"], 6),
                        "baseline_top5": round(base[m]["top5"], 6),
                        "mean_top1": round(res[m]["top1"], 6),
                        "sd_top1_mc": 0.0,
                        "mean_top5": round(res[m]["top5"], 6),
                        "sd_top5_mc": 0.0,
                        "mean_top1_drop_pct": round(d1 * 100.0, 4),
                        "sd_top1_drop_mc_pct": 0.0,
                        "mean_top5_drop_pct": round(d5 * 100.0, 4),
                        "sd_top5_drop_mc_pct": 0.0,
                        "rel_top1_drop_pct": round((d1 / base[m]["top1"] * 100.0) if base[m]["top1"] > 0 else 0.0, 4),
                        "mcnemar_p_top1_rep0": mc1["mcnemar_p"],
                    }
                )

        for p_idx, pr in enumerate(PHASE_RAND_LEVELS):
            n_mc = 1 if pr <= 0.0 else MC_REPEATS
            acc_t1: dict[str, list[float]] = {m: [] for m in EVAL_MODES}
            acc_t5: dict[str, list[float]] = {m: [] for m in EVAL_MODES}
            acc_d1: dict[str, list[float]] = {m: [] for m in EVAL_MODES}
            acc_d5: dict[str, list[float]] = {m: [] for m in EVAL_MODES}
            rep0_p: dict[str, float] = {}
            for mc in range(n_mc):
                rng = np.random.default_rng(RNG_BASE_SEED + 6000 + r_idx * 1000 + p_idx * 50 + mc)
                pert = apply_fullepoch_perturbation(eeg, tw, fb_name, "phase_rand", float(pr), rng, cache)
                res = evaluate_eeg_all_heads(
                    pert, model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
                )
                for m in EVAL_MODES:
                    acc_t1[m].append(res[m]["top1"])
                    acc_t5[m].append(res[m]["top5"])
                    acc_d1[m].append((base[m]["top1"] - res[m]["top1"]) * 100.0)
                    acc_d5[m].append((base[m]["top5"] - res[m]["top5"]) * 100.0)
                    if mc == 0:
                        rep0_p[m] = mcnemar_exact(base[m]["ok1"], res[m]["ok1"])["mcnemar_p"]
                    if abs(pr - 1.0) < 1e-9:
                        contrast_store.setdefault((roi, m, "phase_1"), []).append(res[m]["ok1"])
            for m in EVAL_MODES:
                md1 = float(np.mean(acc_d1[m]))
                p3_rows.append(
                    {
                        "eval_mode": m,
                        "roi": roi,
                        "time_window": tw_key,
                        "freq_band": fb_name,
                        "perturbation": "phase_rand",
                        "param_name": "rand_ratio",
                        "param_value": float(pr),
                        "n_mc": n_mc,
                        "baseline_top1": round(base[m]["top1"], 6),
                        "baseline_top5": round(base[m]["top5"], 6),
                        "mean_top1": round(float(np.mean(acc_t1[m])), 6),
                        "sd_top1_mc": round(float(np.std(acc_t1[m], ddof=1)) if n_mc > 1 else 0.0, 6),
                        "mean_top5": round(float(np.mean(acc_t5[m])), 6),
                        "sd_top5_mc": round(float(np.std(acc_t5[m], ddof=1)) if n_mc > 1 else 0.0, 6),
                        "mean_top1_drop_pct": round(md1, 4),
                        "sd_top1_drop_mc_pct": round(float(np.std(acc_d1[m], ddof=1)) if n_mc > 1 else 0.0, 4),
                        "mean_top5_drop_pct": round(float(np.mean(acc_d5[m])), 4),
                        "sd_top5_drop_mc_pct": round(float(np.std(acc_d5[m], ddof=1)) if n_mc > 1 else 0.0, 4),
                        "rel_top1_drop_pct": round((md1 / (base[m]["top1"] * 100.0) * 100.0) if base[m]["top1"] > 0 else 0.0, 4),
                        "mcnemar_p_top1_rep0": rep0_p[m],
                    }
                )

        for s_idx, snr in enumerate(SNR_LEVELS_DB):
            acc_t1 = {m: [] for m in EVAL_MODES}
            acc_t5 = {m: [] for m in EVAL_MODES}
            acc_d1 = {m: [] for m in EVAL_MODES}
            acc_d5 = {m: [] for m in EVAL_MODES}
            rep0_p = {}
            for mc in range(MC_REPEATS):
                rng = np.random.default_rng(RNG_BASE_SEED + 8000 + r_idx * 1000 + s_idx * 50 + mc)
                pert = apply_fullepoch_perturbation(eeg, tw, fb_name, "gaussian_noise", float(snr), rng, cache)
                res = evaluate_eeg_all_heads(
                    pert, model, sids, img_feats, img_norm, img_whitened, model_meta["logit_scale_exp"], device
                )
                for m in EVAL_MODES:
                    acc_t1[m].append(res[m]["top1"])
                    acc_t5[m].append(res[m]["top5"])
                    acc_d1[m].append((base[m]["top1"] - res[m]["top1"]) * 100.0)
                    acc_d5[m].append((base[m]["top5"] - res[m]["top5"]) * 100.0)
                    if mc == 0:
                        rep0_p[m] = mcnemar_exact(base[m]["ok1"], res[m]["ok1"])["mcnemar_p"]
            for m in EVAL_MODES:
                md1 = float(np.mean(acc_d1[m]))
                p3_rows.append(
                    {
                        "eval_mode": m,
                        "roi": roi,
                        "time_window": tw_key,
                        "freq_band": fb_name,
                        "perturbation": "gaussian_noise",
                        "param_name": "snr_db",
                        "param_value": float(snr),
                        "n_mc": MC_REPEATS,
                        "baseline_top1": round(base[m]["top1"], 6),
                        "baseline_top5": round(base[m]["top5"], 6),
                        "mean_top1": round(float(np.mean(acc_t1[m])), 6),
                        "sd_top1_mc": round(float(np.std(acc_t1[m], ddof=1)), 6),
                        "mean_top5": round(float(np.mean(acc_t5[m])), 6),
                        "sd_top5_mc": round(float(np.std(acc_t5[m], ddof=1)), 6),
                        "mean_top1_drop_pct": round(md1, 4),
                        "sd_top1_drop_mc_pct": round(float(np.std(acc_d1[m], ddof=1)), 4),
                        "mean_top5_drop_pct": round(float(np.mean(acc_d5[m])), 4),
                        "sd_top5_drop_mc_pct": round(float(np.std(acc_d5[m], ddof=1)), 4),
                        "rel_top1_drop_pct": round((md1 / (base[m]["top1"] * 100.0) * 100.0) if base[m]["top1"] > 0 else 0.0, 4),
                        "mcnemar_p_top1_rep0": rep0_p[m],
                    }
                )

        for m in EVAL_MODES:
            sc_ok = contrast_store[(roi, m, "scaling_0")][0]
            ph_oks = contrast_store[(roi, m, "phase_1")]
            sc_drop = float((base[m]["ok1"].mean() - sc_ok.mean()) * 100.0)
            ph_drops = [float((base[m]["ok1"].mean() - ok.mean()) * 100.0) for ok in ph_oks]
            ph_mean = float(np.mean(ph_drops))
            ph_sd = float(np.std(ph_drops, ddof=1))
            ph_prob_correct = np.mean(np.stack(ph_oks, axis=0), axis=0)
            lo_c, hi_c = paired_bootstrap_ci(
                sc_ok.astype(np.float64), ph_prob_correct, seed=RNG_BASE_SEED + 9900 + r_idx * 10 + EVAL_MODES.index(m)
            )
            mc_rep0 = mcnemar_exact(sc_ok, ph_oks[0])
            ratio = (ph_mean / sc_drop) if abs(sc_drop) > 1e-6 else float("nan")
            contrast_rows.append(
                {
                    "eval_mode": m,
                    "roi": roi,
                    "scaling_0_drop_pct": round(sc_drop, 4),
                    "phase_1_mean_drop_pct": round(ph_mean, 4),
                    "phase_1_sd_mc_pct": round(ph_sd, 4),
                    "diff_phase_minus_scale_pct": round(ph_mean - sc_drop, 4),
                    "diff_ci95_lo_pct": round(lo_c * 100.0, 4),
                    "diff_ci95_hi_pct": round(hi_c * 100.0, 4),
                    "ratio_phase_over_scale": round(ratio, 3) if np.isfinite(ratio) else "",
                    "mcnemar_p_rep0": mc_rep0["mcnemar_p"],
                }
            )

    write_csv(results_dir / "phase3_dose_response.csv", p3_rows)
    write_csv(results_dir / "phase3_paired_contrast.csv", contrast_rows)

    elapsed = time.time() - t0
    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(elapsed, 2),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "dataset": "THINGS-EEG2 preprocessed_eeg/sub-08/test.npy",
        "eeg_shape_averaged": list(eeg.shape),
        "image_features": _display_path(args.img_feats),
        "image_features_sha256": sha256_file(args.img_feats),
        "checkpoint": _display_path(args.ckpt),
        "checkpoint_sha256": sha256_file(args.ckpt),
        "model_meta": model_meta,
        "subject_id_used": SUBJECT_ID,
        "baselines": {
            m: {
                "top1": round(base[m]["top1"], 6),
                "top1_pct": round(base[m]["top1"] * 100.0, 2),
                "top1_hits": int(base[m]["ok1"].sum()),
                "top5": round(base[m]["top5"], 6),
                "top5_pct": round(base[m]["top5"] * 100.0, 2),
                "top5_hits": int(base[m]["ok5"].sum()),
            }
            for m in EVAL_MODES
        },
        "sattc_config_defaults": {
            "saw_shrink": 0.6,
            "global_whiten_auto_shrink": 0.5,
            "csls_k": 12,
            "csls_kmin": 5,
            "csls_kmax": 20,
            "csls_alpha": 1.0,
            "csls_m": 10,
            "csls_k_side": 12,
            "csls_col_alpha": 1.2,
            "csls_col_m": 20,
            "csls_col_kmin": 8,
            "csls_col_kmax": 24,
            "pre_csls_row_safe_k": 35,
            "pre_csls_col_safe_k": 35,
            "poe_beta": 1.9,
        },
        "atms_phase2_top2_rois": atms_top2,
        "phase3_selected_rois": rois,
        "mc_repeats": MC_REPEATS,
        "rng_base_seed": RNG_BASE_SEED,
        "bootstrap_samples": 5000,
    }
    (results_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[Done] Completed in {elapsed:.1f}s. Metadata saved to {_display_path(results_dir / 'run_metadata.json')}")


if __name__ == "__main__":
    main()
