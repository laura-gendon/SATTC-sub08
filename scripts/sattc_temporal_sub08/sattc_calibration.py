#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Faithful test-time calibration module from QunjieHuang/SATTC-CVPR2026.

Implements the exact official CVPR 2026 SATTC pipeline with canonical defaults
from ``Retrieval/utils/cli_args.py`` and ``Retrieval/run_sattc_loso.py``:
- Subject-Adaptive Whitening (SAW, ``saw_shrink=0.6``) + Auto Image Whitening
  (``global_whiten_auto_shrink=0.5``)
- Global logit z-score centering & unit-variance scaling
- Pre-CSLS structural evidence (MNN-1 lock zone, Cases 2–6, hub popularity)
- Density-adaptive bidirectional CSLS (Ada-CSLS)
- Product-of-Experts fusion (``S_poe = S_geom + beta * S_struct``, ``beta=1.9``)

Provides three evaluation heads on the exact same frozen embeddings:
1. ``raw_cosine``: L2-normalized cosine similarity (NeuroBridge parity)
2. ``sattc_full``: Official default (SAW + ImgWhiten + Ada-CSLS + MNN-PoE)
3. ``sattc_nosaw``: Whitening disabled (``--no_saw --disable_global_auto_whiten``)
   with Ada-CSLS + MNN-PoE enabled
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

EVAL_MODES: tuple[str, ...] = ("raw_cosine", "sattc_full", "sattc_nosaw")


@dataclass(frozen=True)
class SATTCConfig:
    """Canonical defaults from QunjieHuang/SATTC-CVPR2026."""

    # SAW & global image whitening
    use_saw: bool = True
    saw_shrink: float = 0.6
    saw_diag: bool = False
    global_auto_whiten: bool = True
    global_whiten_auto_shrink: float = 0.5
    global_whiten_auto_diag: bool = False
    logits_auto_center: bool = True
    logits_auto_scale: bool = True

    # Ada-CSLS canonical defaults (cli_args.py _CANONICAL_DEFAULTS)
    use_csls: bool = True
    use_ada_csls: bool = True
    csls_k: int = 12
    csls_kmin: int = 5
    csls_kmax: int = 20
    csls_alpha: float = 1.0
    csls_m: int = 10
    csls_k_side: int = 12
    csls_col_alpha: float = 1.2
    csls_col_m: int = 20
    csls_col_kmin: int = 8
    csls_col_kmax: int = 24

    # Structural expert + PoE canonical defaults (cli_args.py _STRUCTURAL_DEFAULTS)
    pre_csls_row_safe_k: int = 35
    pre_csls_col_safe_k: int = 35
    pre_csls_row_topL: int = 5
    pre_csls_case2_tau_ratio: float = 0.5
    pre_csls_case2_col_penalty: float = 0.5
    pre_csls_case5_hub_high_quantile: float = 0.85
    pre_csls_case5_hub_mid_quantile: float = 0.70
    pre_csls_bg_penalty: float = 0.3
    pre_csls_case6_penalty_high: float = 0.5
    pre_csls_case6_penalty_mid: float = 0.25
    enable_poe: bool = True
    poe_beta: float = 1.9
    poe_lambda_pen: Optional[float] = None
    poe_lambda_bonus: Optional[float] = None


def _eigh_inv_sqrt(cov: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    except RuntimeError:
        cov64 = cov.to(dtype=torch.float64)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov64)
        eigenvalues = torch.clamp(eigenvalues, min=eps)
        out = eigenvectors @ torch.diag(eigenvalues.pow(-0.5)) @ eigenvectors.T
        return out.to(dtype=cov.dtype)
    eigenvalues = torch.clamp(eigenvalues, min=eps)
    return eigenvectors @ torch.diag(eigenvalues.pow(-0.5)) @ eigenvectors.T


def estimate_mu_cov(
    features: torch.Tensor, shrink: float = 0.2, diag: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    mu = features.mean(dim=0, keepdim=True)
    centered = features - mu
    denom = max(1, features.size(0) - 1)
    cov = (centered.T @ centered) / denom
    if diag:
        cov = torch.diag(torch.diag(cov))
    dim = cov.size(0)
    trace_mean = torch.trace(cov) / dim
    identity = torch.eye(dim, device=cov.device, dtype=cov.dtype)
    cov = (1.0 - shrink) * cov + shrink * trace_mean * identity
    return mu, cov


def subject_adaptive_whiten(
    features: torch.Tensor, shrink: float = 0.6, diag: bool = False
) -> torch.Tensor:
    if features.size(0) == 0:
        return features
    mu, cov = estimate_mu_cov(features, shrink=shrink, diag=diag)
    inv_sqrt = _eigh_inv_sqrt(cov)
    whitened = (features - mu) @ inv_sqrt.T
    return F.normalize(whitened, dim=1, eps=1e-12)


@torch.no_grad()
def csls_adaptive(
    similarities: torch.Tensor,
    k0: int = 12,
    kmin: int = 5,
    kmax: int = 20,
    alpha: float = 1.0,
    m: int = 10,
    k_side: Optional[int] = 12,
    col_alpha: Optional[float] = 1.2,
    col_m: Optional[int] = 20,
    col_kmin: Optional[int] = 8,
    col_kmax: Optional[int] = 24,
) -> torch.Tensor:
    n_q, n_c = similarities.shape
    device = similarities.device
    dtype = similarities.dtype
    if n_q == 0 or n_c == 0:
        return similarities

    kmin = max(1, min(int(kmin), n_c))
    kmax = max(kmin, min(int(kmax), n_c))
    k0 = max(kmin, min(int(k0), kmax))
    m_eff = max(1, min(int(m), n_c))

    rho_row = similarities.topk(m_eff, dim=1).values.mean(dim=1)
    med_row = rho_row.median()
    med_row_safe = med_row + similarities.new_tensor(1e-9)
    scale_row = (rho_row / med_row_safe).clamp_min(1e-6).pow(float(alpha))
    k_row = (k0 * scale_row).round().clamp(kmin, kmax).to(torch.int64)

    rT = torch.empty(n_q, dtype=dtype, device=device)
    for k_val in torch.unique(k_row, sorted=True).tolist():
        k_int = max(1, int(k_val))
        mask = k_row == k_int
        if mask.any():
            rT[mask] = similarities[mask].topk(k_int, dim=1).values.mean(dim=1)

    base_k_col = max(1, min(int(k_side if k_side is not None else k0), n_q))
    col_alpha_eff = float(col_alpha) if col_alpha is not None else float(alpha)
    col_m_eff = max(1, min(int(col_m if col_m is not None else m_eff), n_c))

    _, col_top_idx = similarities.topk(col_m_eff, dim=1, largest=True, sorted=False)
    hits = torch.zeros(n_c, dtype=dtype, device=device)
    hits.scatter_add_(0, col_top_idx.reshape(-1), torch.ones_like(col_top_idx, dtype=dtype).reshape(-1))
    rho_col = hits / max(1, n_q)

    med_col = torch.quantile(rho_col, 0.5) if rho_col.numel() > 0 else similarities.new_tensor(1.0)
    med_col_safe = med_col + similarities.new_tensor(1e-9)
    scale_col = (rho_col / med_col_safe).clamp_min(1e-6).pow(col_alpha_eff)

    col_kmin_eff = max(1, min(int(col_kmin), n_q)) if col_kmin is not None else max(1, min(base_k_col // 2, n_q))
    col_kmax_eff = max(col_kmin_eff, min(int(col_kmax), n_q)) if col_kmax is not None else max(col_kmin_eff, min(base_k_col * 2, n_q))

    k_col = (base_k_col * scale_col).round().to(torch.int64).clamp(col_kmin_eff, col_kmax_eff)
    ks_col_max = max(1, min(int(k_col.max().item()), n_q))
    topk_cols = similarities.topk(ks_col_max, dim=0).values
    cumsum_cols = topk_cols.cumsum(dim=0)
    gather_idx = (k_col - 1).clamp(0, ks_col_max - 1)
    gathered = cumsum_cols.gather(0, gather_idx.unsqueeze(0)).squeeze(0)
    rS = gathered / k_col.to(dtype).clamp(min=1)

    return 2.0 * similarities - rT.unsqueeze(1) - rS.unsqueeze(0).expand(n_q, -1)


@torch.no_grad()
def compute_pre_csls_evidence(base_logits: torch.Tensor, cfg: SATTCConfig) -> Dict[str, Any]:
    """Exact port of pre-CSLS structural evidence logic in run_sattc_loso.py L1440-L1715."""
    q_dim, c_dim = base_logits.shape
    device = base_logits.device
    lock_mask = torch.zeros((q_dim, c_dim), dtype=torch.bool, device=device)
    penalty_scale = torch.zeros((q_dim, c_dim), dtype=torch.float32, device=device)
    case_id = torch.zeros((q_dim, c_dim), dtype=torch.int8, device=device)

    row_rank = torch.argsort(base_logits, dim=1, descending=True).argsort(dim=1) + 1
    col_rank = torch.argsort(base_logits, dim=0, descending=True).argsort(dim=0) + 1

    K_row_safe = max(1, min(cfg.pre_csls_row_safe_k, c_dim))
    K_col_safe = max(1, min(cfg.pre_csls_col_safe_k, q_dim))
    row_top1 = row_rank == 1
    row_topk = row_rank <= K_row_safe
    col_top1 = col_rank == 1
    col_topk = col_rank <= K_col_safe
    row_top5 = row_rank <= max(1, min(5, c_dim))
    col_top5 = col_rank <= max(1, min(5, q_dim))
    mnn1_mask = row_top1 & col_top1

    top_vals_row, _ = torch.topk(base_logits, k=min(5, c_dim), dim=1)
    margin_row = top_vals_row[:, 0] - top_vals_row[:, 1]

    hub_high_q = max(0.0, min(1.0, cfg.pre_csls_case5_hub_high_quantile))
    hub_mid_q = max(0.0, min(hub_high_q, cfg.pre_csls_case5_hub_mid_quantile))
    L_pop = max(1, min(cfg.pre_csls_row_topL, c_dim))
    rho = (row_rank <= L_pop).sum(dim=0).to(dtype=torch.float32) / float(max(q_dim, 1))
    hub_level = torch.zeros((c_dim,), dtype=torch.int8, device=device)
    high_thr = torch.quantile(rho, hub_high_q).clamp(min=0.0)
    mid_thr = torch.quantile(rho, hub_mid_q).clamp(min=0.0) if hub_mid_q > 0.0 else rho.new_tensor(0.0)
    if hub_mid_q > 0.0:
        hub_level[rho >= mid_thr] = 1
    if hub_high_q > 0.0:
        hub_level[rho >= high_thr] = 2

    rows_all = torch.arange(q_dim, device=device)
    # Case 1: MNN-1 anchors
    for anchor in mnn1_mask.nonzero(as_tuple=False):
        q_star, c_star = int(anchor[0].item()), int(anchor[1].item())
        lock_mask[q_star, c_star] = True
        case_id[q_star, c_star] = 1
        other_rows = rows_all[rows_all != q_star]
        if other_rows.numel() > 0:
            penalty_scale[other_rows, c_star] = 1.0
            case_id[other_rows, c_star] = -1

    # Case 2: row top-1 & col top-k with sufficient margin
    tau_row = margin_row.median() * margin_row.new_tensor(cfg.pre_csls_case2_tau_ratio)
    margin_row_2d = margin_row.unsqueeze(1).expand(-1, c_dim)
    case1_mask = mnn1_mask
    case2_mask = (row_top1 & col_topk) & (margin_row_2d >= tau_row) & (~case1_mask)
    case3_mask = row_topk & col_top1 & (~case1_mask) & (~case2_mask)

    weak_alpha = penalty_scale.new_tensor(cfg.pre_csls_case2_col_penalty)
    for pair in case2_mask.nonzero(as_tuple=False):
        q_idx, c_idx = int(pair[0].item()), int(pair[1].item())
        if lock_mask[q_idx, c_idx]:
            continue
        lock_mask[q_idx, c_idx] = True
        case_id[q_idx, c_idx] = 2
        other_rows = rows_all[rows_all != q_idx]
        other_mask = ~lock_mask[other_rows, c_idx]
        if other_mask.any():
            pen_rows = other_rows[other_mask]
            penalty_scale[pen_rows, c_idx] = torch.maximum(penalty_scale[pen_rows, c_idx], weak_alpha)
            untouched = case_id[pen_rows, c_idx] == 0
            if untouched.any():
                case_id[pen_rows[untouched], c_idx] = -2

    if case3_mask.any():
        lock_mask[case3_mask] = True
        penalty_scale[case3_mask] = 0.0
        case_id[case3_mask] = 3

    case4_mask = row_top5 & col_top5 & (~case3_mask) & (~case2_mask) & (~case1_mask)
    if case4_mask.any():
        lock_mask[case4_mask] = True
        penalty_scale[case4_mask] = 0.0
        case_id[case4_mask] = 4

    case5_mask = row_top5 & (~col_topk) & (~case1_mask) & (~case2_mask) & (~case3_mask) & (~case4_mask)
    hub_2d = hub_level.view(1, -1).expand(q_dim, -1)
    if case5_mask.any():
        case_id[case5_mask & (case_id == 0)] = 5
        penalty_scale = penalty_scale.masked_fill(case5_mask & (hub_2d == 2), 1.0)
        penalty_scale = penalty_scale.masked_fill(case5_mask & (hub_2d == 1), 0.5)
        penalty_scale = penalty_scale.masked_fill(case5_mask & (hub_2d <= 0), 0.0)

    case6_mask = (~row_top5) & col_topk & (~case1_mask) & (~case2_mask) & (~case3_mask) & (~case4_mask)
    if case6_mask.any():
        case_id[case6_mask & (case_id == 0)] = 6
        case6_high = max(0.0, cfg.pre_csls_case6_penalty_high)
        case6_mid = max(0.0, cfg.pre_csls_case6_penalty_mid)
        mask_h = case6_mask & (hub_2d == 2)
        mask_m = case6_mask & (hub_2d == 1)
        if mask_h.any():
            penalty_scale = torch.maximum(penalty_scale, penalty_scale.new_tensor(case6_high) * mask_h.to(penalty_scale.dtype))
        if mask_m.any():
            penalty_scale = torch.maximum(penalty_scale, penalty_scale.new_tensor(case6_mid) * mask_m.to(penalty_scale.dtype))

    strong_protect = case1_mask | case2_mask | case3_mask | case4_mask
    lock_mask = lock_mask | strong_protect
    penalty_scale = penalty_scale.masked_fill(lock_mask, 0.0)

    bg_mask = (~row_top5) & (~col_topk) & (~strong_protect)
    if bg_mask.any():
        penalty_scale = torch.where(
            bg_mask, penalty_scale.new_tensor(max(0.0, cfg.pre_csls_bg_penalty)), penalty_scale
        )
    penalty_scale[lock_mask] = 0.0

    return {
        "penalty_scale": penalty_scale,
        "lock_mask": lock_mask,
        "case2_mask": case2_mask,
        "case3_mask": case3_mask,
        "case4_mask": case4_mask,
        "is_mnn1": case1_mask,
    }


@torch.no_grad()
def build_structural_expert(
    evidence: Dict[str, Any],
    S_geom: torch.Tensor,
    cfg: SATTCConfig,
) -> torch.Tensor:
    S_struct = torch.zeros_like(S_geom)
    penalty_scale = evidence["penalty_scale"].to(S_geom.device)
    lock_mask = evidence["lock_mask"].to(S_geom.device)
    geom_std = max(1e-6, float(S_geom.std().item())) if S_geom.numel() > 0 else 1.0
    lambda_pen = float(cfg.poe_lambda_pen) if cfg.poe_lambda_pen is not None else 0.5 * geom_std
    lambda_bonus = float(cfg.poe_lambda_bonus) if cfg.poe_lambda_bonus is not None else 0.25 * geom_std

    pen = penalty_scale.masked_fill(lock_mask, 0.0).clamp(0.0, 1.0)
    S_struct = S_struct - pen * lambda_pen

    bonus = (
        lock_mask.to(S_struct.dtype) * (0.5 * lambda_bonus)
        + evidence["case4_mask"].to(S_struct.dtype) * (0.05 * lambda_bonus)
        + evidence["case3_mask"].to(S_struct.dtype) * (0.15 * lambda_bonus)
        + evidence["case2_mask"].to(S_struct.dtype) * (0.20 * lambda_bonus)
        + evidence["is_mnn1"].to(S_struct.dtype) * (0.25 * lambda_bonus)
    )
    S_struct = S_struct + bonus
    return torch.where(lock_mask, torch.clamp(S_struct, min=0.0), S_struct)


def fuse_poe_scores(S_geom: torch.Tensor, S_struct: torch.Tensor, beta: float = 1.9) -> torch.Tensor:
    return S_geom + float(beta) * S_struct


@torch.no_grad()
def run_sattc_calibration(
    eeg_feats: torch.Tensor,
    img_feats: torch.Tensor,
    logit_scale_exp: float,
    cfg: SATTCConfig,
    *,
    img_feats_whitened: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if cfg.use_saw:
        e_proc = subject_adaptive_whiten(eeg_feats, shrink=cfg.saw_shrink, diag=cfg.saw_diag)
    else:
        e_proc = F.normalize(eeg_feats, dim=1, eps=1e-12)

    if cfg.global_auto_whiten:
        if img_feats_whitened is not None:
            i_proc = img_feats_whitened
        else:
            i_proc = subject_adaptive_whiten(
                img_feats, shrink=cfg.global_whiten_auto_shrink, diag=cfg.global_whiten_auto_diag
            )
    else:
        i_proc = F.normalize(img_feats, dim=1, eps=1e-12)

    logits = float(logit_scale_exp) * (e_proc @ i_proc.T)
    if cfg.logits_auto_center:
        logits = logits - logits.mean()
    if cfg.logits_auto_scale:
        std_val = float(logits.std(unbiased=False).item())
        logits = logits / max(std_val, 1e-6)

    base_logits = logits.detach().clone()
    evidence = compute_pre_csls_evidence(base_logits, cfg)

    if cfg.use_csls and cfg.use_ada_csls:
        S_geom = csls_adaptive(
            base_logits,
            k0=cfg.csls_k,
            kmin=cfg.csls_kmin,
            kmax=cfg.csls_kmax,
            alpha=cfg.csls_alpha,
            m=cfg.csls_m,
            k_side=cfg.csls_k_side,
            col_alpha=cfg.csls_col_alpha,
            col_m=cfg.csls_col_m,
            col_kmin=cfg.csls_col_kmin,
            col_kmax=cfg.csls_col_kmax,
        )
    else:
        S_geom = base_logits

    if cfg.enable_poe:
        S_struct = build_structural_expert(evidence, S_geom, cfg)
        return fuse_poe_scores(S_geom, S_struct, beta=cfg.poe_beta)
    return S_geom


@torch.no_grad()
def score_all_heads(
    eeg_feats: torch.Tensor,
    img_feats: torch.Tensor,
    img_feats_norm: torch.Tensor,
    img_feats_whitened: torch.Tensor,
    logit_scale_exp: float,
) -> dict[str, torch.Tensor]:
    """Compute similarity matrices for raw_cosine, sattc_full, and sattc_nosaw."""
    e_norm = F.normalize(eeg_feats, dim=1, eps=1e-12)
    sim_raw = e_norm @ img_feats_norm.T

    cfg_full = SATTCConfig(use_saw=True, global_auto_whiten=True)
    sim_full = run_sattc_calibration(
        eeg_feats, img_feats, logit_scale_exp, cfg_full, img_feats_whitened=img_feats_whitened
    )

    cfg_nosaw = SATTCConfig(use_saw=False, global_auto_whiten=False)
    sim_nosaw = run_sattc_calibration(
        eeg_feats, img_feats, logit_scale_exp, cfg_nosaw
    )
    return {
        "raw_cosine": sim_raw,
        "sattc_full": sim_full,
        "sattc_nosaw": sim_nosaw,
    }


@torch.no_grad()
def eval_similarity_matrix(S: torch.Tensor) -> dict[str, Any]:
    """Evaluate top-1 / top-5 and return boolean per-trial correctness vectors."""
    n = S.size(0)
    gt = torch.arange(n, device=S.device)
    ok1 = S.argmax(dim=1) == gt
    ok5 = (S.topk(5, dim=1).indices == gt.unsqueeze(1)).any(dim=1)
    return {
        "top1": float(ok1.float().mean().item()),
        "top5": float(ok5.float().mean().item()),
        "ok1": ok1.detach().cpu().numpy(),
        "ok5": ok5.detach().cpu().numpy(),
    }
