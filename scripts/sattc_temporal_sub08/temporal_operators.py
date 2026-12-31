#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exact temporal/spectral ablation operators & statistical helpers.

Bit-for-bit aligned with the repository temporal ablation suite
(unified channel-wise dc_mean Phase 1, reflect-padded full-epoch rFFT +
Tukey(alpha=0.25) and adaptive multi-resolution STFT Phase 2, and
scaling / phase-randomization / complex Gaussian noise Phase 3).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import istft, stft
from scipy.signal.windows import tukey
from scipy.stats import binomtest

FS = 250.0
PAD_LEN = 125  # 0.5 s reflect padding per side -> 500 samples (2.0 s, 0.5 Hz grid)
TUKEY_ALPHA = 0.25

# Authoritative half-open sample slices (4 ms / sample)
TIME_WINDOWS: dict[str, tuple[int, int]] = {
    "T0_0-52ms": (0, 13),
    "T1_52-152ms": (13, 38),
    "T2_152-300ms": (38, 75),
    "T3_300-500ms": (75, 125),
    "T4_500-800ms": (125, 200),
}
SHORT_TW_NAMES: dict[str, str] = {
    "T0_0-52ms": "T0",
    "T1_52-152ms": "T1",
    "T2_152-300ms": "T2",
    "T3_300-500ms": "T3",
    "T4_500-800ms": "T4",
}

FREQ_BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 45.0),
    "gamma": (45.0, 70.0),
    "high_gamma": (70.0, 100.0),
}
TW_ORDER = list(TIME_WINDOWS.keys())
BAND_ORDER = list(FREQ_BANDS.keys())

ALPHA_LEVELS: list[float] = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
PHASE_RAND_LEVELS: list[float] = [0.0, 0.25, 0.5, 0.75, 1.0]
SNR_LEVELS_DB: list[float] = [20.0, 10.0, 5.0, 0.0, -5.0, -10.0]


def build_uniform_100ms() -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    for idx in range(10):
        s = idx * 25
        e = s + 25
        s_ms, e_ms = int(round(s * 1000 / FS)), int(round(e * 1000 / FS))
        windows.append(
            {
                "name": f"U{idx}_{s_ms}-{e_ms}ms",
                "start": s,
                "end": e,
                "start_ms": s_ms,
                "end_ms": e_ms,
                "duration_ms": e_ms - s_ms,
            }
        )
    return windows


def build_t2_split() -> list[dict[str, Any]]:
    return [
        {"name": "T2a_152-200ms", "start": 38, "end": 50, "start_ms": 152, "end_ms": 200, "duration_ms": 48},
        {"name": "T2b_200-300ms", "start": 50, "end": 75, "start_ms": 200, "end_ms": 300, "duration_ms": 100},
        {"name": "T2_152-300ms_dc", "start": 38, "end": 75, "start_ms": 152, "end_ms": 300, "duration_ms": 148},
    ]


def build_sliding_52ms() -> list[dict[str, Any]]:
    win_len = 13  # 52 ms
    stride = 6    # 24 ms
    starts = list(range(0, 250 - win_len + 1, stride))
    if starts[-1] != 250 - win_len:
        starts.append(250 - win_len)
    windows: list[dict[str, Any]] = []
    for idx, s in enumerate(starts):
        e = s + win_len
        s_ms, e_ms = int(round(s * 1000 / FS)), int(round(e * 1000 / FS))
        windows.append(
            {
                "name": f"S{idx:02d}_{s_ms}-{e_ms}ms",
                "start": s,
                "end": e,
                "start_ms": s_ms,
                "end_ms": e_ms,
                "center_ms": 0.5 * (s_ms + e_ms),
                "duration_ms": e_ms - s_ms,
            }
        )
    return windows


UNIFORM_100MS_WINDOWS = build_uniform_100ms()
T2_SPLIT_WINDOWS = build_t2_split()
SLIDING_52MS_WINDOWS = build_sliding_52ms()


def op_dc_mean(eeg: np.ndarray, start: int, end: int) -> np.ndarray:
    """Replace eeg[..., start:end] with its channel-wise segment mean."""
    out = np.array(eeg, dtype=np.float32, copy=True)
    dc = out[..., start:end].mean(axis=-1, keepdims=True)
    out[..., start:end] = dc
    return out


def band_mask_half_open(freqs: np.ndarray, fb_name: str) -> np.ndarray:
    lo, hi = FREQ_BANDS[fb_name]
    if fb_name == "high_gamma":
        return (freqs >= lo) & (freqs <= hi)
    return (freqs >= lo) & (freqs < hi)


def extract_band_reflect_fft(
    eeg: np.ndarray, fb_name: str, pad: int = PAD_LEN
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract band component via reflect-padded full-epoch rFFT (0.5 Hz grid)."""
    x = np.asarray(eeg, dtype=np.float32)
    mean_dc = x.mean(axis=-1, keepdims=True)
    x_zm = (x - mean_dc).astype(np.float64)
    padded = np.pad(x_zm, [(0, 0)] * (x.ndim - 1) + [(pad, pad)], mode="reflect")
    n_pad = padded.shape[-1]
    X = np.fft.rfft(padded, axis=-1)
    freqs = np.fft.rfftfreq(n_pad, d=1.0 / FS)
    mask = band_mask_half_open(freqs, fb_name)
    X_band = np.zeros_like(X)
    X_band[..., mask] = X[..., mask]
    x_band_full = np.fft.irfft(X_band, n=n_pad, axis=-1)
    x_band = x_band_full[..., pad : pad + x.shape[-1]].astype(np.float32)
    return x_band, X_band, mask, mean_dc


def op_fullepoch_fft_tukey(
    eeg: np.ndarray,
    tw: tuple[int, int],
    fb_name: str,
    x_band: np.ndarray | None = None,
    alpha: float = TUKEY_ALPHA,
) -> np.ndarray:
    if x_band is None:
        x_band, _, _, _ = extract_band_reflect_fft(eeg, fb_name)
    s, e = tw
    w = tukey(e - s, alpha=alpha).astype(np.float32)
    out = np.array(eeg, dtype=np.float32, copy=True)
    out[..., s:e] -= x_band[..., s:e] * w
    return out


def multires_stft_params(fb_name: str) -> tuple[int, int, int]:
    """Adaptive (nperseg, noverlap, nfft), hop = 4 samples (16 ms)."""
    if fb_name in ("delta", "theta", "alpha"):
        return 128, 124, 256
    if fb_name == "beta":
        return 64, 60, 128
    return 32, 28, 64


def op_multires_stft(
    eeg: np.ndarray,
    tw: tuple[int, int],
    fb_name: str,
    pad: int = PAD_LEN,
) -> np.ndarray:
    x = np.asarray(eeg, dtype=np.float32)
    orig_shape = x.shape
    flat = x.reshape(-1, x.shape[-1])
    mean_dc = flat.mean(axis=-1, keepdims=True)
    x_zm = (flat - mean_dc).astype(np.float64)
    padded = np.pad(x_zm, ((0, 0), (pad, pad)), mode="reflect")
    nperseg, noverlap, nfft = multires_stft_params(fb_name)
    freqs, t_frames, Zxx = stft(
        padded,
        fs=FS,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        axis=-1,
    )
    fmask = band_mask_half_open(freqs, fb_name)
    t_start_sec = (pad + tw[0]) / FS
    t_end_sec = (pad + tw[1]) / FS
    tmask = (t_frames >= t_start_sec) & (t_frames <= t_end_sec)
    if not np.any(tmask):
        center = 0.5 * (t_start_sec + t_end_sec)
        tmask[int(np.argmin(np.abs(t_frames - center)))] = True
    Zxx_mod = Zxx.copy()
    Zxx_mod[:, np.ix_(fmask, tmask)[0], np.ix_(fmask, tmask)[1]] = 0.0
    _, rec = istft(
        Zxx_mod,
        fs=FS,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        time_axis=-1,
        freq_axis=-2,
    )
    rec = rec[:, pad : pad + orig_shape[-1]] + mean_dc
    return rec.astype(np.float32).reshape(orig_shape)


def apply_fullepoch_perturbation(
    eeg: np.ndarray,
    tw: tuple[int, int],
    fb_name: str,
    pert_type: str,
    param_val: float,
    rng: np.random.Generator,
    band_cache: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Apply scaling, phase_rand, or gaussian_noise strictly inside tw via Tukey taper."""
    x_band, X_band, mask = band_cache
    s, e = tw
    w = tukey(e - s, alpha=TUKEY_ALPHA).astype(np.float32)
    out = np.array(eeg, dtype=np.float32, copy=True)

    if pert_type == "scaling":
        out[..., s:e] += (param_val - 1.0) * x_band[..., s:e] * w
        return out

    n_pad = X_band.shape[-1] * 2 - 2  # 500
    target = X_band[..., mask]
    if pert_type == "phase_rand":
        if param_val <= 0.0:
            return out
        amp = np.abs(target)
        orig_ph = np.angle(target)
        if param_val >= 1.0:
            sel = np.ones(target.shape, dtype=bool)
        else:
            sel = rng.random(target.shape) < param_val
        rnd_ph = rng.uniform(0.0, 2.0 * np.pi, size=target.shape)
        new_ph = np.where(sel, rnd_ph, orig_ph)
        X_mod = np.zeros_like(X_band)
        X_mod[..., mask] = amp * np.exp(1j * new_ph)
        x_band_mod = np.fft.irfft(X_mod, n=n_pad, axis=-1)[
            ..., PAD_LEN : PAD_LEN + eeg.shape[-1]
        ].astype(np.float32)
        out[..., s:e] += w * (x_band_mod[..., s:e] - x_band[..., s:e])
        return out

    if pert_type == "gaussian_noise":
        sig_pow = float(np.mean(np.abs(target) ** 2))
        if sig_pow < 1e-12:
            return out
        snr_lin = 10.0 ** (param_val / 10.0)
        noise_std = np.sqrt((sig_pow / snr_lin) / 2.0)
        noise = rng.normal(0.0, noise_std, size=target.shape) + 1j * rng.normal(
            0.0, noise_std, size=target.shape
        )
        X_noise = np.zeros_like(X_band)
        X_noise[..., mask] = noise
        x_noise = np.fft.irfft(X_noise, n=n_pad, axis=-1)[
            ..., PAD_LEN : PAD_LEN + eeg.shape[-1]
        ].astype(np.float32)
        out[..., s:e] += w * x_noise[..., s:e]
        return out

    raise ValueError(f"Unknown perturbation type: {pert_type}")


# ===========================================================================
# Single-subject (N=200 trials) paired statistics
# ===========================================================================

def mcnemar_exact(base_ok: np.ndarray, abl_ok: np.ndarray) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary trial outcomes (200 trials).

    b = baseline correct & ablated wrong (harmed)
    c = baseline wrong & ablated correct (helped)
    """
    b_arr = np.asarray(base_ok, dtype=bool)
    a_arr = np.asarray(abl_ok, dtype=bool)
    b = int(np.sum(b_arr & ~a_arr))
    c = int(np.sum(~b_arr & a_arr))
    n_disc = b + c
    if n_disc == 0:
        p = 1.0
    else:
        p = float(binomtest(b, n_disc, 0.5, alternative="two-sided").pvalue)
    return {"mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": p}


def paired_bootstrap_ci(
    base_ok: np.ndarray,
    abl_ok: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 20261230,
) -> tuple[float, float]:
    """Paired trial-level bootstrap 95% CI for accuracy drop (base - abl, in [0,1])."""
    diffs = np.asarray(base_ok, dtype=np.float64) - np.asarray(abl_ok, dtype=np.float64)
    n = len(diffs)
    if np.all(diffs == 0.0):
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjustment; forbids NaNs."""
    vals = np.asarray(p_values, dtype=np.float64)
    if np.any(np.isnan(vals)):
        raise ValueError("NaN detected in p_values passed to BH-FDR!")
    order = np.argsort(vals)
    adj = np.empty_like(vals)
    running = 1.0
    n = len(vals)
    for rev in range(n - 1, -1, -1):
        rank = rev + 1
        idx = order[rev]
        running = min(running, vals[idx] * n / rank)
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def sig_stars(q: float) -> str:
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""
