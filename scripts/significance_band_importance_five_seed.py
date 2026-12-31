"""Band importance: SD, 95% CI, p (one-sample vs 0), BH-FDR q on delta Top-1/Top-5.

Per subject: mean delta across seeds 42, 9999, 2025, 1234, 3407 for zero_{band}
(and optionally noise_{band}). Tests H1: delta < 0 (band perturbation hurts accuracy).

Outputs CSV + markdown under analysis/.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics as st
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

_REPO = Path(__file__).resolve().parents[1]
SEEDS = ("42", "9999", "2025", "1234", "3407")
BANDS = ("delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma")

SEED42_FALLBACK = {
    "intra": _REPO.parent / "EEG-spectral-upload" / "band_ablation_ori_zero_noise" / "acc_results" / "all_subs_ori_zero_noise_summary.csv",
    "inter": _REPO.parent / "EEG-spectral-upload" / "band_ablation_inter_ori_zero_noise" / "acc_results" / "all_subs_ori_zero_noise_summary.csv",
}
SEED42_URL = {
    "intra": "https://raw.githubusercontent.com/laura-gendon/EEG-spectral/main/band_ablation_ori_zero_noise/acc_results/all_subs_ori_zero_noise_summary.csv",
    "inter": "https://raw.githubusercontent.com/laura-gendon/EEG-spectral/main/band_ablation_inter_ori_zero_noise/acc_results/all_subs_ori_zero_noise_summary.csv",
}


@dataclass
class Row:
    mode: str
    perturb: str
    metric: str
    band: str
    mean: float
    sd: float
    sem: float
    ci95_lo: float
    ci95_hi: float
    n: int
    t_stat: float
    p_one_sided: float
    q_bh: float


def bh_fdr(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        q[i] = prev
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def load_summary_csv(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """sub_id -> condition -> {delta_top1, delta_top5}."""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    by: dict = defaultdict(dict)
    for r in rows:
        by[r["sub_id"]][r["condition"]] = {
            "delta_top1": float(r["delta_top1"]),
            "delta_top5": float(r["delta_top5"]),
        }
    return by


def seed42_path(data_root: Path, mode: str) -> Path:
    return data_root / f"acc_ori_zero_noise_results_{mode}_seed42" / "all_subs_ori_zero_noise_summary.csv"


def ensure_seed42(data_root: Path, mode: str) -> Path:
    p = seed42_path(data_root, mode)
    if p.is_file() and p.stat().st_size > 1000:
        return p
    fb = SEED42_FALLBACK[mode]
    if fb.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(fb.read_bytes())
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    url = SEED42_URL[mode]
    print(f"Downloading seed42 {mode} summary -> {p}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "NeuroBridge"})
    with urllib.request.urlopen(req, timeout=120) as r:
        p.write_bytes(r.read())
    return p


def summary_path(data_root: Path, mode: str, seed: str) -> Path:
    if seed == "42":
        return ensure_seed42(data_root, mode)
    return data_root / f"acc_ori_zero_noise_results_{mode}_seed{seed}" / "all_subs_ori_zero_noise_summary.csv"


def collect_deltas(
    data_root: Path, mode: str, perturb: str, band: str, metric: str
) -> np.ndarray:
    """10 subjects: mean delta over seeds."""
    key = f"delta_{metric}"
    cond = f"{perturb}_{band}"
    vals = []
    for sid in range(1, 11):
        s = f"{sid:02d}"
        per_seed = []
        for seed in SEEDS:
            by = load_summary_csv(summary_path(data_root, mode, seed))
            per_seed.append(by[s][cond][key])
        vals.append(float(np.mean(per_seed)))
    return np.array(vals)


def analyze_group(
    data_root: Path, mode: str, perturb: str, metric: str
) -> list[Row]:
    rows: list[Row] = []
    p_list: list[float] = []
    for band in BANDS:
        x = collect_deltas(data_root, mode, perturb, band, metric)
        n = len(x)
        mean = float(np.mean(x))
        sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
        sem = sd / np.sqrt(n) if n else float("nan")
        if n > 1:
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            ci_lo = mean - t_crit * sem
            ci_hi = mean + t_crit * sem
        else:
            ci_lo = ci_hi = mean
        t_stat, p_one = stats.ttest_1samp(x, popmean=0.0, alternative="less")
        p_one = float(p_one)
        rows.append(
            Row(
                mode=mode,
                perturb=perturb,
                metric=metric,
                band=band,
                mean=mean,
                sd=sd,
                sem=float(sem),
                ci95_lo=ci_lo,
                ci95_hi=ci_hi,
                n=n,
                t_stat=float(t_stat),
                p_one_sided=p_one,
                q_bh=float("nan"),
            )
        )
        p_list.append(p_one)
    q_vals = bh_fdr(p_list)
    for r, q in zip(rows, q_vals):
        r.q_bh = q
    return rows


def write_csv(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "mode",
        "perturb",
        "metric",
        "band",
        "mean_delta_pp",
        "SD",
        "SEM",
        "CI95_lo",
        "CI95_hi",
        "n_subjects",
        "t_stat",
        "p_one_sided",
        "q_BH_FDR",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "mode": r.mode,
                    "perturb": r.perturb,
                    "metric": r.metric,
                    "band": r.band,
                    "mean_delta_pp": f"{r.mean:.4f}",
                    "SD": f"{r.sd:.4f}",
                    "SEM": f"{r.sem:.4f}",
                    "CI95_lo": f"{r.ci95_lo:.4f}",
                    "CI95_hi": f"{r.ci95_hi:.4f}",
                    "n_subjects": r.n,
                    "t_stat": f"{r.t_stat:.4f}",
                    "p_one_sided": f"{r.p_one_sided:.6g}",
                    "q_BH_FDR": f"{r.q_bh:.6g}",
                }
            )


def md_table(rows: list[Row], title: str) -> list[str]:
    lines = [f"### {title}", "", "| band | mean Δ (pp) | SD | 95% CI | p (1-sided) | q (BH) |", "|------|-------------|-----|--------|-------------|--------|"]
    for r in rows:
        sig = "**" if r.q_bh < 0.05 and r.mean < 0 else ""
        lines.append(
            f"| {r.band} | {sig}{r.mean:.2f}{sig} | {r.sd:.2f} | [{r.ci95_lo:.2f}, {r.ci95_hi:.2f}] | {r.p_one_sided:.4g} | {r.q_bh:.4g} |"
        )
    lines.append("")
    return lines


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=str(_REPO / "data"))
    p.add_argument("--perturb", default="zero", choices=("zero", "noise", "both"))
    p.add_argument(
        "--out_csv",
        default=str(_REPO / "analysis" / "band_importance_five_seed_stats.csv"),
    )
    p.add_argument(
        "--out_md",
        default=str(_REPO / "analysis" / "band_importance_five_seed_significance.md"),
    )
    args = p.parse_args()
    data_root = Path(args.data_root)
    perturbs = ("zero", "noise") if args.perturb == "both" else (args.perturb,)

    all_rows: list[Row] = []
    md: list[str] = [
        "# Band importance (5-seed mean Δ accuracy vs original)",
        "",
        "## Methods",
        "- **Unit:** 10 subjects; per subject, Δ = acc(perturbed) − acc(original) in pp, averaged over seeds 42, 9999, 2025, 1234, 3407.",
        "- **Report:** mean, **SD** (across subjects), **95% CI** for the mean (t distribution, n=10).",
        "- **Test:** one-sample t-test, one-sided H₁: mean Δ **< 0** (perturbation reduces accuracy).",
        "- **Multiple comparisons:** Benjamini–Hochberg FDR (**q**) applied **within each block** (mode × perturb × metric; 7 bands).",
        "",
        "## Results",
        "",
    ]

    for perturb in perturbs:
        md.append(f"## Perturbation: `{perturb}`")
        md.append("")
        for mode in ("intra", "inter"):
            for metric in ("top1", "top5"):
                block = analyze_group(data_root, mode, perturb, metric)
                all_rows.extend(block)
                md.extend(
                    md_table(
                        block,
                        f"{mode.upper()} — {metric.upper()} (BH-FDR over 7 bands)",
                    )
                )

    write_csv(Path(args.out_csv), all_rows)
    Path(args.out_md).write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {args.out_csv}")
    print(f"Wrote {args.out_md}")


if __name__ == "__main__":
    main()
