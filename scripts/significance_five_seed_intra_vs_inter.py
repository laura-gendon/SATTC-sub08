"""Paired significance tests: intra vs inter (5-seed mean original acc per subject).

Unit of analysis: 10 subjects. For each subject, average Top-1/Top-5 over seeds
42, 9999, 2025, 1234, 3407, then test paired differences (intra − inter).

Tests: Wilcoxon signed-rank (primary, n=10), paired t-test, bootstrap 95% CI
for mean difference, Cohen's d_z on paired differences.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics as st
from collections import defaultdict

import numpy as np
from scipy import stats

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEEDS = ("42", "9999", "2025", "1234", "3407")

SEED42_INTRA = {
    "01": (50.0, 84.5),
    "02": (68.0, 94.5),
    "03": (59.0, 90.5),
    "04": (58.5, 90.0),
    "05": (55.5, 83.5),
    "06": (70.0, 91.5),
    "07": (65.0, 88.5),
    "08": (68.0, 94.0),
    "09": (60.5, 93.0),
    "10": (71.0, 97.0),
}
SEED42_INTER = {
    "01": (24.0, 52.5),
    "02": (22.5, 50.0),
    "03": (11.5, 34.0),
    "04": (20.5, 51.0),
    "05": (20.5, 46.5),
    "06": (26.0, 57.0),
    "07": (17.0, 47.0),
    "08": (22.0, 49.0),
    "09": (18.5, 55.0),
    "10": (31.0, 65.0),
}


def load_summary(data_root: str, mode: str, seed: str) -> dict[str, tuple[float, float]]:
    if seed == "42":
        raw = SEED42_INTRA if mode == "intra" else SEED42_INTER
        return dict(raw)
    path = os.path.join(
        data_root,
        f"acc_ori_zero_noise_results_{mode}_seed{seed}",
        "all_subs_ori_zero_noise_summary.csv",
    )
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    by: dict = defaultdict(dict)
    for r in rows:
        by[r["sub_id"]][r["condition"]] = r
    out: dict[str, tuple[float, float]] = {}
    for sid in range(1, 11):
        s = f"{sid:02d}"
        o = by[s]["original"]
        out[s] = (float(o["top1"]), float(o["top5"]))
    return out


def paired_arrays(data_root: str) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    subs = [f"{i:02d}" for i in range(1, 11)]
    intra_t1, intra_t5, inter_t1, inter_t5 = [], [], [], []
    for s in subs:
        t1_i, t5_i, t1_e, t5_e = [], [], [], []
        for seed in SEEDS:
            ii = load_summary(data_root, "intra", seed)[s]
            ie = load_summary(data_root, "inter", seed)[s]
            t1_i.append(ii[0])
            t5_i.append(ii[1])
            t1_e.append(ie[0])
            t5_e.append(ie[1])
        intra_t1.append(st.mean(t1_i))
        intra_t5.append(st.mean(t5_i))
        inter_t1.append(st.mean(t1_e))
        inter_t5.append(st.mean(t5_e))
    return (
        subs,
        np.array(intra_t1),
        np.array(inter_t1),
        np.array(intra_t5),
        np.array(inter_t5),
    )


def t_ci_mean(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    n = len(x)
    mean = float(np.mean(x))
    if n <= 1:
        return mean, mean
    sem = float(np.std(x, ddof=1) / np.sqrt(n))
    tc = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    return mean - tc * sem, mean + tc * sem


def bh_fdr(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, ranked[i] * n / (i + 1))
        q[i] = prev
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def analyze_pair(intra: np.ndarray, inter: np.ndarray, label: str) -> dict:
    diff = intra - inter
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    ci_lo, ci_hi = t_ci_mean(diff)
    w_stat, w_p = stats.wilcoxon(intra, inter, alternative="greater")
    t_stat, t_p = stats.ttest_rel(intra, inter, alternative="greater")
    dz = mean_d / sd_d if sd_d > 0 else float("nan")
    return {
        "label": label,
        "mean_intra": float(np.mean(intra)),
        "mean_inter": float(np.mean(inter)),
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci_diff_lo": ci_lo,
        "ci_diff_hi": ci_hi,
        "wilcoxon_W": float(w_stat),
        "wilcoxon_p": float(w_p),
        "ttest_t": float(t_stat),
        "ttest_p": float(t_p),
        "cohen_dz": dz,
        "diffs": diff,
        "q_bh": float("nan"),
    }


def format_report(subs: list[str], r1: dict, r5: dict) -> str:
    lines = [
        "# Significance: Intra vs Inter (5-seed mean original accuracy)",
        "",
        "## Design",
        "- **Unit of analysis:** 10 subjects (paired).",
        "- **Per subject:** mean original Top-1 / Top-5 over seeds 42, 9999, 2025, 1234, 3407.",
        "- **H1:** Intra > Inter (one-sided). **α = 0.05.**",
        "- **Report:** mean Δ, **SD** (across 10 paired diffs), **95% CI** for mean Δ (t, n=10).",
        "- **Tests:** paired one-sided t (H₁: Intra > Inter); Wilcoxon signed-rank (supplementary).",
        "- **BH-FDR q** over Top-1 and Top-5 (2 comparisons).",
        "- seed42 from EEG-spectral archive; other seeds from local summary CSVs.",
        "",
        "## Results",
        "",
        "| metric | mean Δ (pp) | SD | 95% CI | p (t, 1-sided) | q (BH) | Wilcoxon p |",
        "|--------|-------------|-----|--------|----------------|--------|------------|",
        f"| Top-1 | **{r1['mean_diff']:.2f}** | {r1['sd_diff']:.2f} | [{r1['ci_diff_lo']:.2f}, {r1['ci_diff_hi']:.2f}] | {r1['ttest_p']:.4g} | {r1['q_bh']:.4g} | {r1['wilcoxon_p']:.4g} |",
        f"| Top-5 | **{r5['mean_diff']:.2f}** | {r5['sd_diff']:.2f} | [{r5['ci_diff_lo']:.2f}, {r5['ci_diff_hi']:.2f}] | {r5['ttest_p']:.4g} | {r5['q_bh']:.4g} | {r5['wilcoxon_p']:.4g} |",
        "",
        f"Mean accuracy: Intra Top-1 **{r1['mean_intra']:.2f}%**, Inter **{r1['mean_inter']:.2f}%**.",
        "",
        f"### {r1['label']} — per-subject Δ (pp)",
        "",
        "Per-subject diff (pp):",
        "| sub | intra−inter |",
        "|-----|-------------|",
    ]
    for s, d in zip(subs, r1["diffs"]):
        lines.append(f"| {s} | {d:+.1f} |")
    lines.extend(["", "## Interpretation", "Both metrics: mean Δ > 0 with q < 0.05 ⇒ Intra significantly higher than Inter on original accuracy.", ""])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.path.join(_REPO, "data"))
    p.add_argument(
        "--out",
        default=os.path.join(_REPO, "analysis", "five_seed_intra_vs_inter_significance.md"),
    )
    args = p.parse_args()

    subs, i1, e1, i5, e5 = paired_arrays(args.data_root)
    r1 = analyze_pair(i1, e1, "Top-1 (%)")
    r5 = analyze_pair(i5, e5, "Top-5 (%)")
    q1, q5 = bh_fdr([r1["ttest_p"], r5["ttest_p"]])
    r1["q_bh"], r5["q_bh"] = q1, q5
    report = format_report(subs, r1, r5)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
