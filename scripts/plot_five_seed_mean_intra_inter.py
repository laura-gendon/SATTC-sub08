"""Per-subject mean original Top-1 / Top-5 over seeds 42, 9999, 2025, 1234, 3407."""
from __future__ import annotations

import argparse
import csv
import os
import statistics as st
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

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


def five_seed_means(data_root: str) -> tuple[list[str], dict[str, list[float]], dict[str, list[float]]]:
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
    return subs, {"intra_t1": intra_t1, "intra_t5": intra_t5, "inter_t1": inter_t1, "inter_t5": inter_t5}


def plot(out_path: str, data_root: str) -> None:
    subs, m = five_seed_means(data_root)
    x = np.arange(len(subs))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)
    fig.suptitle(
        "Mean original accuracy over 5 seeds (42, 9999, 2025, 1234, 3407)\n"
        "per subject — intra vs inter",
        fontsize=13,
        y=1.02,
    )

    for ax, key_i, key_e, ylabel, title in (
        (axes[0], "intra_t1", "inter_t1", "Top-1 (%)", "Top-1"),
        (axes[1], "intra_t5", "inter_t5", "Top-5 (%)", "Top-5"),
    ):
        b1 = ax.bar(x - width / 2, m[key_i], width, label="Intra", color="#2E86AB", edgecolor="white")
        b2 = ax.bar(x + width / 2, m[key_e], width, label="Inter", color="#E94F37", edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels([f"sub-{s}" for s in subs], rotation=45, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, 105 if "t5" in key_i else 80)
        ax.axhline(st.mean(m[key_i]), color="#2E86AB", ls="--", lw=1, alpha=0.7)
        ax.axhline(st.mean(m[key_e]), color="#E94F37", ls="--", lw=1, alpha=0.7)
        ax.grid(axis="y", alpha=0.25)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=0,
                )

    axes[0].legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data_root",
        default=os.path.join(_REPO, "data"),
        help="NeuroBridge data/ folder with acc_ori_zero_noise_results_*",
    )
    p.add_argument(
        "--out",
        default=os.path.join(_REPO, "analysis", "five_seed_mean_intra_inter_acc.png"),
    )
    args = p.parse_args()
    plot(args.out, args.data_root)


if __name__ == "__main__":
    main()
