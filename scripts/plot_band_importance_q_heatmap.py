"""Heatmap of BH-FDR q (band zero, Top-1 delta) for intra vs inter."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
BANDS = ["delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma"]


def load_q(csv_path: Path, perturb: str, metric: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {"intra": {}, "inter": {}}
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["perturb"] != perturb or r["metric"] != metric:
                continue
            out[r["mode"]][r["band"]] = float(r["q_BH_FDR"])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--csv",
        default=str(_REPO / "analysis" / "band_importance_five_seed_stats.csv"),
    )
    p.add_argument(
        "--out",
        default=str(_REPO / "analysis" / "band_importance_q_heatmap_top1_zero.png"),
    )
    args = p.parse_args()
    q = load_q(Path(args.csv), "zero", "top1")
    mat = np.array([[q["intra"].get(b, np.nan) for b in BANDS], [q["inter"].get(b, np.nan) for b in BANDS]])
    fig, ax = plt.subplots(figsize=(10, 2.8))
    im = ax.imshow(mat, aspect="auto", cmap="viridis_r", vmin=0, vmax=0.2)
    ax.set_yticks([0, 1], labels=["Intra", "Inter"])
    ax.set_xticks(range(len(BANDS)), labels=BANDS, rotation=30, ha="right")
    ax.set_title("Band zero — Top-1 Δ vs original: BH-FDR q (5-seed mean, n=10)")
    for i in range(2):
        for j in range(len(BANDS)):
            val = mat[i, j]
            ax.text(j, i, f"{val:.3g}", ha="center", va="center", color="white" if val < 0.1 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="q (BH-FDR)")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
