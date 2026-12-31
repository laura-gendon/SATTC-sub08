"""Generate compact 4-way predicted accuracy figures: Ori / Zero / Gauss / Perturb."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join("analysis", "predicted_figures")
BANDS = ["delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma"]
CONDS = ["Original", "Band Zero", "Gaussian\nreplace", "N(μ,σ)\nPerturb"]
COLORS = ["#4C72B0", "#C44E52", "#55A868", "#DD8452"]


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # Schematic predicted accuracies (placeholders)
    ori1 = np.full(7, 28.0)
    zero1 = np.array([24.5, 25.0, 27.2, 18.0, 22.0, 23.5, 26.0])
    gauss1 = np.array([26.0, 26.5, 27.3, 23.0, 24.5, 25.0, 26.5])
    pert1 = np.array([25.0, 25.5, 27.0, 20.5, 23.0, 24.0, 25.5])

    ori5 = np.full(7, 58.0)
    zero5 = np.array([53.0, 54.0, 56.8, 42.0, 48.0, 51.0, 55.0])
    gauss5 = np.array([55.0, 55.5, 57.0, 50.0, 52.0, 53.5, 56.0])
    pert5 = np.array([54.0, 54.5, 56.5, 46.0, 50.0, 52.0, 55.0])

    series1 = [ori1, zero1, gauss1, pert1]
    series5 = [ori5, zero5, gauss5, pert5]

    # ---- Fig 1: all bands × 4 conditions (Top-1 & Top-5) ----
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True)
    x = np.arange(len(BANDS))
    width = 0.2

    for ax, series, ylab, title in [
        (axes[0], series1, "Top-1 Acc (%)", "Four-way accuracy: Original / Zero / Gaussian / Perturb (PREDICTION)"),
        (axes[1], series5, "Top-5 Acc (%)", None),
    ]:
        for i, (s, lab, c) in enumerate(zip(series, CONDS, COLORS)):
            ax.bar(x + (i - 1.5) * width, s, width, label=lab.replace("\n", " "), color=c)
        ax.set_ylabel(ylab)
        if title:
            ax.set_title(title)
        ax.legend(ncol=4, fontsize=9, loc="upper right")
        ax.set_ylim(0, max(float(np.max(s)) for s in series) * 1.28)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(BANDS, rotation=15, ha="right")
    axes[1].set_xlabel("Frequency band under ablation / replacement")
    fig.text(
        0.5,
        -0.02,
        "PREDICTION only. Drop vs Original ⇒ band importance; "
        "Gaussian/Perturb vs Zero ⇒ whether preserving band stats recovers accuracy.",
        ha="center",
        fontsize=9,
    )
    path1 = os.path.join(OUT_DIR, "fourway_all_bands_ori_zero_gauss_perturb.png")
    fig.tight_layout()
    fig.savefig(path1, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved: {path1}")

    # ---- Fig 2: Top-1 delta heatmap vs Original ----
    delta = np.vstack([ori1 - ori1, zero1 - ori1, gauss1 - ori1, pert1 - ori1])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(delta, aspect="auto", cmap="RdBu", vmin=-12, vmax=12)
    ax.set_xticks(range(7))
    ax.set_xticklabels(BANDS, rotation=15, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(["Original", "Band Zero", "Gaussian replace", "N(μ,σ) Perturb"])
    ax.set_title("Top-1 Acc change vs Original (PREDICTION)")
    for i in range(4):
        for j in range(7):
            ax.text(
                j,
                i,
                f"{delta[i, j]:+.1f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(delta[i, j]) > 6 else "black",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Δ Top-1 (%)")
    path2 = os.path.join(OUT_DIR, "fourway_top1_delta_heatmap.png")
    fig.tight_layout()
    fig.savefig(path2, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved: {path2}")


if __name__ == "__main__":
    main()
