"""Full, verified spectral perturbation table (all 56 conditions) as one figure.

Reads analysis/band_importance_five_seed_stats_recomputed.csv, which
scripts/verify_band_stats.py re-derives from the raw per-seed summary CSVs.
"""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(REPO, "analysis", "band_importance_five_seed_stats_recomputed.csv")
OUT = os.path.join(REPO, "analysis", "predicted_figures", "spectral_all_conditions_verified.png")

BANDS = ["delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma"]
METRICS = [("top1", "Top-1"), ("top5", "Top-5")]
PERTURBS = [("zero", "Zero"), ("noise", "Noise")]


def fmt_num(x, nd=2, signed=False):
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s


def fmt_p(x):
    if x >= 0.01:
        return f"{x:.3f}"
    mant, exp = f"{x:.1e}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def main():
    rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
    lut = {(r["mode"], r["perturb"], r["metric"], r["band"]): r for r in rows}
    assert len(lut) == 56, len(lut)

    fig, axes = plt.subplots(1, 2, figsize=(19, 16.5))

    for ax, mode, title in (
        (axes[0], "intra", "Intra (within-subject)"),
        (axes[1], "inter", "Inter (cross-subject)"),
    ):
        ax.axis("off")
        ax.set_title(title, fontsize=15, fontweight="bold", pad=16)

        body = [["Perturb", "Band", "Metric", "Mean Δ (pp)", "Cohen's dz", "SD", "p", "qBH"]]
        sig_rows = []
        for pert, pert_lbl in PERTURBS:
            for metric, met_lbl in METRICS:
                for band in BANDS:
                    r = lut[(mode, pert, metric, band)]
                    mean = float(r["mean_delta_pp"])
                    sd = float(r["SD"])
                    dz = float(r["cohen_dz"])
                    p = float(r["p_one_sided"])
                    q = float(r["q_BH_FDR"])
                    sig = q < 0.05 and mean < 0
                    body.append([
                        pert_lbl, band, met_lbl,
                        fmt_num(mean, 2, signed=True),
                        fmt_num(dz, 2, signed=True),
                        fmt_num(sd, 2),
                        fmt_p(p), fmt_p(q),
                    ])
                    sig_rows.append(sig)

        t = ax.table(cellText=body, loc="center",
                     colWidths=[0.10, 0.15, 0.09, 0.16, 0.15, 0.10, 0.15, 0.15])
        t.auto_set_font_size(False)
        t.set_fontsize(10.5)
        t.scale(1, 1.32)
        for (rr, cc), cell in t.get_celld().items():
            cell.set_edgecolor("#C0C0C0")
            if rr == 0:
                cell.set_facecolor("#1F1F1F")
                cell.set_text_props(color="white", weight="bold")
                continue
            sig = sig_rows[rr - 1]
            if cc in (6, 7):
                cell.set_facecolor("#FFE08A" if sig else "#F4F4F4")
                if sig:
                    cell.set_text_props(weight="bold")
            elif cc == 3 and sig:
                cell.set_text_props(weight="bold")
            if rr % 14 == 1:
                cell.set_linewidth(1.6)

    fig.suptitle(
        "Spectral ablation / perturbation — all 56 conditions\n"
        "N = 10 subjects, per-subject 5-seed mean (42/1234/2025/3407/9999); "
        "Δ = perturbed − original; one-sided one-sample t (H1: Δ<0); "
        "qBH = BH-FDR over 7 bands within each block",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.text(0.5, 0.012,
             "Baselines (5-seed, 10-subject mean): Intra Top-1 63.13% / Top-5 90.73%;  "
             "Inter Top-1 21.50% / Top-5 51.22%.   "
             "Highlighted + bold: qBH < .05.   All values re-derived from raw seed CSVs "
             "(0 discrepancies vs. band_importance_five_seed_stats.csv).",
             ha="center", fontsize=10)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
