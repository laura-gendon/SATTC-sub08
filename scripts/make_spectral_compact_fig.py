import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (band, top1_d, top1_q, top1_s, top5_d, top5_q, top5_s)
ZERO_INTRA = [
 ("delta","-22.77",".000","Y","-16.41",".000","Y"),
 ("theta","-32.09",".000","Y","-28.14",".000","Y"),
 ("alpha","-20.87",".000","Y","-15.42",".000","Y"),
 ("beta","-24.68",".000","Y","-18.67",".000","Y"),
 ("low_gamma","-1.97",".000","Y","-0.84",".008","Y"),
 ("gamma","-0.02",".542","N","+0.08",".796","N"),
 ("high_gamma","+0.21",".907","N","+0.27",".972","N"),
]
ZERO_INTER = [
 ("delta","-14.11",".000","Y","-28.14",".000","Y"),
 ("theta","-5.95",".000","Y","-10.87",".000","Y"),
 ("alpha","-5.14",".000","Y","-8.35",".000","Y"),
 ("beta","-5.12",".000","Y","-8.64",".000","Y"),
 ("low_gamma","-0.02",".561","N","+0.03",".757","N"),
 ("gamma","+0.04",".809","N","+0.11",".830","N"),
 ("high_gamma","+0.05",".931","N","-0.03",".470","N"),
]
NOISE_INTRA = [
 ("delta","-19.97",".000","Y","-14.63",".000","Y"),
 ("theta","-33.98",".000","Y","-30.38",".000","Y"),
 ("alpha","-18.41",".000","Y","-13.88",".000","Y"),
 ("beta","-26.08",".000","Y","-20.25",".000","Y"),
 ("low_gamma","-2.36",".000","Y","-1.37",".000","Y"),
 ("gamma","-0.89",".003","Y","-0.41",".013","Y"),
 ("high_gamma","-0.03",".414","N","+0.02",".562","N"),
]
NOISE_INTER = [
 ("delta","-12.71",".000","Y","-25.38",".000","Y"),
 ("theta","-7.59",".000","Y","-13.92",".000","Y"),
 ("alpha","-5.49",".000","Y","-9.00",".000","Y"),
 ("beta","-5.20",".000","Y","-9.45",".000","Y"),
 ("low_gamma","-0.10",".236","N","+0.01",".730","N"),
 ("gamma","-0.08",".236","N","+0.14",".836","N"),
 ("high_gamma","+0.11",".967","N","+0.04",".730","N"),
]

def panel(ax, title, rows):
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    header = ["Band", "Top-1\nmean D", "Top-1\nqBH", "Top-5\nmean D", "Top-5\nqBH"]
    data = [header] + [[b, a, c, d, e] for b, a, c, s1, d, e, s2 in rows]
    sig = [[False]*5] + [[[False, False, s1=="Y", False, s2=="Y"][cc] for cc in range(5)] for b,a,c,s1,d,e,s2 in rows]
    t = ax.table(cellText=data, loc="center", colWidths=[0.24, 0.19, 0.19, 0.19, 0.19])
    t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 1.5)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("black")
        if r == 0:
            cell.set_facecolor("#E8E8E8")
            cell.set_text_props(weight="bold")
        elif sig[r][c]:
            cell.set_text_props(weight="bold")

fig, axes = plt.subplots(2, 2, figsize=(15, 8))
fig.suptitle("Spectral perturbation, group-level (N=10, 5-seed mean per subject)", fontsize=14, fontweight="bold")
for ax, title, rows in zip(axes.flat,
    ["Zero | Intra", "Zero | Inter", "Noise | Intra", "Noise | Inter"],
    [ZERO_INTRA, ZERO_INTER, NOISE_INTRA, NOISE_INTER]):
    panel(ax, title, rows)
fig.text(0.5, 0.02, "aTwo-sided one-sample t tests on perturbation-minus-original were performed across subjects.\nbBold values indicate qBH < .05 (BH-FDR over 7 bands per block).", ha="center", fontsize=9)
fig.tight_layout(rect=[0, 0.05, 1, 0.94])
out = "analysis/predicted_figures/spectral_compact_Qtable.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
