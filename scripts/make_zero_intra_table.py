import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("analysis/band_importance_five_seed_stats.csv", encoding="utf-8")))
bands = ["delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma"]
sel = [r for r in rows if r["mode"] == "intra" and r["perturb"] == "zero"]

def sci(x: float) -> str:
    if x >= 0.01:
        return f"{x:.3f}"
    if x < 1e-99:
        return "$<10^{-99}$"
    mant, exp = f"{x:.1e}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"

lut = {(r["metric"], r["band"]): r for r in sel}
rows_out = []
for metric, label in (("top1", "Top-1"), ("top5", "Top-5")):
    for b in bands:
        r = lut[(metric, b)]
        mean = float(r["mean_delta_pp"]); sd = float(r["SD"])
        dz = mean / sd if sd else 0.0
        sig = float(r["q_BH_FDR"]) < 0.05 and mean < 0
        rows_out.append([
            b, label, f"{mean:+.2f}", f"{dz:+.2f}", f"{sd:.2f}",
            sci(float(r["p_one_sided"])), sci(float(r["q_BH_FDR"])), "Yes" if sig else "No",
        ])

fig, ax = plt.subplots(figsize=(11, 7.5))
ax.axis("off")
ax.set_title("Zero perturbation | Intra (N=10 subjects, 5-seed mean; qBH within each Top-k block)",
             fontsize=12, fontweight="bold", pad=14)
body = [["Band", "Metric", "Mean Δ (pp)", "Cohen's dz", "SD", "p (1-sided)", "qBH", "Sig."]] + rows_out
t = ax.table(cellText=body, loc="center", colWidths=[0.15, 0.09, 0.13, 0.12, 0.08, 0.16, 0.16, 0.07])
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.55)
for (rr, cc), cell in t.get_celld().items():
    cell.set_edgecolor("#B0B0B0")
    if rr == 0:
        cell.set_facecolor("#222222"); cell.set_text_props(color="white", weight="bold")
    else:
        is_sig = body[rr][7] == "Yes"
        if cc in (5, 6):
            cell.set_facecolor("#FFE08A" if is_sig else "#F5F5F5")
            if is_sig:
                cell.set_text_props(weight="bold")
fig.text(0.5, 0.02,
         "a One-sided one-sample t tests across subjects (H1: mean Δ < 0).\n"
         "b Benjamini-Hochberg FDR over the 7 bands within each Top-k block. Bold/highlighted: qBH < .05.",
         ha="center", fontsize=9)
fig.savefig("analysis/predicted_figures/table_zero_intra.png", dpi=200, bbox_inches="tight")
print("wrote table_zero_intra.png")

print("\nsanity check  q >= p ?")
for r in rows:
    p, q = float(r["p_one_sided"]), float(r["q_BH_FDR"])
    if q + 1e-12 < p:
        print("VIOLATION", r["mode"], r["perturb"], r["metric"], r["band"], p, q)
print("all ok")
