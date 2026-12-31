import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZERO = {
 "Intra-Top1": [("delta","-22.77","4.6e-9",1),("theta","-32.09","2.4e-7",1),("alpha","-20.87","2.8e-6",1),("beta","-24.68","1.6e-6",1),("low_gamma","-1.97","2.2e-4",1),("gamma","-0.02","0.542",0),("high_gamma","+0.21","0.907",0)],
 "Intra-Top5": [("delta","-16.41","1.1e-7",1),("theta","-28.14","2.2e-6",1),("alpha","-15.42","7.1e-6",1),("beta","-18.67","7.1e-6",1),("low_gamma","-0.84","7.8e-3",1),("gamma","+0.08","0.796",0),("high_gamma","+0.27","0.972",0)],
 "Inter-Top1": [("delta","-14.11","7.1e-6",1),("theta","-5.95","3.9e-4",1),("alpha","-5.14","7.1e-6",1),("beta","-5.12","9.2e-5",1),("low_gamma","-0.02","0.561",0),("gamma","+0.04","0.809",0),("high_gamma","+0.05","0.931",0)],
 "Inter-Top5": [("delta","-28.14","2.4e-8",1),("theta","-10.87","5.5e-7",1),("alpha","-8.35","1.5e-6",1),("beta","-8.64","1.5e-5",1),("low_gamma","+0.03","0.757",0),("gamma","+0.11","0.830",0),("high_gamma","-0.03","0.470",0)],
}
NOISE = {
 "Intra-Top1": [("delta","-19.97","5.1e-8",1),("theta","-33.98","5.1e-8",1),("alpha","-18.41","8.3e-7",1),("beta","-26.08","8.0e-7",1),("low_gamma","-2.36","3.3e-4",1),("gamma","-0.89","3.1e-3",1),("high_gamma","-0.03","0.414",0)],
 "Intra-Top5": [("delta","-14.63","8.3e-7",1),("theta","-30.38","1.2e-6",1),("alpha","-13.88","1.2e-6",1),("beta","-20.25","1.7e-6",1),("low_gamma","-1.37","1.5e-4",1),("gamma","-0.41","1.3e-2",1),("high_gamma","+0.02","0.562",0)],
 "Inter-Top1": [("delta","-12.71","1.4e-5",1),("theta","-7.59","5.7e-5",1),("alpha","-5.49","1.5e-5",1),("beta","-5.20","5.7e-5",1),("low_gamma","-0.10","0.236",0),("gamma","-0.08","0.236",0),("high_gamma","+0.11","0.967",0)],
 "Inter-Top5": [("delta","-25.38","3.6e-8",1),("theta","-13.92","3.9e-7",1),("alpha","-9.00","1.6e-6",1),("beta","-9.45","1.4e-5",1),("low_gamma","+0.01","0.730",0),("gamma","+0.14","0.836",0),("high_gamma","+0.04","0.730",0)],
}

fig, axes = plt.subplots(2, 4, figsize=(24, 10))
fig.suptitle("Spectral ablation (N=10, 5-seed mean; q = BH-FDR over 7 bands)", fontsize=16, fontweight="bold")
rows = [("Zero", ZERO, "#2E86AB"), ("Noise", NOISE, "#E94F37")]
for r, (gname, gdata, col) in enumerate(rows):
    for c, (key, vals) in enumerate(gdata.items()):
        ax = axes[r][c]
        ax.axis("off")
        ax.set_title(("%s | " % gname) + key, fontsize=12, fontweight="bold", color=col, pad=6)
        tbl = [["Band", "mean D (pp)", "q", "Sig"]]
        for b, d, q, s in vals:
            tbl.append([b, d, q, "Yes" if s else "No"])
        t = ax.table(cellText=tbl, loc="center", colWidths=[0.27, 0.27, 0.29, 0.15])
        t.auto_set_font_size(False)
        t.set_fontsize(10)
        t.scale(1, 1.45)
        for (rr, cc), cell in t.get_celld().items():
            if rr == 0:
                cell.set_facecolor(col)
                cell.set_text_props(color="white", weight="bold")
            elif cc == 3:
                cell.set_facecolor("#D6F0D6" if tbl[rr][3] == "Yes" else "#F2F2F2")
                cell.set_text_props(weight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = "analysis/predicted_figures/spectral_perturbation_tables.png"
fig.savefig(out, dpi=180, bbox_inches="tight")
print("wrote", out)
