import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, csv

rows = list(csv.DictReader(open("analysis/band_importance_five_seed_stats.csv", encoding="utf-8")))
order_pert = ["zero", "noise"]; order_mode = ["intra", "inter"]; order_met = ["top1", "top5"]
bands = ["delta","theta","alpha","beta","low_gamma","gamma","high_gamma"]
lut = {(r["perturb"], r["mode"], r["metric"], r["band"]): r for r in rows}

def dz(r): return float(r["mean_delta_pp"])/float(r["SD"]) if float(r["SD"]) else 0.0
def fp(x):
    x=float(x)
    if x<0.001: return ".000"
    return f"{x:.3f}"[1:] if x<1 else f"{x:.3f}"

fig, ax = plt.subplots(figsize=(11, 22))
ax.axis("off")
ax.set_title("Spectral perturbation, one-sample t (5-seed mean Delta vs 0, N=10; qBH per 7-band block)",
             fontsize=12, fontweight="bold", pad=12)
body=[["Perturb","Mode","Band","Metric","Mean D","Cohen's dz","SD","p","qBH"]]
for pe in order_pert:
    for mo in order_mode:
        for me in order_met:
            for b in bands:
                r=lut[(pe,mo,me,b)]
                q=float(r["q_BH_FDR"]); sig=q<0.05 and float(r["mean_delta_pp"])<0
                body.append([pe,mo,b,me,f'{float(r["mean_delta_pp"]):+.2f}',f'{dz(r):+.3f}',f'{float(r["SD"]):.3f}',fp(r["p_one_sided"]),("BOLD " if sig else "")+fp(r["q_BH_FDR"])])
t=ax.table(cellText=body, loc="center", colWidths=[0.11,0.10,0.14,0.09,0.11,0.12,0.09,0.10,0.14])
t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1,1.05)
for (rr,cc),cell in t.get_celld().items():
    if rr==0:
        cell.set_facecolor("#222222"); cell.set_text_props(color="white", weight="bold")
    else:
        q=float(rows[0]["q_BH_FDR"])  # dummy
        # bold qBH column when significant
        if cc==8 and body[rr][8].startswith("BOLD"):
            cell.set_facecolor("#FFE08A"); cell.set_text_props(weight="bold")
fig.text(0.5,0.01,"a One-sided one-sample t tests were performed across subjects.\nb Bold values indicate qBH < .05.",ha="center",fontsize=9)
fig.savefig("analysis/predicted_figures/spectral_allinone_Qtable.png",dpi=170,bbox_inches="tight")
print("wrote spectral_allinone_Qtable.png")
