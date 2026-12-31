"""Five-seed mean band plot: 7 bands x 4 bars (intra-zero, intra-noise, inter-zero, inter-noise) + original line."""
import csv, os, statistics as st
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(REPO, "data")
OUT = os.path.join(REPO, "analysis", "predicted_figures")
SEEDS = ("42", "1234", "2025", "3407", "9999")
BANDS = ["delta","theta","alpha","beta","low_gamma","gamma","high_gamma"]
XLBL = ["Delta","Theta","Alpha","Beta","Low Gamma","Gamma","High Gamma"]

def load_seed(mode, seed):
    # returns dict[(cond,band)] -> list of acc across subjects ; also original list
    if seed=="42":
        folder = f"acc_ori_zero_noise_results_{mode}_seed42"
    else:
        folder = f"acc_ori_zero_noise_results_{mode}_seed{seed}"
    path = os.path.join(DATA, folder, "all_subs_ori_zero_noise_summary.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    acc = defaultdict(list)  # (cond,band)->[(t1,t5)]
    ori = []
    for r in rows:
        c=r["condition"]; b=r["band"]
        t1=float(r["top1"]); t5=float(r["top5"])
        if c=="original":
            ori.append((t1,t5))
        else:
            kind="zero" if c.startswith("zero") else "noise"
            acc[(kind,b)].append((t1,t5))
    return acc, ori

def aggregate(metric):  # metric 0=top1 1=top5
    # per seed: mean over subjects per (kind,band), and ori mean over subjects
    # then mean over seeds
    series = {k:[ [] for _ in BANDS] for k in ["intra_zero","intra_noise","inter_zero","inter_noise"]}
    ori = {"intra":[],"inter":[]}
    for mode in ("intra","inter"):
        for seed in SEEDS:
            acc, o = load_seed(mode, seed)
            ori[mode].append(sum(x[metric] for x in o)/len(o))
            for kind in ("zero","noise"):
                for i,b in enumerate(BANDS):
                    vals=[x[metric] for x in acc[(kind,b)]]
                    series[f"{mode}_{kind}"][i].append(sum(vals)/len(vals))
    mean = {k:[st.mean(v) for v in vv] for k,vv in series.items()}
    mean_ori = {k: st.mean(v) for k,v in ori.items()}
    return mean, mean_ori

def plot_one(metric, title, fname):
    mean, mori = aggregate(metric)
    x=np.arange(len(BANDS)); w=0.19
    groups=[("intra_zero","Intra Zero","#2E86AB"),("intra_noise","Intra Noise","#6EC6E8"),
            ("inter_zero","Inter Zero","#E94F37"),("inter_noise","Inter Noise","#F6A88C")]
    fig,ax=plt.subplots(figsize=(12,6))
    for j,(key,lbl,col) in enumerate(groups):
        off=(j-1.5)*w
        bars=ax.bar(x+off, mean[key], w, label=lbl, color=col, edgecolor="white")
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4, f"{bar.get_height():.1f}",
                    ha="center",va="bottom",fontsize=7)
    # original lines (5-seed mean) + value labels on the lines
    ax.axhline(mori["intra"], color="#0B3D66", ls="--", lw=2, label=f'Original Intra ({mori["intra"]:.1f}%)')
    ax.axhline(mori["inter"], color="#7A1F1F", ls="-.", lw=2, label=f'Original Inter ({mori["inter"]:.1f}%)')
    xr = x[-1] + 0.6
    for key, col, va in (("intra", "#0B3D66", "bottom"), ("inter", "#7A1F1F", "bottom")):
        ax.text(xr, mori[key] + 0.5, f'Original {key.capitalize()}: {mori[key]:.2f}%',
                color=col, fontsize=10, fontweight="bold", va=va, ha="right",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.9))
    ax.set_xticks(x); ax.set_xticklabels(XLBL)
    ax.set_ylabel("Accuracy (%)"); ax.set_title(title, fontsize=13)
    ax.set_xlabel("Frequency band")
    ax.legend(ncols=3, fontsize=9, loc="best")
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, max(max(v) for v in mean.values()+[list(mori.values())])+18 if isinstance(mean.values(),list) else None)
    os.makedirs(OUT, exist_ok=True)
    p=os.path.join(OUT,fname)
    fig.tight_layout(); fig.savefig(p,dpi=170,bbox_inches="tight"); plt.close(fig)
    print("Wrote",p, mean, mori)

if __name__=="__main__":
    plot_one(0,"Five-seed mean Top-1: Intra/Inter × Zero/Gauss-noise per band (bars) + Original (lines)\nseeds 42/1234/2025/3407/9999, averaged over subjects & seeds","five_seed_band_top1_intra_inter_zero_noise.png")
    plot_one(1,"Five-seed mean Top-5: Intra/Inter × Zero/Gauss-noise per band (bars) + Original (lines)\nseeds 42/1234/2025/3407/9999, averaged over subjects & seeds","five_seed_band_top5_intra_inter_zero_noise.png")
