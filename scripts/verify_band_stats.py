"""Independent re-derivation of the band-perturbation stats from raw seed CSVs,
cross-checked against analysis/band_importance_five_seed_stats.csv."""
from __future__ import annotations
import csv, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(REPO, "data")
SEEDS = ("42", "9999", "2025", "1234", "3407")
BANDS = ("delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma")


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); ranked = p[o]
    q = np.empty(n); prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, ranked[i] * n / (i + 1)); q[i] = prev
    out = np.empty(n); out[o] = np.minimum(q, 1.0)
    return out


def seed_table(mode, seed):
    """-> {(cond, band): {sub: (d1, d5)}} plus {sub: (t1, t5)} for original."""
    path = os.path.join(
        DATA, f"acc_ori_zero_noise_results_{mode}_seed{seed}", "all_subs_ori_zero_noise_summary.csv"
    )
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    cond = defaultdict(dict); ori = {}
    for r in rows:
        sub = r["sub_id"]; c = r["condition"]
        t1, t5 = float(r["top1"]), float(r["top5"])
        if c == "original":
            ori[sub] = (t1, t5)
        else:
            kind = "zero" if c.startswith("zero") else "noise"
            band = r["band"]
            cond[(kind, band)][sub] = (t1, t5, float(r["delta_top1"]), float(r["delta_top5"]))
    return cond, ori


def main():
    cache = {(m, s): seed_table(m, s) for m in ("intra", "inter") for s in SEEDS}

    # ---- 1. original baselines (5-seed mean over subjects) ----
    print("== original baselines ==")
    base = {}
    for m in ("intra", "inter"):
        t1s, t5s = [], []
        for s in SEEDS:
            _, ori = cache[(m, s)]
            t1s.append(np.mean([v[0] for v in ori.values()]))
            t5s.append(np.mean([v[1] for v in ori.values()]))
        base[m] = (np.mean(t1s), np.mean(t5s))
        print(f"{m:6s} Top-1={np.mean(t1s):.4f}  Top-5={np.mean(t5s):.4f}")

    # ---- 2. per-subject 5-seed mean DELTA recomputed from raw acc ----
    # delta = acc(perturbed) - acc(original) per seed, then mean over seeds
    out_rows = []
    for mode in ("intra", "inter"):
        for kind in ("zero", "noise"):
            for band in BANDS:
                for mi, metric in enumerate(("top1", "top5")):
                    per_sub = []
                    for sid in range(1, 11):
                        sub = f"{sid:02d}"
                        ds = []
                        for seed in SEEDS:
                            cond, ori = cache[(mode, seed)]
                            t1, t5, d1, d5 = cond[(kind, band)][sub]
                            acc = (t1, t5)[mi]
                            ds.append(acc - ori[sub][mi])
                        per_sub.append(np.mean(ds))
                    x = np.array(per_sub)
                    mean = float(x.mean()); sd = float(x.std(ddof=1))
                    t, p = stats.ttest_1samp(x, 0.0, alternative="less")
                    out_rows.append(dict(mode=mode, perturb=kind, metric=metric, band=band,
                                         mean=mean, sd=sd, t=float(t), p=float(p), n=len(x)))
            # BH within (mode, perturb, metric) block already handled below
    # BH per block
    for mode in ("intra", "inter"):
        for kind in ("zero", "noise"):
            for metric in ("top1", "top5"):
                blk = [r for r in out_rows
                       if r["mode"] == mode and r["perturb"] == kind and r["metric"] == metric]
                qs = bh([r["p"] for r in blk])
                for r, q in zip(blk, qs):
                    r["q"] = float(q)

    # ---- 3. compare against existing stats CSV ----
    ref = {(r["mode"], r["perturb"], r["metric"], r["band"]): r
           for r in csv.DictReader(open(os.path.join(REPO, "analysis", "band_importance_five_seed_stats.csv"), encoding="utf-8"))}
    print("\n== cross-check vs band_importance_five_seed_stats.csv ==")
    bad = 0
    for r in out_rows:
        k = (r["mode"], r["perturb"], r["metric"], r["band"])
        e = ref[k]
        for ours, theirs, name, tol in (
            (r["mean"], float(e["mean_delta_pp"]), "mean", 5e-5),
            (r["sd"], float(e["SD"]), "SD", 5e-5),
            (r["t"], float(e["t_stat"]), "t", 5e-5),
            (r["p"], float(e["p_one_sided"]), "p", 5e-7 * max(1.0, float(e["p_one_sided"]))),
            (r["q"], float(e["q_BH_FDR"]), "q", 5e-7 * max(1.0, float(e["q_BH_FDR"]))),
        ):
            if abs(ours - theirs) > tol:
                print(f"MISMATCH {k} {name}: recomputed={ours:.6g} vs csv={theirs:.6g}")
                bad += 1
    print("mismatches:", bad)

    # ---- 4. monotonicity / sanity invariants ----
    print("\n== invariants ==")
    viol = [r for r in out_rows if r["q"] + 1e-12 < r["p"]]
    print("q >= p violations:", len(viol))
    ns = [r for r in out_rows if r["mode"] == "inter" and r["band"] in ("low_gamma", "gamma", "high_gamma")
          and r["perturb"] == "zero"]
    print("inter zero high-band q range:", f'{min(r["q"] for r in ns):.3f} - {max(r["q"] for r in ns):.3f}')
    lo = [r for r in out_rows if r["band"] in ("delta", "theta", "alpha", "beta")]
    print("all low-band q < 0.05:", all(r["q"] < 0.05 for r in lo))

    # ---- 5. write full recomputed CSV ----
    outp = os.path.join(REPO, "analysis", "band_importance_five_seed_stats_recomputed.csv")
    with open(outp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "perturb", "metric", "band", "mean_delta_pp", "SD",
                    "cohen_dz", "t_stat", "p_one_sided", "q_BH_FDR"])
        for r in out_rows:
            w.writerow([r["mode"], r["perturb"], r["metric"], r["band"],
                        f'{r["mean"]:.4f}', f'{r["sd"]:.4f}', f'{r["mean"]/r["sd"]:.4f}',
                        f'{r["t"]:.4f}', f'{r["p"]:.6g}', f'{r["q"]:.6g}'])
    print("\nwrote", outp)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
