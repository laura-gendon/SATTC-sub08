"""Assemble laura-gendon/The-accuracy-of-inter-and-intra-with-seed-3407 layout under OUT."""
from __future__ import annotations

import csv
import shutil
import statistics as st
from collections import defaultdict
from pathlib import Path

NB = Path(__file__).resolve().parents[1]
OUT = NB / "_delivery_seed3407_repo"


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def band_zero_means(summary: Path) -> dict[str, float]:
    rows = list(csv.DictReader(summary.open(encoding="utf-8")))
    by: dict = defaultdict(dict)
    for r in rows:
        by[r["sub_id"]][r["condition"]] = r
    bands = ["delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma"]
    out: dict[str, float] = {}
    for band in bands:
        drops = [
            float(by[f"{sid:02d}"][f"zero_{band}"]["delta_top1"]) for sid in range(1, 11)
        ]
        out[band] = st.mean(drops)
    return out


def original_table(summary: Path) -> tuple[list[tuple[str, float, float]], float, float]:
    rows = list(csv.DictReader(summary.open(encoding="utf-8")))
    by: dict = defaultdict(dict)
    for r in rows:
        by[r["sub_id"]][r["condition"]] = r
    table: list[tuple[str, float, float]] = []
    t1, t5 = [], []
    for sid in range(1, 11):
        s = f"{sid:02d}"
        o = by[s]["original"]
        a, b = float(o["top1"]), float(o["top5"])
        table.append((s, a, b))
        t1.append(a)
        t5.append(b)
    return table, st.mean(t1), st.mean(t5)


def fmt_table(table: list[tuple[str, float, float]], mean_t1: float, mean_t5: float) -> str:
    lines = ["| sub | Top-1 | Top-5 |", "|-----|-------|-------|"]
    for s, a, b in table:
        lines.append(f"| {s} | {a:.1f} | {b:.1f} |")
    lines.append(f"| **mean** | **{mean_t1:.1f}** | **{mean_t5:.1f}** |")
    return "\n".join(lines)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()

    intra_src = NB / "data/acc_ori_zero_noise_results_intra_seed3407"
    inter_src = NB / "data/acc_ori_zero_noise_results_inter_seed3407"
    intra_dst = OUT / "intra_seed3407/acc_results"
    inter_dst = OUT / "inter_seed3407/acc_results"
    shutil.copytree(intra_src, intra_dst)
    shutil.copytree(inter_src, inter_dst)

    code = OUT / "code"
    copy_file(NB / "data/acc_ori_zero_noise", code / "acc_ori_zero_noise")
    copy_file(NB / "data/gaussian-noise", code / "gaussian-noise")
    copy_file(NB / "data/amplitude&phase(orignal)", code / "amplitude&phase(orignal)")
    copy_file(NB / "scripts/zero_bands_subjects", code / "zero_bands_subjects")
    copy_file(NB / "scripts/download_ckpts_seed3407.py", code / "download_ckpts_seed3407.py")
    copy_file(NB / "scripts/run_band_ablation_seed3407.py", code / "run_band_ablation_seed3407.py")
    copy_file(NB / "scripts/download_seed3407_all_curl.ps1", code / "download_seed3407_all_curl.ps1")
    copy_file(NB / "scripts/_print_seed3407_comparison.py", code / "print_seed3407_comparison.py")

    intra_sum = intra_src / "all_subs_ori_zero_noise_summary.csv"
    inter_sum = inter_src / "all_subs_ori_zero_noise_summary.csv"
    it, im1, im5 = original_table(intra_sum)
    et, em1, em5 = original_table(inter_sum)
    iz = band_zero_means(intra_sum)
    ez = band_zero_means(inter_sum)

    readme = f"""# The accuracy of inter and intra with seed3407

Things-EEG **original vs band-zero vs power-matched Gaussian noise** Top-1 / Top-5 accuracy for **10 subjects**, using **seed=3407** checkpoints from [junmoxiao-cloud/2026BMI-](https://github.com/junmoxiao-cloud/2026BMI-).

## Protocol

| Setting | Encoder | Channels | Checkpoint source |
|---------|---------|----------|-------------------|
| **Intra** | EEGProject | 17 (O+P) | `results/intra-subjects-seed3407/.../checkpoint_test_best.pth` |
| **Inter** | TSConv | all 63 | `results/inter-subjects-seed3407/.../checkpoint_test_best.pth` |

- Seed: **3407** (checkpoint training seed + Gaussian-noise RNG; zero-band EEG is seed-independent)
- Bands (Hz): delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30, low_gamma 30–45, gamma 45–70, high_gamma 70–100
- Zero: Fourier-mask band erasure (`code/zero_bands_subjects`)
- Noise: power-matched complex Gaussian from original amplitude & phase (`code/gaussian-noise`, `--seed 3407`)
- Eval: `code/acc_ori_zero_noise` (CPU, `image_test_aug=True`, RN50 fused aug features)

Sister repos: [seed2025](https://github.com/laura-gendon/The-accuracy-of-inter-and-intra-with-seed2025), [seed9999](https://github.com/laura-gendon/The-accuracy-of-inter-and-intra-with-seed9999)

## Results

### Intra seed3407 — Original Top-1 / Top-5 (%)

{fmt_table(it, im1, im5)}

Group-mean Top-1 drop when zeroed: theta **{iz['theta']:+.1f}**, beta {iz['beta']:+.1f}, delta {iz['delta']:+.1f}, alpha {iz['alpha']:+.1f}; gamma bands ≈ 0.

Files: `intra_seed3407/acc_results/`

### Inter seed3407 — Original Top-1 / Top-5 (%)

{fmt_table(et, em1, em5)}

Group-mean Top-1 drop when zeroed: delta **{ez['delta']:+.1f}**; theta/alpha/beta ≈ −5 to −6; gamma bands ≈ 0.

Files: `inter_seed3407/acc_results/`

### Intra vs Inter (same seed3407 weights)

| Setting | mean Top-1 | mean Top-5 |
|---------|------------|------------|
| **Intra** | **{im1:.1f}** | **{im5:.1f}** |
| **Inter** | **{em1:.1f}** | **{em5:.1f}** |
| **Intra − Inter** | **{im1 - em1:+.1f}** | **{im5 - em5:+.1f}** |

Each subject folder contains:
- `sub-XX_ori_zero_noise_acc.csv` — original / zero / noise per band
- `sub-XX_ori_zero_noise_acc.png` — bar figure
- `all_subs_ori_zero_noise_summary.csv` — all subjects stacked

## Code

| File | Role |
|------|------|
| `code/run_band_ablation_seed3407.py` | Batch: zero → amp/phase → noise → eval (intra+inter) |
| `code/download_ckpts_seed3407.py` | Download seed3407 checkpoints from 2026BMI- |
| `code/download_seed3407_all_curl.ps1` | Curl download all intra+inter checkpoints |
| `code/zero_bands_subjects` | Fourier-mask zero 7 bands |
| `code/amplitude&phase(orignal)` | Extract band amplitude & phase |
| `code/gaussian-noise` | Power-matched noise replacement |
| `code/acc_ori_zero_noise` | Eval original vs zero vs noise |
| `code/print_seed3407_comparison.py` | Print intra vs inter summary from local CSVs |

Run from NeuroBridge repo root (needs `data/things_eeg/preprocessed_eeg` + image features). Copy `code/*` into the matching NeuroBridge paths or run with `PYTHONPATH=.` and paths as in scripts.

```powershell
conda activate neurobridge
cd D:\\git\\NeuroBridge
$env:PYTHONPATH = "."
python scripts/download_ckpts_seed3407.py
python scripts/run_band_ablation_seed3407.py --mode both
```

Large EEG `.npy` (zeroed / noise) and `.pth` checkpoints are **not** stored here; regenerate / download with the scripts above.

## Reference

- Checkpoints: [junmoxiao-cloud/2026BMI-](https://github.com/junmoxiao-cloud/2026BMI-) `results/intra-subjects-seed3407` & `results/inter-subjects-seed3407`
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    (OUT / ".gitignore").write_text("*.pth\n__pycache__/\n.DS_Store\n", encoding="utf-8")
    print(f"Packed {OUT}")


if __name__ == "__main__":
    main()
