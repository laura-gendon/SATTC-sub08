# 显著性分析汇总（论文用）

五 seed（42、9999、2025、1234、3407）平均；被试 n=10。指标：**mean、SD、95% CI、p（单侧）、BH-FDR q**。

---

## 第一部分：频段是否重要（Intra / Inter 分开）

**问题：** 某频段 Fourier 置零后，相对 original 的 Top-1/Top-5 是否显著下降？

**做法：**

- 每个被试、每个 seed 读 `delta_top1` / `delta_top5`（置零或噪声相对 original）。
- 对 5 个 seed **先平均**，得到 10 个被试的 Δ。
- 对 7 个频段分别做单样本 **t 检验**（单侧 H₁：mean Δ < 0）。
- 在同一 block（mode × 扰动类型 × Top-1/Top-5）内对 7 个 band 做 **Benjamini–Hochberg FDR** 得 **q**。

**文件：**

- 全表 CSV：`band_importance_five_seed_stats.csv`
- 分表 Markdown：`band_importance_five_seed_significance.md`
- q 热图（Top-1 zero）：`band_importance_q_heatmap_top1_zero.png`

**置零 Top-1 结论摘要（q < 0.05 视为显著损害）：**

| 频段 | Intra mean Δ (pp) | Intra q | Inter mean Δ (pp) | Inter q |
|------|-------------------|---------|---------------------|---------|
| delta | −22.8 | ≪0.05 | −14.1 | ≪0.05 |
| theta | −32.1 | ≪0.05 | −6.0 | ≪0.05 |
| alpha | −20.9 | ≪0.05 | −5.1 | ≪0.05 |
| beta | −24.7 | ≪0.05 | −5.1 | ≪0.05 |
| low_gamma | −2.0 | ≪0.05 | −0.02 | n.s. |
| gamma / high_gamma | ≈ 0 | n.s. | ≈ 0 | n.s. |

**叙述：** 低频段（delta–beta）在 **Intra 与 Inter 均显著重要**；gamma 类在两种设定下均 **不显著**（q > 0.05）。Intra 上 low_gamma 有小幅显著下降；Inter 上 low_gamma 不显著。

复现：`python scripts/significance_band_importance_five_seed.py --perturb both`

---

## 第二部分：Intra 是否整体高于 Inter

**问题：** 五 seed 平均后的 **original** 精度，Intra 是否显著高于 Inter？

**做法：**

- 每个被试：Intra、Inter 各对 5 seed 平均 Top-1 / Top-5。
- 配对差 **Δ = Intra − Inter**（10 人）。
- 报告 mean Δ、**SD**、**95% CI**（t 分布）；**配对单侧 t 检验** p；Top-1 与 Top-5 两指标做 **BH-FDR** 得 q；Wilcoxon 作补充。

**文件：** `five_seed_intra_vs_inter_significance.md`

**结果摘要：**

| 指标 | mean Δ (pp) | SD | 95% CI | p (t) | q (BH) |
|------|-------------|-----|--------|-------|--------|
| Top-1 | +41.63 | 5.19 | [37.91, 45.35] | 5.58×10⁻¹⁰ | 1.12×10⁻⁹ |
| Top-5 | +39.51 | 6.95 | [34.54, 44.48] | 1.15×10⁻⁸ | 1.15×10⁻⁸ |

---

## 复现命令

```powershell
cd D:\git\NeuroBridge
python scripts/significance_band_importance_five_seed.py --perturb both
python scripts/significance_five_seed_intra_vs_inter.py
python scripts/plot_band_importance_q_heatmap.py
```

seed42 汇总优先从 `D:\git\EEG-spectral-upload\...` 复制；若无则尝试下载 EEG-spectral。
