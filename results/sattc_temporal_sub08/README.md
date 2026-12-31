# SATTC / ATM-S `sub-08` Temporal 消融复现结果

本目录存放对 `sub-08_final.pth`（THINGS-EEG2 `sub-08` intra-subject，ATM-S 编码器 + SATTC 框架）执行的完整三阶段 Temporal 消融实验结果、600 DPI 图件与报告，与频谱消融目录 [`results/sattc_band_sub08/`](../sattc_band_sub08/) 并列组织。

> 按照仓库 `.gitignore` 规则，权重（`*.pth`）、图像特征（`*.pt`）和 EEG 数据（`*.npy`）**不入库**。

## 文件地图

- **源码**：[`scripts/sattc_temporal_sub08/`](../../scripts/sattc_temporal_sub08/)
  - `atms_model.py` — 自包含 `ATMS` 定义与 `strict=True` 权重加载器（67 keys，`3,641,413` 参数）
  - `sattc_calibration.py` — 官方 SATTC (CVPR 2026) 测试时校准模块（`raw_cosine` / `sattc_full` / `sattc_nosaw`）
  - `temporal_operators.py` — Phase 1/2/3 时频算子与单被试 McNemar / Bootstrap / BH-FDR 统计函数
  - `run_sattc_temporal_ablation.py` — 主实验运行脚本（标准 CLI 参数，默认仓库相对路径）
  - `plot_sattc_temporal_results.py` — 600 DPI 图件生成脚本（可选 `--nb-results-dir` 叠加 NeuroBridge 对照）
  - `export_flat_summary.py` — 零 GPU 生成对标同事风格的扁平汇总表
  - `verify_sattc_report_numbers.py` — 报告与汇总表自动化数值核验脚本
- **汇总表与报告**（本目录）：
  - [`sub08_sattc_temporal_summary.csv`](sub08_sattc_temporal_summary.csv) — 66 行扁平汇总表（对标 [`sub08_sattc_band_results.csv`](../sattc_band_sub08/sub08_sattc_band_results.csv)）
  - [`SATTC_Temporal_Ablation_Report.md`](SATTC_Temporal_Ablation_Report.md) — 完整中文实验报告（含嵌图、表格与跨架构对比）
  - `run_metadata.json` — 硬件、依赖版本、SHA256、基线精度与耗时
- **原始逐阶段结果**（本目录）：
  - `phase1_windows_dc.csv`、`phase1_uniform_100ms.csv`、`phase1_t2_split.csv`、`phase1_sliding_52ms.csv`
  - `phase2_fullepoch_fft_tukey.csv`、`phase2_multires_stft.csv`、`phase2_cross_arch_corr.json`
  - `phase3_dose_response.csv`、`phase3_paired_contrast.csv`
- **600 DPI 结果图**（[`figures/`](figures/)）：
  - `fig1_phase1_temporal_profile.png`
  - `fig2_phase2_tf_heatmaps.png`
  - `fig3_phase3_dose_response.png`
  - `fig4_sattc_calibration_effect.png`

## 与 `results/sattc_band_sub08/` 的评估头对齐说明

| 本目录 `eval_mode` | 对标 `sub08_sattc_band_results.csv` | 校准配置 | `sub-08` 基线 (Top-1 / Top-5) |
|---|---|---|---:|
| **`raw_cosine`** | 近似 `atm`（改为 L2 余弦检索，对齐 NeuroBridge） | 无白化、无 CSLS、无 PoE | `40.50% / 74.00%` |
| **`sattc_full`** | 对应 `sattc` | `SAW(0.6) + Auto-ImgWhiten(0.5) + Ada-CSLS + MNN-PoE(β=1.9)` | `40.50% / 67.50%` |
| **`sattc_nosaw`** | 对应 `nosaw_sattc` | 关闭白化，仅保留 `Ada-CSLS + MNN-PoE(β=1.9)` | **`46.50% / 80.50%`** |

> 与同事的频谱消融结论完全呼应：在单被试测试集（$N=200 < D=1024$）下，全协方差白化（`SAW`）会因秩亏拉低 Top-5；关闭白化后（`sattc_nosaw` / `nosaw_sattc`）Top-1 与 Top-5 均大幅提升，且底层时频依赖结构与 `raw_cosine` 高度一致（Phase 2 35 格 Pearson $r = 0.9163$）。

## 复现步骤（在仓库根目录执行）

1. 将本地文件放到默认路径（或通过 CLI 参数指定）：
   - 权重：`data/checkpoints/sub-08_final.pth`（SHA256: `fa3cb140c07f1c687ec6fa27c83cda835d6cf18ba31d07df044a4ee48ccb7460`）
   - EEG：`data/things_eeg/preprocessed_eeg/sub-08/test.npy`（THINGS-EEG2）
   - 图像特征：`data/things_eeg/image_feature/ViT-H-14_features_test.pt`（可从 Hugging Face `LidongYang/EEG_Image_decode` 下载，SHA256: `2d772e733ae9afe01f60547c38f0026a094347aa56fefd77cf375cf53667cdc9`）
2. 依次运行：

```bash
python scripts/sattc_temporal_sub08/run_sattc_temporal_ablation.py
python scripts/sattc_temporal_sub08/export_flat_summary.py
python scripts/sattc_temporal_sub08/plot_sattc_temporal_results.py
python scripts/sattc_temporal_sub08/verify_sattc_report_numbers.py
```

如需同时重新计算与 NeuroBridge 的跨架构相关系数并叠加对照曲线，可为前三条命令附加 `--nb-results-dir <NeuroBridge_temporal_ablation_results_path>`。
