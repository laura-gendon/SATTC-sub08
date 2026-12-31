# Significance: Intra vs Inter (5-seed mean original accuracy)

## Design
- **Unit of analysis:** 10 subjects (paired).
- **Per subject:** mean original Top-1 / Top-5 over seeds 42, 9999, 2025, 1234, 3407.
- **H1:** Intra > Inter (one-sided). **α = 0.05.**
- **Report:** mean Δ, **SD** (across 10 paired diffs), **95% CI** for mean Δ (t, n=10).
- **Tests:** paired one-sided t (H₁: Intra > Inter); Wilcoxon signed-rank (supplementary).
- **BH-FDR q** over Top-1 and Top-5 (2 comparisons).
- seed42 from EEG-spectral archive; other seeds from local summary CSVs.

## Results

| metric | mean Δ (pp) | SD | 95% CI | p (t, 1-sided) | q (BH) | Wilcoxon p |
|--------|-------------|-----|--------|----------------|--------|------------|
| Top-1 | **41.63** | 5.19 | [37.91, 45.35] | 5.576e-10 | 1.115e-09 | 0.0009766 |
| Top-5 | **39.51** | 6.95 | [34.54, 44.48] | 1.154e-08 | 1.154e-08 | 0.0009766 |

Mean accuracy: Intra Top-1 **63.13%**, Inter **21.50%**.

### Top-1 (%) — per-subject Δ (pp)

Per-subject diff (pp):
| sub | intra−inter |
|-----|-------------|
| 01 | +30.6 |
| 02 | +40.0 |
| 03 | +45.7 |
| 04 | +41.9 |
| 05 | +38.0 |
| 06 | +42.0 |
| 07 | +46.2 |
| 08 | +49.7 |
| 09 | +42.1 |
| 10 | +40.1 |

## Interpretation
Both metrics: mean Δ > 0 with q < 0.05 ⇒ Intra significantly higher than Inter on original accuracy.
