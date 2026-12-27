| Arm | Test acc. (%) mean +- std | 95% CI | Kept fraction | Bits / original weight (entropy-coded index) | Bits / original weight (1-bit bitmask) | Train s / run | Diverged | Tuning best val / median val |
|---|---|---|---|---|---|---|---|---|
| dense | 89.34 +- 0.15 | [89.23, 89.45] | 1.000 | 16.00 | 16.00 | 68 | 0 | 87.19 / 86.44 |
| tern158 | 88.60 +- 0.18 | [88.47, 88.72] | 1.000 | 1.58 | 1.58 | 69 | 0 | 86.38 / 84.74 |
| prune8_158 | 87.26 +- 0.27 | [87.07, 87.46] | 0.129 | 1.58 | 2.03 | 67 | 0 | 84.88 / 80.63 |
| prune16_158 | 85.81 +- 0.33 | [85.57, 86.05] | 0.075 | 1.58 | 2.20 | 67 | 0 | 83.29 / 80.20 |
| tern300 | 89.80 +- 0.22 | [89.64, 89.95] | 1.000 | 3.00 | 3.00 | 125 | 0 | 87.79 / 85.86 |
| prune8_300 | 88.34 +- 0.21 | [88.19, 88.49] | 0.270 | 3.00 | 3.16 | 67 | 0 | 86.33 / 81.76 |
| prune16_300 | 87.66 +- 0.24 | [87.49, 87.83] | 0.149 | 3.00 | 3.39 | 67 | 0 | 85.74 / 84.67 |

Confirmatory (Holm over 2): ternary minus 8-bit magnitude-pruned at equal bits, margin 0.5 pp

| Budget | Ternary - prune8 (pp) | 95% CI | df | p (one-sided vs 0.5 pp) | p (Holm) | Ternary better by > 0.5 pp? |
|---|---|---|---|---|---|---|
| 158 | +1.33 | [+1.12, +1.55] | 15.4 | 3.026e-07 | 3.026e-07 | yes |
| 300 | +1.45 | [+1.25, +1.65] | 18.0 | 4.259e-09 | 8.519e-09 | yes |

H1 (ternary beats 8-bit pruning by more than 0.5 pp at both budgets): **supported**

Exploratory (uncorrected): other contrasts (pp, 95% CI)

| Contrast | Difference | 95% CI | p (two-sided) |
|---|---|---|---|
| tern158 - prune16_158 | +2.79 | [+2.53, +3.04] | 1.891e-12 |
| prune8_158 - prune16_158 | +1.45 | [+1.17, +1.74] | 4.819e-09 |
| tern300 - prune16_300 | +2.13 | [+1.92, +2.35] | 4.574e-14 |
| prune8_300 - prune16_300 | +0.68 | [+0.47, +0.89] | 2.285e-06 |
| tern300 - tern158 | +1.20 | [+1.01, +1.39] | 1.303e-10 |
| dense - tern300 | -0.46 | [-0.64, -0.28] | 1 |
| dense - prune8_300 | +1.00 | [+0.82, +1.17] | 1.003e-09 |
