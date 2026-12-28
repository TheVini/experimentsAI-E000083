# E000083 — Ternary weights or magnitude pruning at equal total bits? A small CIFAR-10 CNN at 1.585 and 3 bits per original weight, with the index cost counted

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000083 |
| Techniques | iterative magnitude pruning, absmean ternary weights (BitNet b1.58), equal-bit-budget comparison, entropy-coded sparse index, independent tuning draws per arm, Welch test against a margin with Holm |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + Pre-registered equal-bit comparison with the index cost counted in the form most favourable to pruning (entropy-coded positions, kept weights assumed lossless at 8 or 16 bits), equal tuning per arm (12 independent trials of 3 tuning seeds), 10 final seeds, a 0.5 pp margin and Holm over two budgets: ternary ahead by 1.33 and 1.45 pp, p <= 3e-7; Realized bit counts are reported in two index forms (entropy-coded and 1-bit bitmask), and the 16-bit pruning arms and the dense reference make the size of each effect readable: the choice of kept-weight precision alone moves the pruned network by 0.7 to 1.5 pp; Gives the first number of this repository for ternary weights against pruning at the same stored size on the CNN of E000007, with the same schedule length, steps and augmentation for every arm / − One small CNN (about 0.36M parameters), one dataset (CIFAR-10), 30 epochs, one pruning method (layer-wise iterative magnitude pruning with uniform per-layer fractions) and kept weights at 8 or 16 bits: pruning combined with lower-bit quantization of the kept weights, structured pruning, per-layer sparsity allocation and longer fine-tuning were not tested and could narrow the gap; The comparison to the dense network and the wider ternary network is not compute-matched (the 1.376-times-wider ternary network takes about 1.8 times the time per run); the confirmatory contrasts are at equal steps, not at equal wall-clock time or memory bandwidth, and no real packed or sparse kernel was measured: sizes are analytic bit counts; The tuning used a 15-epoch proxy for the 30-epoch final runs and the pruning schedule scales with the epochs, so the pruned arms were tuned under a compressed schedule; the large gap in median tuning trials (pruned networks much less robust) suggests that more trials could help them more than the ternary arms |
| Potential benefits | A practical hint for compressing small CNNs to about 1.6 to 3 bits per weight: ternary training from scratch gave 1.3 to 1.5 pp more CIFAR-10 accuracy than magnitude pruning with 8-bit kept weights at the same analytic size, even when the sparse index is assumed to be ideally entropy-coded |
| Processing time | 03:54:05 |
| Conclusion | H1 is supported: at equal total bits per original weight, with the cost of the position index counted in the form most favourable to pruning, the absmean-ternary CNN beats the same CNN pruned by iterative magnitude pruning with 8-bit kept weights at both budgets: by 1.33 pp [1.12, 1.55] at 1.585 bits (88.60% against 87.26%; one-sided p = 3.0e-7 against the 0.5 pp margin, Holm p = 3.0e-7) and by 1.45 pp [1.25, 1.65] at 3.0 bits (89.80% for the 1.376-times-wider ternary network against 88.34%; Holm p = 8.5e-9). Pruning with 16-bit kept weights is worse still (85.81% and 87.66%; ternary ahead by 2.79 and 2.13 pp), because fewer weights survive (kept fractions 0.075 and 0.150 against 0.129 and 0.270 for 8 bits), and under the plain 1-bit-bitmask index the pruned networks need 2.03 to 3.39 bits per original weight, above the budget, which would widen the gap. Exploratory: at 3.0 bits the wider ternary network is 0.46 pp [0.28, 0.64] above the dense 16-bit network of width 1 (89.80% against 89.34%), at about 1.8 times its training time (125 s against 68 s per run), so that comparison is not compute-matched; the width-1 ternary network is 0.74 pp below the dense one at 1.585 bits; the pruned networks were also much more sensitive to the hyperparameters (median tuning trial 80.6% and 81.8% against 84.7% and 85.9% for the ternary arms). The expectation written before the run (the first test shown, the second about as likely as not) was too cautious on the second: pruning did not win at the higher budget. No run diverged (70 final runs). Limits: the pruned networks keep their weights at 8 or 16 bits, so pruning combined with 4-bit or 2-bit weights was not tested and could close part of the gap. |
| Concluded on | 2026-12-26 |
| Fields that may benefit | image classification, model compression |
| Relevance at conclusion | 2.30N 2.5 · E 3 · R 3 · T 1.25 · A 1 · C 2 |
| Relevance at last commit | 2.30N 2.5 · E 3 · R 3 · T 1.25 · A 1 · C 2 |
| DOI (Zenodo) | [10.5281/zenodo.25693950](https://doi.org/10.5281/zenodo.25693950) (all versions); v1.0.1: [10.5281/zenodo.25701677](https://doi.org/10.5281/zenodo.25701677); v1.0.0: [10.5281/zenodo.25693951](https://doi.org/10.5281/zenodo.25693951) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000083](https://huggingface.co/datasets/Vigomba/experimentsAI-E000083) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.35 to 2.30 (C 2.5 to 2.0). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-26 · ERS at conclusion: 2.30 · ERS at last commit: 2.30 · Total processing time: 03:54:05 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000083` before the first tuning run.

## 1. Intention and hypothesis

A ternary network stores about 1.585 bits (log2 3) per weight; a pruned network stores fewer weights at higher precision plus the position of the kept ones. A large-model study finds that quantization beats pruning in most settings and that pruning wins only at very high compression, but it assumes no cost for storing the sparsity mask [1]; a bit-count model for sparse storage that includes the index cost exists for CIFAR-10 CNNs [2], and a binarization paper compares against pruning on ResNets [3]. The two searches of 2026-12-26 found no equal-bit comparison of ternary weights against iterative magnitude pruning with the index cost counted in a small CNN [1, 2, 3, 4]. This experiment makes that comparison at two budgets.

- **Data and model:** CIFAR-10, standard augmentation (flip and crop), the CNN of E000007 (conv 64-64-128-128 with batch norm and max-pooling, 2-layer head of width 256, classifier). "Prunable" weights are those of the three inner convolutions and the two head layers (356 352 weights at width 1); the first convolution, the classifier, batch norms and biases stay in full precision in every arm and are not counted.
- **Budgets:** bits per original prunable weight: 1.585 (= log2 3, the ternary network at width 1) and 3.0.
- **Arms (7):** `dense` (reference only, 16 bits per weight); `tern158` (absmean ternary, width 1, 1.585 bits); `tern300` (absmean ternary, every width multiplied by sqrt(3 / log2 3) = 1.376, about 3.0 bits per original weight, counted exactly from the layers); `prune8_158`, `prune8_300` (iterative magnitude pruning, kept weights stored with 8 bits), `prune16_158`, `prune16_300` (same, 16 bits). The kept fraction f of the pruned arms solves bits × f + H(f) = budget, where H(f) is the entropy of the kept positions (an ideal entropy-coded index, the form **most favourable to pruning**); the fractions are 0.128 and 0.270 (8 bits), 0.075 and 0.150 (16 bits). The weights of a pruned network are trained in bf16/fp32 and assumed to be stored losslessly at 8 or 16 bits, which also favours pruning. The realized bits per original weight are reported in the entropy form and in the 1-bit-bitmask form (more costly for pruning).
- **Pruning procedure:** dense training for the first 40% of the epochs, then layer-wise magnitude pruning on a cubic schedule at the end of each epoch until the final fraction at 80% (each layer keeps the same fraction), then fine-tuning with the final mask for the last 20%; the total number of steps equals that of the ternary arms.
- **Tuning (equal budget per arm):** 12 independent random-search trials per arm (own random stream; lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head-initialization multiplier log-U[0.1, 3]), each trained with the 3 tuning seeds 1000 to 1002 for 15 epochs on the fixed 45k/5k split, score = mean validation accuracy. 7 × 36 = 252 tuning runs (the pruning schedule scales with the 15 epochs).
- **Final runs:** 10 seeds per arm, 30 epochs on the full 50k training set, test accuracy at the last epoch; a diverged run is scored 10.0 and counted; 70 runs.
- **Confirmatory (Holm over 2):** tern minus `prune8` at each budget, one-sided Welch-Satterthwaite test against the margin 0.5 pp (H0 difference <= 0.5 pp); **H1** = both shown.
- **Exploratory (uncorrected):** ternary against `prune16`, `prune8` against `prune16`, `tern300` against `tern158`, the dense reference, the realized bit counts, train seconds, divergences.
- **Expectation written before the run:** at 1.585 bits I expect ternary to beat the pruned network clearly (a kept fraction of 13% leaves little capacity), so the first test should be shown; at 3.0 bits the pruned network keeps 27% of the weights at 8 bits and I expect the gap to shrink to the order of the margin, so the second test is about as likely as not (queue risk note: pruning may win at the high budget).
- **Disclosure:** the analysis was tested on synthetic data; after the pre-registration commit and before any tuning or final run I ran a 5-epoch test of each of the 7 arms with one fixed untuned configuration (validation accuracies at 5 epochs, one untuned configuration, recorded in `logs/runs.jsonl`, not used for any decision, but seen by me: dense 79.3, tern158 78.1, tern300 79.8, prune8_158 76.1, prune16_158 72.2, prune8_300 78.5, prune16_300 76.8, which is why I expect ternary to lead at the low budget; the realized bit counts of 1.585 and 3.0 were checked in the same test); I know the results of E000007 for the dense and ternary arms (89.64% and 88.96% at 30 epochs).
- **Literature (two real searches, 2026-12-26):** pruning against quantization [1, 2, 3] and ternary networks against magnitude pruning at matched size [4]; none counts the index cost in an equal-bit comparison on a small CNN.

## 2. Methodology

### 2.1 Data
CIFAR-10, downloaded by torchvision on first use (about 170 MB); the tuning split is the fixed 45k/5k split of E000007 (permutation seed 12345).

### 2.2 Models and schedule
As described above (`src/model.py`, `src/main.py`): AdamW, one-cycle schedule (15% warm-up), batch 256, bf16 autocast, 15 epochs for tuning and 30 for the final runs; pruning 40% to 80% of the epochs.

### 2.3 Reproduce
```bash
cd experiments/E000083-pruning-vs-ternary-equal-bits
uv sync --frozen && bash scripts/reproduce.sh
```
CIFAR-10 (about 170 MB) is downloaded by torchvision on first use.

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 70 final runs (10 seeds in each of 7 arms), 0 diverged; 7 arms x 12 trials x 3 tuning seeds = 252 tuning runs; tuned configurations in `configs/best_*.yaml`. Bits per original weight are analytic counts of the prunable weights (entropy-coded index and 1-bit bitmask form); no packed or sparse kernel was measured.

### 3.1 Test accuracy by arm and the confirmatory contrasts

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


**Reading by the pre-registered rule:** ternary minus 8-bit pruning is +1.33 pp [+1.12, +1.55] at 1.585 bits and +1.45 pp [+1.25, +1.65] at 3.0 bits; both are above the 0.5 pp margin (one-sided p = 3.0e-7 and 4.3e-9; Holm p = 3.0e-7 and 8.5e-9), so **H1 is supported**.

### 3.2 Exploratory comparisons (uncorrected)
- Pruning with 16-bit kept weights is worse than with 8-bit ones at both budgets (-1.45 pp at 1.585 bits, -0.68 pp at 3.0 bits), because fewer weights survive (kept fractions 0.075 and 0.150 against 0.129 and 0.270); the ternary network is ahead of it by 2.79 and 2.13 pp.
- Under the 1-bit-bitmask index the pruned networks need 2.03 to 3.39 bits per original weight against the budgets of 1.585 and 3.0, so the accounting of the confirmatory contrast favours pruning; the entropy-coded index is the ideal lower bound.
- Dense 16-bit reference: 89.34%. The width-1 ternary network is 0.74 pp below it at 1.585 bits; the 1.376-times-wider ternary network is 0.46 pp [0.28, 0.64] above it at 3.0 bits, at about 1.8 times the training time (125 s against 68 s per run), so that comparison is not compute-matched. Doubling the ternary budget from 1.585 to 3.0 bits (by width) gains 1.20 pp [1.01, 1.39].
- Robustness to hyperparameters: the median tuning trial (validation accuracy, 15 epochs) is 84.7% (tern158) and 85.9% (tern300) against 80.6% and 81.8% for the 8-bit pruned arms and 80.2% and 84.7% for the 16-bit pruned arms; the best trials are 86.4 and 87.8 against 84.9 and 86.3.

#### Exploratory and unexpected findings
- The expectation written before the run gave the second test about even odds; the ternary advantage at 3.0 bits (1.45 pp) is as large as at 1.585 bits (1.33 pp), so the gap did not shrink with the budget as I expected. I did not test pruning with lower-bit kept weights, which would keep more weights per budget and is the most likely way for pruning to recover part of the gap.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization, the order of the training batches and the augmentation draws; the train/test split is the fixed CIFAR-10 split (there is no random split to vary), so the intervals do not cover other splits or datasets. The tuning seeds vary the same things on the fixed 45k/5k validation split.
- **Tuning.** Every arm has its own 12 independent tuning draws (random-search trials) with 3 tuning seeds, an equal budget per arm, at 15 epochs while the final runs use 30 (a shorter proxy, with the pruning schedule scaled to it); with 12 trials the tuned optimum is noisy.
- **Bit accounting.** The primary count uses an ideal entropy-coded position index, which favours pruning; a real format (CSR, a bitmask or run-length codes) costs more, so the verdict is conservative for the ternary arms; the pruned weights are assumed to be stored losslessly at 8 or 16 bits (no quantization error is applied), which also favours pruning; the ternary count has 1.585 bits per weight and ignores the per-matrix scale, a few bytes.
- **Pruning method.** One pruning method (iterative layer-wise magnitude pruning with a cubic schedule, same step count); structured pruning, global pruning, lottery-ticket rewinding or pruning from a longer pre-training are not tested and might do better.
- **Ternary scheme.** One scheme (absmean, first convolution and classifier in full precision); the 3.0-bit ternary arm is a wider network (1.376x), not a better quantizer.
- **Threshold.** The 0.5 pp margin is the queue's pre-set size; different margins give different verdicts and the point estimates with intervals are reported.
- **Scope.** One small CNN (0.36 million prunable weights), one dataset (CIFAR-10), one training length; no claim about large models, other datasets or other budgets.
- **Multiple comparisons.** Holm over the 2 confirmatory contrasts; the other comparisons are exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** Pruning was given 8 or 16 bits per kept weight, never fewer; a pruned network with 4-bit kept weights, a different sparsity allocation per layer, or longer fine-tuning might narrow the gap. The comparison with the dense and the wider ternary network is not compute-matched. The tuning proxy (15 epochs) compresses the pruning schedule. Sizes are analytic.

### 3.5 Findings registered
- **F-195 (positive):** at equal bits with the index cost counted, ternary beats 8-bit magnitude pruning by 1.33 pp (1.585 bits) and 1.45 pp (3.0 bits), Holm p <= 3e-7; 16-bit pruning is worse still.
- **F-196 (positive, exploratory):** the wider ternary network at 3.0 bits is 0.46 pp above the dense 16-bit network (not compute-matched), and the pruned networks are less robust to the hyperparameters.

## 4. Paper draft

**Abstract.** Pruning and quantization are both used to shrink networks, but the comparison is rarely made at the same stored size with the cost of the sparse index included. We compared an absmean-ternary CNN with iterative magnitude pruning at 1.585 and 3.0 bits per original weight on CIFAR-10, with the index cost counted in the form most favourable to pruning (entropy-coded positions) and kept weights stored at 8 or 16 bits, each arm tuned with 12 independent trials of 3 seeds and evaluated on 10 final seeds. The ternary network was better than 8-bit pruning by 1.33 pp [1.12, 1.55] at 1.585 bits and by 1.45 pp [1.25, 1.65] at 3.0 bits (Holm p <= 3e-7 against a 0.5 pp margin), and by 2.1 to 2.8 pp than 16-bit pruning. Scope is one small CNN, one dataset, one pruning method and no combination of pruning with low-bit kept weights.

**Discussion.** At the same stored size, training a ternary network from scratch gave better CIFAR-10 accuracy than pruning a dense network of the same architecture, even when the position index of the pruned network is assumed to be ideally entropy-coded and its kept weights are assumed to be stored losslessly at 8 bits. The advantage did not shrink between 1.585 and 3.0 bits. The pruned networks were also less robust to the hyperparameters. Pruning combined with lower-bit kept weights, other pruning methods, larger networks and other datasets are open.

**Conclusion.** The pre-registered claim (ternary beats 8-bit pruning by more than 0.5 pp at both budgets) is supported: +1.33 pp [+1.12, +1.55] and +1.45 pp [+1.25, +1.65].

## 5. Relevance score

Both dates: 2026-12-26. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a known comparison type in a combination the searches did not find, scored 2.5; E: 10 seeds, equal tuning, large effects confirmed at both budgets with Holm p <= 3e-7 and a favourable accounting for the baseline, but one small CNN, one dataset (anchor 5 needs 2+ datasets) and one pruning method, scored 3.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; a narrow hint for one small CNN with analytic sizes, scored 1.0; C: "active topic" = 3, but the searches returned papers from 2016, 2022 and 2023 on this question, scored 2.5). Hand computation: 0.25·2.5 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·2.0 = 0.625 + 0.750 + 0.450 + 0.125 + 0.150 + 0.200 = 2.300. ERS = **2.30** (N 2.5, E 3.0, R 3.0, T 1.25, A 1.0, C 2.0). Re-scored on 2026-12-27 (was 2.35): C timeliness 2.5 to 2.0.5, E 3.0, R 3.0, T 1.25, A 1.0, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-26 searches (snippet-level) found a large-model study of pruning against quantization that assumes no cost for the sparsity mask, a bit-count treatment of sparse storage for CIFAR-10 CNNs, and a binarization-with-few-full-precision-weights paper, but no equal-bit comparison of ternary training against iterative magnitude pruning with the index cost counted on a small CNN: a known comparison type in a combination the searches did not find. |
| E evidence | 3.0 | The confirmatory contrasts are confirmed at both budgets (1.33 and 1.45 pp over a 0.5 pp margin, Holm p <= 3e-7) with 10 seeds, equal tuning and equal steps, and pruning was given the favourable accounting; the evidence is limited to one small CNN, one dataset (anchor 5 needs 2+ datasets), one pruning method and kept weights at 8 or 16 bits only, and the tuning proxy is compressed for the pruned arms. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 7d37d572); one-command script; CIFAR-10 downloads from the standard source; 03:54:05 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN with analytic bit counts and no packed or sparse kernel; no application. |
| A applicability | 1.0 | A narrow practical hint for compressing a small CIFAR-10 CNN to 1.6 to 3 bits per weight (ternary from scratch rather than magnitude pruning), with analytic sizes only and no hardware measurement, one network and one dataset, so it is a hint for a design, not a validated rule. |
| C timeliness | 2.0 | Pruning against quantization is an active comparison, but the searches returned papers from 2016, 2022 and 2023 on this specific question and none from 2024 or later, so the specific topic shows less recent activity than the field. Re-scored on 2026-12-27 from 2.5 to 2.0: the searches returned papers from 2016, 2022 and 2023 and none from 2024 or later, which this score first called less recent activity than the field; against the rubric anchor (3 = active topic) that is 2.0. |

Search queries: "pruning versus quantization at equal memory budget small CNN CIFAR-10 sparse index overhead bits per weight comparison"; "ternary weight network versus iterative magnitude pruning same compressed size accuracy comparison".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| E000074 | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.30 |
| E000078 | 2.5 | 2.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.35 |
| E000082 | 2.5 | 2.0 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.30 |
| **E000083 (this)** | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 2.0 | 2.30 |

- WARN: R: sentence identical to E000061: "no clean-clone run and no third-party reproduction...."  [+3 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Kuzmin et al., Pruning vs Quantization: Which is Better? (arXiv:2307.02973).
2. Interspace Pruning: Using Adaptive Filter Representations to Improve Training of Sparse CNNs (arXiv:2203.07808).
3. Neural Network Compression using Binarization and Few Full-Precision Weights (arXiv:2306.08960).
4. Trained Ternary Quantization (arXiv:1612.01064).
5. E000007 (this repository), parent.
