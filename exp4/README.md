# Experiment 4: Cost Threshold vs. No-Filter Baseline

**Author:** Niki (`nikiazahra`)  
**Dataset:** Ling-Spam (`Lemm_Stop` version, 10-fold cross-validation)

## Overview
Evaluates the Multinomial Naive Bayes anti-spam filter against a zero-effort **No-Filter Baseline** ($TP = 0, FP = 0$) across cost thresholds $\lambda \in \{1, 9, 99\}$ and vocabulary sizes $N \in \{50, 100, 500, 1000, 5000, \text{All}\}$.

## Key Findings
- **$\lambda = 1$ & $\lambda = 9$:** The classifier outperforms the No-Filter baseline across all vocabulary sizes ($TCR_1 = 9.08$, $TCR_9 = 1.38$ on full vocabulary).
- **$\lambda = 99$:** All tested configurations fail ($TCR_{99} \in [0.11, 0.23] \le 1.0$) despite deceptively high weighted accuracies ($98.21\%\text{–}99.11\%$), demonstrating why $W_{acc}$ alone masks net-harmful spam filters under severe false-positive penalties.

## Files
- `exp4.ipynb`: Google Colab notebook containing the 10-fold evaluation script, baseline comparisons, and visualization code.
- `exp4_baseline_comparison.png`: Side-by-side comparison of $W_{acc}$ and $TCR_\lambda$ against the No-Filter baseline.
