# Final-model procedure 2: decision and checks

DS1 only, INT8 models. Rules: diagnosis.md, "Final-model procedure 2 design". Code: `scripts/final_checks2.py`.

**Chosen: separate. All final models pass, with a procedure chosen: True.**

## Decision

| check | change | spread | passed |
|---|---|---|---|
| S PR-AUC gain above the spread | 0.060 | 0.055 | True |
| V PR-AUC drop within the spread | 0.020 | 0.033 | True |

## Where the change comes from (seed-paired differences)

| metric | effect | mean | std |
|---|---|---|---|
| S_pr_auc | choosing the epoch | 0.056 | 0.128 |
| S_pr_auc | fewer patients | 0.004 | 0.078 |
| S_pr_auc | both | 0.060 | 0.090 |
| V_pr_auc | choosing the epoch | 0.005 | 0.037 |
| V_pr_auc | fewer patients | 0.016 | 0.026 |
| V_pr_auc | both | 0.020 | 0.054 |
| log_loss | choosing the epoch | -0.412 | 0.439 |
| log_loss | fewer patients | 0.361 | 0.247 |
| log_loss | both | -0.051 | 0.250 |
| f1 | choosing the epoch | 0.024 | 0.059 |
| f1 | fewer patients | -0.001 | 0.018 |
| f1 | both | 0.024 | 0.055 |
| crossfit_f1 | choosing the epoch | 0.056 | 0.137 |
| crossfit_f1 | fewer patients | -0.029 | 0.026 |
| crossfit_f1 | both | 0.028 | 0.124 |

## Final models

| arm | seed | unused_normal_rate | train_accuracy | passed | stop_normal_rate |
|---|---|---|---|---|---|
| separate | 42 | 0.0025 | 0.9773 | True | 0.0000 |
| separate | 43 | 0.0038 | 0.9664 | True | 0.0000 |
| separate | 44 | 0.0029 | 0.9631 | True | 0.0006 |
| separate | 45 | 0.0069 | 0.9828 | True | 0.0009 |
| separate | 46 | 0.0053 | 0.9333 | True | 0.0001 |

## Chosen epochs

| seed | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | final |
|---|---|---|---|---|---|---|
| 42 | 20 | 3 | 21 | 9 | 12 | 19 |
| 43 | 15 | 30 | 45 | 20 | 8 | 15 |
| 44 | 26 | 24 | 29 | 16 | 2 | 8 |
| 45 | 37 | 27 | 70 | 5 | 19 | 18 |
| 46 | 32 | 13 | 16 | 32 | 19 | 15 |

## Pooled OOF, mean and std over seeds

| metric | item1 | constant | separate | separate17 |
|---|---|---|---|---|
| log_loss_mean | -4.338 | -3.814 | -3.865 | -3.453 |
| log_loss_std | 0.116 | 0.087 | 0.235 | 0.278 |
| S_pr_auc_mean | 0.284 | 0.145 | 0.205 | 0.149 |
| S_pr_auc_std | 0.057 | 0.052 | 0.055 | 0.076 |
| V_pr_auc_mean | 0.931 | 0.879 | 0.900 | 0.895 |
| V_pr_auc_std | 0.019 | 0.033 | 0.025 | 0.014 |
| threshold_mean | 0.520 | 0.720 | 0.680 | 0.810 |
| threshold_std | 0.120 | 0.097 | 0.076 | 0.102 |
| f1_mean | 0.836 | 0.776 | 0.799 | 0.775 |
| f1_std | 0.015 | 0.026 | 0.036 | 0.025 |
| crossfit_f1_mean | 0.811 | 0.733 | 0.760 | 0.704 |
| crossfit_f1_std | 0.044 | 0.076 | 0.076 | 0.082 |
| S_recall_mean | 0.455 | 0.299 | 0.356 | 0.256 |
| S_recall_std | 0.038 | 0.085 | 0.055 | 0.150 |
| V_recall_mean | 0.903 | 0.865 | 0.855 | 0.834 |
| V_recall_std | 0.023 | 0.014 | 0.029 | 0.056 |
| N_fp_rate_mean | 0.014 | 0.020 | 0.014 | 0.015 |
| N_fp_rate_std | 0.003 | 0.004 | 0.004 | 0.007 |

## Pooled OOF, per seed

| arm | seed | log_loss | S_pr_auc | V_pr_auc | threshold | f1 | crossfit_f1 | S_recall | V_recall | N_fp_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| item1 | 42 | -4.313 | 0.318 | 0.924 | 0.450 | 0.833 | 0.833 | 0.503 | 0.916 | 0.017 |
| item1 | 43 | -4.386 | 0.345 | 0.953 | 0.450 | 0.860 | 0.860 | 0.454 | 0.909 | 0.009 |
| item1 | 44 | -4.286 | 0.253 | 0.908 | 0.650 | 0.823 | 0.748 | 0.461 | 0.862 | 0.013 |
| item1 | 45 | -4.200 | 0.201 | 0.923 | 0.650 | 0.823 | 0.784 | 0.396 | 0.905 | 0.016 |
| item1 | 46 | -4.508 | 0.303 | 0.947 | 0.400 | 0.842 | 0.830 | 0.459 | 0.921 | 0.015 |
| constant | 42 | -3.805 | 0.228 | 0.880 | 0.650 | 0.788 | 0.780 | 0.363 | 0.869 | 0.019 |
| constant | 43 | -3.943 | 0.136 | 0.914 | 0.650 | 0.783 | 0.740 | 0.296 | 0.849 | 0.016 |
| constant | 44 | -3.755 | 0.128 | 0.841 | 0.800 | 0.781 | 0.764 | 0.319 | 0.865 | 0.019 |
| constant | 45 | -3.849 | 0.085 | 0.851 | 0.850 | 0.730 | 0.601 | 0.157 | 0.856 | 0.026 |
| constant | 46 | -3.720 | 0.148 | 0.910 | 0.650 | 0.797 | 0.780 | 0.362 | 0.886 | 0.019 |
| separate | 42 | -3.531 | 0.199 | 0.867 | 0.700 | 0.750 | 0.630 | 0.362 | 0.816 | 0.022 |
| separate | 43 | -3.880 | 0.128 | 0.893 | 0.750 | 0.776 | 0.757 | 0.267 | 0.838 | 0.016 |
| separate | 44 | -4.160 | 0.234 | 0.920 | 0.600 | 0.829 | 0.813 | 0.383 | 0.881 | 0.011 |
| separate | 45 | -3.978 | 0.276 | 0.931 | 0.600 | 0.834 | 0.799 | 0.415 | 0.883 | 0.011 |
| separate | 46 | -3.775 | 0.188 | 0.889 | 0.750 | 0.809 | 0.802 | 0.351 | 0.857 | 0.012 |
| separate17 | 42 | -3.813 | 0.141 | 0.908 | 0.700 | 0.798 | 0.779 | 0.436 | 0.908 | 0.024 |
| separate17 | 43 | -3.469 | 0.230 | 0.912 | 0.700 | 0.799 | 0.716 | 0.391 | 0.867 | 0.017 |
| separate17 | 44 | -3.285 | 0.082 | 0.881 | 0.850 | 0.765 | 0.748 | 0.152 | 0.822 | 0.013 |
| separate17 | 45 | -3.603 | 0.068 | 0.884 | 0.900 | 0.740 | 0.567 | 0.093 | 0.814 | 0.016 |
| separate17 | 46 | -3.096 | 0.223 | 0.890 | 0.900 | 0.773 | 0.709 | 0.210 | 0.759 | 0.004 |
