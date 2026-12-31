# Final-model procedure: decision and checks

DS1 only, INT8 models. Rules: diagnosis.md, "Final-model procedure design". Code: `scripts/final_checks.py`.

**Chosen arm: None. Its final models pass: False.**

## Decision

| check | change | spread | passed |
|---|---|---|---|
| cosine lowers the log loss | -0.721 | 0.087 | False |
| constant: S_pr_auc floor | -0.139 | 0.057 | False |
| constant: V_pr_auc floor | -0.052 | 0.033 | False |
| cosine: S_pr_auc floor | -0.133 | 0.057 | False |
| cosine: V_pr_auc floor | -0.032 | 0.019 | False |

## Final models

| arm | seed | unused_normal_rate | train_accuracy | passed |
|---|---|---|---|---|
| constant | 42 | 0.0025 | 0.9673 | True |
| constant | 43 | 0.0055 | 0.9669 | True |
| constant | 44 | 0.0010 | 0.9684 | True |
| constant | 45 | 0.0004 | 0.9525 | True |
| constant | 46 | 0.0053 | 0.9509 | True |
| cosine | 42 | 0.0010 | 0.9842 | True |
| cosine | 43 | 0.0007 | 0.9856 | True |
| cosine | 44 | 0.0009 | 0.9841 | True |
| cosine | 45 | 0.0015 | 0.9816 | True |
| cosine | 46 | 0.0009 | 0.9852 | True |

## Pooled OOF, mean and std over seeds

| metric | item1 | constant | cosine |
|---|---|---|---|
| log_loss_mean | -4.338 | -3.814 | -3.094 |
| log_loss_std | 0.116 | 0.087 | 0.074 |
| S_pr_auc_mean | 0.284 | 0.145 | 0.151 |
| S_pr_auc_std | 0.057 | 0.052 | 0.028 |
| V_pr_auc_mean | 0.931 | 0.879 | 0.899 |
| V_pr_auc_std | 0.019 | 0.033 | 0.011 |
| threshold_mean | 0.520 | 0.720 | 0.840 |
| threshold_std | 0.120 | 0.097 | 0.022 |
| f1_mean | 0.836 | 0.776 | 0.794 |
| f1_std | 0.015 | 0.026 | 0.012 |
| crossfit_f1_mean | 0.811 | 0.733 | 0.765 |
| crossfit_f1_std | 0.044 | 0.076 | 0.017 |
| S_recall_mean | 0.455 | 0.299 | 0.284 |
| S_recall_std | 0.038 | 0.085 | 0.046 |
| V_recall_mean | 0.903 | 0.865 | 0.861 |
| V_recall_std | 0.023 | 0.014 | 0.023 |
| N_fp_rate_mean | 0.014 | 0.020 | 0.014 |
| N_fp_rate_std | 0.003 | 0.004 | 0.005 |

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
| cosine | 42 | -3.023 | 0.178 | 0.890 | 0.850 | 0.793 | 0.754 | 0.307 | 0.841 | 0.013 |
| cosine | 43 | -3.182 | 0.140 | 0.910 | 0.850 | 0.782 | 0.761 | 0.217 | 0.852 | 0.014 |
| cosine | 44 | -3.157 | 0.143 | 0.888 | 0.850 | 0.808 | 0.783 | 0.302 | 0.850 | 0.010 |
| cosine | 45 | -3.086 | 0.116 | 0.895 | 0.800 | 0.783 | 0.745 | 0.334 | 0.901 | 0.023 |
| cosine | 46 | -3.022 | 0.180 | 0.910 | 0.850 | 0.804 | 0.783 | 0.259 | 0.860 | 0.011 |
