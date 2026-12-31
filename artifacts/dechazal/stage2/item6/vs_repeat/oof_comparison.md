# Pooled OOF per-class AUC

Runs: `repeat` = `artifacts/dechazal/stage2/item6_repeat/cv`, `incart` = `artifacts/dechazal/stage2/item6_incart/cv`. Reference: `repeat`.
Seeds 42 43 44 45 46; mean ± sample std (ddof=1) over seeds. Scores are
`abnormal_score`; S vs. N and V vs. N leave the other class out. DS2 is not used.

## Decision: gain over the reference

`exceeds_spread`: |gain| > the larger of the two runs' std over seeds. `separated`: every candidate
seed is on the gain's side of every reference seed. The INT8 rows decide; float rows are shown alongside.

| run | model | metric | reference | candidate | gain | spread | exceeds_spread | separated |
|---|---|---|---|---|---|---|---|---|
| incart | int8 | S_roc_auc | 0.890 ± 0.048 | 0.911 ± 0.031 | 0.021 | 0.048 | False | False |
| incart | int8 | S_pr_auc | 0.291 ± 0.103 | 0.255 ± 0.069 | -0.036 | 0.103 | False | False |
| incart | int8 | V_roc_auc | 0.988 ± 0.002 | 0.991 ± 0.002 | 0.003 | 0.002 | True | False |
| incart | int8 | V_pr_auc | 0.943 ± 0.010 | 0.946 ± 0.014 | 0.003 | 0.014 | False | False |
| incart | float | S_roc_auc | 0.891 ± 0.048 | 0.911 ± 0.032 | 0.021 | 0.048 | False | False |
| incart | float | S_pr_auc | 0.293 ± 0.105 | 0.257 ± 0.069 | -0.037 | 0.105 | False | False |
| incart | float | V_roc_auc | 0.988 ± 0.002 | 0.991 ± 0.002 | 0.003 | 0.002 | True | False |
| incart | float | V_pr_auc | 0.944 ± 0.009 | 0.947 ± 0.014 | 0.003 | 0.014 | False | False |

## Mean ± std over seeds

Decision metrics first; `threshold` onward are descriptive, at each run's pooled-OOF INT8 threshold.
`*_pS` / `*_pV`: S vs. N AUC on P(S), V vs. N AUC on P(V); `S_as_V` / `V_as_S`: S beats called V and
V beats called S (N unless 1 - P(N) > threshold, else the likelier of S and V). N/S/V runs only (`—`
for binary); descriptive, never decisive.

| run | model | S_roc_auc | S_pr_auc | V_roc_auc | V_pr_auc | threshold | S_recall | V_recall | N_fp_rate | S_median_score | S_roc_auc_pS | S_pr_auc_pS | V_roc_auc_pV | V_pr_auc_pV | S_as_V | V_as_S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| repeat | int8 | 0.890 ± 0.048 | 0.291 ± 0.103 | 0.988 ± 0.002 | 0.943 ± 0.010 | 0.610 ± 0.065 | 0.388 ± 0.149 | 0.891 ± 0.010 | 0.013 ± 0.003 | 0.445 ± 0.140 | 0.856 ± 0.052 | 0.371 ± 0.119 | 0.986 ± 0.001 | 0.928 ± 0.007 | 125.800 ± 65.595 | 235.400 ± 75.765 |
| repeat | float | 0.891 ± 0.048 | 0.293 ± 0.105 | 0.988 ± 0.002 | 0.944 ± 0.009 | 0.610 ± 0.065 | 0.390 ± 0.152 | 0.891 ± 0.010 | 0.013 ± 0.003 | 0.446 ± 0.140 | 0.856 ± 0.052 | 0.374 ± 0.120 | 0.986 ± 0.001 | 0.929 ± 0.006 | 125.800 ± 65.545 | 230.200 ± 73.785 |
| incart | int8 | 0.911 ± 0.031 | 0.255 ± 0.069 | 0.991 ± 0.002 | 0.946 ± 0.014 | 0.440 ± 0.042 | 0.520 ± 0.053 | 0.922 ± 0.005 | 0.019 ± 0.003 | 0.455 ± 0.069 | 0.902 ± 0.013 | 0.434 ± 0.045 | 0.990 ± 0.002 | 0.939 ± 0.010 | 155.600 ± 22.188 | 310.600 ± 103.399 |
| incart | float | 0.911 ± 0.032 | 0.257 ± 0.069 | 0.991 ± 0.002 | 0.947 ± 0.014 | 0.440 ± 0.042 | 0.521 ± 0.052 | 0.922 ± 0.006 | 0.019 ± 0.003 | 0.456 ± 0.072 | 0.902 ± 0.013 | 0.438 ± 0.045 | 0.990 ± 0.002 | 0.940 ± 0.010 | 157.600 ± 23.426 | 302.000 ± 104.374 |

## INT8 minus float, decision metrics

Per run, over seeds: mean ± std of (INT8 − float) and the largest |gap| of any seed.

| run | metric | int8_minus_float | max_abs_gap |
|---|---|---|---|
| repeat | S_roc_auc | -0.000 ± 0.001 | 0.001 |
| repeat | S_pr_auc | -0.003 ± 0.003 | 0.008 |
| repeat | V_roc_auc | -0.000 ± 0.000 | 0.000 |
| repeat | V_pr_auc | -0.001 ± 0.000 | 0.001 |
| incart | S_roc_auc | -0.000 ± 0.001 | 0.002 |
| incart | S_pr_auc | -0.002 ± 0.001 | 0.003 |
| incart | V_roc_auc | 0.000 ± 0.000 | 0.000 |
| incart | V_pr_auc | -0.001 ± 0.000 | 0.001 |

## Operating points at fixed abnormal recall, INT8 (descriptive)

Per run and target recall (`target_recall`: 0.90, 0.95): the highest threshold at which pooled-OOF
abnormal recall (S and V beats with abnormal_score > threshold) reaches the target recall. `abnormal_recall`
is the recall achieved; INT8 score ties can push it above the target recall.
`precision`, `TP` and `FP` are for abnormal vs. N over every OOF beat (uncapped).
`Se_*_flagged` (every run): the class's beats flagged abnormal. `Se_*_call` / `pP_*_call` (N/S/V runs
only, `—` for binary): Se and +P under the call rule, so an S beat called V is an S miss and counts
against +P_V. Float values are in `oof_comparison_operating_points.csv`.

| run | target_recall | threshold | abnormal_recall | precision | TP | FP | Se_S_flagged | Se_V_flagged | Se_S_call | Se_V_call | pP_S_call | pP_V_call |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| repeat | 0.900 | 0.284 ± 0.092 | 0.900 ± 0.000 | 0.596 ± 0.156 | 3965.400 ± 1.342 | 3072.400 ± 1861.875 | 0.651 ± 0.065 | 0.957 ± 0.015 | 0.422 ± 0.080 | 0.868 ± 0.033 | 0.216 ± 0.088 | 0.629 ± 0.157 |
| repeat | 0.950 | 0.146 ± 0.067 | 0.951 ± 0.001 | 0.362 ± 0.160 | 4190.000 ± 3.742 | 9190.200 ± 5288.638 | 0.819 ± 0.051 | 0.981 ± 0.012 | 0.583 ± 0.081 | 0.880 ± 0.026 | 0.127 ± 0.082 | 0.415 ± 0.145 |
| incart | 0.900 | 0.283 ± 0.063 | 0.901 ± 0.001 | 0.701 ± 0.042 | 3967.400 ± 3.209 | 1708.600 ± 355.072 | 0.667 ± 0.023 | 0.954 ± 0.006 | 0.447 ± 0.050 | 0.864 ± 0.031 | 0.309 ± 0.111 | 0.727 ± 0.109 |
| incart | 0.950 | 0.157 ± 0.050 | 0.951 ± 0.000 | 0.402 ± 0.102 | 4189.400 ± 2.191 | 6813.400 ± 2852.883 | 0.802 ± 0.032 | 0.985 ± 0.007 | 0.567 ± 0.074 | 0.894 ± 0.033 | 0.182 ± 0.053 | 0.423 ± 0.135 |

## Per seed

| run | seed | model | n_beats | threshold | S_roc_auc | S_pr_auc | S_recall | V_roc_auc | V_pr_auc | V_recall | N_fp_rate | S_median_score | S_roc_auc_pS | S_pr_auc_pS | V_roc_auc_pV | V_pr_auc_pV | S_as_V | V_as_S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| repeat | 42 | int8 | 48585 | 0.6500 | 0.8228 | 0.2168 | 0.2613 | 0.9886 | 0.9390 | 0.8796 | 0.0128 | 0.2734 | 0.8255 | 0.2608 | 0.9847 | 0.9185 | 98 | 246 |
| repeat | 42 | float | 48585 | 0.6500 | 0.8233 | 0.2202 | 0.2626 | 0.9887 | 0.9400 | 0.8796 | 0.0129 | 0.2754 | 0.8257 | 0.2653 | 0.9847 | 0.9200 | 98 | 242 |
| repeat | 43 | int8 | 48585 | 0.5500 | 0.9460 | 0.4250 | 0.6135 | 0.9912 | 0.9518 | 0.8983 | 0.0113 | 0.6211 | 0.8838 | 0.4257 | 0.9859 | 0.9275 | 189 | 363 |
| repeat | 43 | float | 48585 | 0.5500 | 0.9468 | 0.4325 | 0.6209 | 0.9911 | 0.9524 | 0.8972 | 0.0111 | 0.6220 | 0.8843 | 0.4337 | 0.9858 | 0.9280 | 190 | 354 |
| repeat | 44 | int8 | 48585 | 0.7000 | 0.8774 | 0.1989 | 0.3656 | 0.9860 | 0.9288 | 0.8894 | 0.0158 | 0.5078 | 0.7819 | 0.2490 | 0.9863 | 0.9337 | 203 | 197 |
| repeat | 44 | float | 48585 | 0.7000 | 0.8770 | 0.2003 | 0.3656 | 0.9861 | 0.9296 | 0.8888 | 0.0159 | 0.5073 | 0.7805 | 0.2498 | 0.9863 | 0.9342 | 202 | 190 |
| repeat | 45 | int8 | 48585 | 0.6000 | 0.8798 | 0.2348 | 0.2540 | 0.9897 | 0.9514 | 0.8833 | 0.0080 | 0.3359 | 0.8771 | 0.3835 | 0.9870 | 0.9348 | 61 | 178 |
| repeat | 45 | float | 48585 | 0.6000 | 0.8790 | 0.2363 | 0.2540 | 0.9898 | 0.9521 | 0.8835 | 0.0079 | 0.3358 | 0.8769 | 0.3847 | 0.9871 | 0.9358 | 61 | 174 |
| repeat | 46 | int8 | 48585 | 0.5500 | 0.9264 | 0.3778 | 0.4466 | 0.9854 | 0.9436 | 0.9050 | 0.0158 | 0.4883 | 0.9118 | 0.5349 | 0.9862 | 0.9272 | 78 | 193 |
| repeat | 46 | float | 48585 | 0.5500 | 0.9269 | 0.3774 | 0.4466 | 0.9853 | 0.9439 | 0.9047 | 0.0159 | 0.4897 | 0.9117 | 0.5381 | 0.9863 | 0.9281 | 78 | 191 |
| incart | 42 | int8 | 48585 | 0.5000 | 0.9297 | 0.2603 | 0.5387 | 0.9922 | 0.9502 | 0.9231 | 0.0189 | 0.5430 | 0.9004 | 0.3818 | 0.9924 | 0.9504 | 162 | 445 |
| incart | 42 | float | 48585 | 0.5000 | 0.9299 | 0.2635 | 0.5362 | 0.9922 | 0.9510 | 0.9245 | 0.0189 | 0.5491 | 0.9003 | 0.3862 | 0.9925 | 0.9513 | 161 | 442 |
| incart | 43 | int8 | 48585 | 0.4500 | 0.9437 | 0.3679 | 0.5804 | 0.9928 | 0.9577 | 0.9189 | 0.0158 | 0.5000 | 0.8974 | 0.4002 | 0.9870 | 0.9412 | 174 | 343 |
| incart | 43 | float | 48585 | 0.4500 | 0.9443 | 0.3679 | 0.5828 | 0.9928 | 0.9582 | 0.9195 | 0.0158 | 0.4984 | 0.8970 | 0.4047 | 0.9869 | 0.9416 | 177 | 324 |
| incart | 44 | int8 | 48585 | 0.4000 | 0.8856 | 0.1818 | 0.5497 | 0.9879 | 0.9216 | 0.9223 | 0.0233 | 0.4453 | 0.8897 | 0.4375 | 0.9895 | 0.9254 | 161 | 347 |
| incart | 44 | float | 48585 | 0.4000 | 0.8859 | 0.1829 | 0.5509 | 0.9880 | 0.9226 | 0.9217 | 0.0234 | 0.4516 | 0.8907 | 0.4428 | 0.9894 | 0.9259 | 167 | 340 |
| incart | 45 | int8 | 48585 | 0.4500 | 0.9256 | 0.2297 | 0.4564 | 0.9908 | 0.9486 | 0.9147 | 0.0164 | 0.4180 | 0.9243 | 0.4977 | 0.9905 | 0.9437 | 117 | 238 |
| incart | 45 | float | 48585 | 0.4500 | 0.9270 | 0.2329 | 0.4638 | 0.9907 | 0.9492 | 0.9147 | 0.0164 | 0.4178 | 0.9235 | 0.5029 | 0.9905 | 0.9447 | 117 | 234 |
| incart | 46 | int8 | 48585 | 0.4000 | 0.8711 | 0.2337 | 0.4724 | 0.9922 | 0.9520 | 0.9295 | 0.0208 | 0.3672 | 0.8989 | 0.4520 | 0.9910 | 0.9336 | 164 | 180 |
| incart | 46 | float | 48585 | 0.4000 | 0.8696 | 0.2360 | 0.4712 | 0.9922 | 0.9526 | 0.9295 | 0.0210 | 0.3629 | 0.8985 | 0.4520 | 0.9909 | 0.9345 | 166 | 170 |

## Per record: S vs. N ROC-AUC, INT8 (records with >= 20 S beats)

| record_id | incart s42 | incart s43 | incart s44 | incart s45 | incart s46 | repeat s42 | repeat s43 | repeat s44 | repeat s45 | repeat s46 |
|---|---|---|---|---|---|---|---|---|---|---|
| 118 | 0.999 | 0.998 | 0.991 | 1.000 | 1.000 | 0.998 | 0.997 | 1.000 | 0.999 | 1.000 |
| 124 | 0.673 | 0.467 | 0.579 | 0.597 | 0.609 | 0.187 | 0.397 | 0.294 | 0.498 | 0.380 |
| 207 | 0.998 | 0.995 | 0.997 | 0.997 | 0.961 | 0.993 | 0.995 | 0.995 | 0.995 | 0.989 |
| 209 | 0.939 | 0.976 | 0.967 | 0.976 | 0.973 | 0.987 | 0.996 | 0.882 | 0.945 | 0.982 |
| 220 | 1.000 | 0.994 | 0.994 | 0.992 | 0.990 | 1.000 | 0.994 | 0.987 | 0.985 | 0.990 |
| 223 | 0.998 | 0.997 | 0.995 | 0.990 | 0.995 | 0.989 | 0.983 | 0.998 | 0.990 | 0.994 |
