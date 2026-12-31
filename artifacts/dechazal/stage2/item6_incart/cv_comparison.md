# Grouped CV over DS1: final model on DS2

## Mean ± std over seeds

Sample std (ddof=1) across the seeds listed; `—` with a single seed. `pr_auc` is on the full
test set; float and INT8 are separate rows.

| variant | calib_samples | model | threshold_from | n_seeds | seeds | pr_auc | test_f1 | fp | fn | se_V | se_S | pp_V | pp_S | S_as_V | V_as_S | f1_excl_202 | fp_excl_202 | fn_excl_202 | pr_auc_excl_202 | threshold | final_epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bn_folded+nsv+rr_norm+incart | 100 | float | int8_val | 5 | 42 43 44 45 46 | 0.879 ± 0.015 | 0.798 ± 0.030 | 801.2 ± 614.1 | 1176.4 ± 281.7 | 0.911 ± 0.086 | 0.272 ± 0.103 | 0.817 ± 0.141 | 0.524 ± 0.186 | 352.0 ± 247.8 | 96.2 ± 144.4 | 0.805 ± 0.025 | 685.4 ± 445.5 | 1169.4 ± 277.7 | 0.883 ± 0.015 | 0.440 ± 0.042 | 11.8 ± 4.4 |
| bn_folded+nsv+rr_norm+incart | 100 | float | float_val | 5 | 42 43 44 45 46 | 0.879 ± 0.015 | 0.786 ± 0.046 | 983.0 ± 1038.5 | 1177.8 ± 328.1 | 0.910 ± 0.086 | 0.269 ± 0.104 | 0.799 ± 0.178 | 0.525 ± 0.193 | 358.2 ± 253.8 | 96.2 ± 144.4 | 0.792 ± 0.038 | 857.8 ± 847.4 | 1170.8 ± 324.1 | 0.883 ± 0.015 | 0.440 ± 0.074 | 11.8 ± 4.4 |
| bn_folded+nsv+rr_norm+incart | 100 | int8 | int8_val | 5 | 42 43 44 45 46 | 0.878 ± 0.016 | 0.795 ± 0.030 | 809.8 ± 626.8 | 1196.0 ± 290.0 | 0.908 ± 0.089 | 0.266 ± 0.102 | 0.818 ± 0.142 | 0.513 ± 0.186 | 345.8 ± 241.4 | 103.6 ± 153.4 | 0.801 ± 0.026 | 691.6 ± 456.8 | 1189.2 ± 286.3 | 0.882 ± 0.015 | 0.440 ± 0.042 | 11.8 ± 4.4 |

## Per run

DS2, one row per run (seed in `seed`), final model trained on all 22 DS1 records for `final_epochs`
(median of the 5 folds' best epochs). `threshold_from`: `int8_val` is the threshold chosen on the
pooled out-of-fold INT8 scores (the deployed convention); `float_val` is the float model's own pooled-OOF
threshold. `val_f1` is the pooled-OOF F1 at the row's threshold. `r95_*`: the highest threshold reaching
>= 0.95 pooled-OOF recall, then DS2 precision / recall / FP there. Record 201 is never held out, so it
is not in the OOF pool.
`se_V` / `se_S`: AAMI sensitivity for V (V, E) and S (A, a, J, S). `pp_V` / `pp_S` (+P) are undefined
for a binary model (an abnormal prediction names neither class) and show `—`. For an N/S/V model
(`+nsv` in `variant`) a beat is called N unless 1 - P(N) > threshold, else the likelier of S and V;
Se and +P count that call, so an S beat called V is an S miss. `S_as_V` / `V_as_S` count those
mix-ups (`—` for binary). `pr_auc`, `test_*`, `tp`/`fp`/`fn` are N vs. abnormal for every model.
N/S/V models drop F and Q beats, like the binary ones.
`*_excl_202`: sensitivity check, DS2 without record 202 (same patient as DS1 record 201);
reported alongside the full-DS2 columns, not instead of them.
Per-fold OOF results and a diagnostic DS2 evaluation of each fold model are in each run's folds.json.

| run | variant | calib_samples | seed | final_epochs | model | threshold_from | threshold | val_f1 | test_precision | test_recall | test_f1 | tp | fp | fn | se_V | pp_V | se_S | pp_S | S_as_V | V_as_S | f1_excl_202 | fp_excl_202 | fn_excl_202 | pr_auc_excl_202 | pr_auc | roc_auc | r95_threshold | r95_test_precision | r95_test_recall | r95_fp | tflite_kb | min_int8_levels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bn_folded_seed42 | bn_folded+nsv+rr_norm+incart | 100 | 42 | 17 | float | int8_val | 0.500 | 0.835 | 0.943 | 0.742 | 0.831 | 3750 | 225 | 1305 | 0.934 | 0.933 | 0.334 | 0.816 | 120 | 10 | 0.829 | 223 | 1296 | 0.906 | 0.904 | 0.968 | 0.1983 | 0.685 | 0.875 | 2039 | — | — |
| bn_folded_seed43 | bn_folded+nsv+rr_norm+incart | 100 | 43 | 11 | float | int8_val | 0.450 | 0.850 | 0.845 | 0.790 | 0.817 | 3994 | 733 | 1061 | 0.978 | 0.785 | 0.146 | 0.376 | 573 | 4 | 0.824 | 622 | 1055 | 0.882 | 0.879 | 0.956 | 0.2219 | 0.358 | 0.921 | 8349 | — | — |
| bn_folded_seed44 | bn_folded+nsv+rr_norm+incart | 100 | 44 | 12 | float | int8_val | 0.400 | 0.817 | 0.868 | 0.692 | 0.770 | 3498 | 532 | 1557 | 0.761 | 0.959 | 0.355 | 0.442 | 50 | 346 | 0.768 | 530 | 1545 | 0.864 | 0.863 | 0.947 | 0.1197 | 0.540 | 0.884 | 3806 | — | — |
| bn_folded_seed45 | bn_folded+nsv+rr_norm+incart | 100 | 45 | 5 | float | int8_val | 0.450 | 0.833 | 0.852 | 0.771 | 0.809 | 3895 | 674 | 1160 | 0.934 | 0.801 | 0.173 | 0.388 | 546 | 25 | 0.811 | 626 | 1153 | 0.883 | 0.879 | 0.962 | 0.1530 | 0.334 | 0.957 | 9640 | — | — |
| bn_folded_seed46 | bn_folded+nsv+rr_norm+incart | 100 | 46 | 14 | float | int8_val | 0.400 | 0.822 | 0.698 | 0.842 | 0.763 | 4256 | 1842 | 799 | 0.946 | 0.607 | 0.350 | 0.596 | 471 | 96 | 0.790 | 1426 | 798 | 0.880 | 0.872 | 0.956 | 0.1021 | 0.280 | 0.946 | 12328 | — | — |
| bn_folded_seed42 | bn_folded+nsv+rr_norm+incart | 100 | 42 | 17 | float | float_val | 0.550 | 0.835 | 0.954 | 0.722 | 0.822 | 3651 | 176 | 1404 | 0.924 | 0.938 | 0.300 | 0.839 | 115 | 10 | 0.821 | 174 | 1395 | 0.906 | 0.904 | 0.968 | 0.1983 | 0.685 | 0.875 | 2039 | — | — |
| bn_folded_seed43 | bn_folded+nsv+rr_norm+incart | 100 | 43 | 11 | float | float_val | 0.450 | 0.850 | 0.845 | 0.790 | 0.817 | 3994 | 733 | 1061 | 0.978 | 0.785 | 0.146 | 0.376 | 573 | 4 | 0.824 | 622 | 1055 | 0.882 | 0.879 | 0.956 | 0.2219 | 0.358 | 0.921 | 8349 | — | — |
| bn_folded_seed44 | bn_folded+nsv+rr_norm+incart | 100 | 44 | 12 | float | float_val | 0.400 | 0.817 | 0.868 | 0.692 | 0.770 | 3498 | 532 | 1557 | 0.761 | 0.959 | 0.355 | 0.442 | 50 | 346 | 0.768 | 530 | 1545 | 0.864 | 0.863 | 0.947 | 0.1197 | 0.540 | 0.884 | 3806 | — | — |
| bn_folded_seed45 | bn_folded+nsv+rr_norm+incart | 100 | 45 | 5 | float | float_val | 0.450 | 0.833 | 0.852 | 0.771 | 0.809 | 3895 | 674 | 1160 | 0.934 | 0.801 | 0.173 | 0.388 | 546 | 25 | 0.811 | 626 | 1153 | 0.883 | 0.879 | 0.962 | 0.1530 | 0.334 | 0.957 | 9640 | — | — |
| bn_folded_seed46 | bn_folded+nsv+rr_norm+incart | 100 | 46 | 14 | float | float_val | 0.350 | 0.822 | 0.608 | 0.860 | 0.713 | 4348 | 2800 | 707 | 0.953 | 0.513 | 0.369 | 0.579 | 507 | 96 | 0.738 | 2337 | 706 | 0.880 | 0.872 | 0.956 | 0.1021 | 0.280 | 0.946 | 12328 | — | — |
| bn_folded_seed42 | bn_folded+nsv+rr_norm+incart | 100 | 42 | 17 | int8 | int8_val | 0.500 | 0.835 | 0.942 | 0.737 | 0.827 | 3727 | 231 | 1328 | 0.934 | 0.932 | 0.321 | 0.804 | 120 | 11 | 0.826 | 229 | 1319 | 0.905 | 0.903 | 0.969 | 0.1953 | 0.680 | 0.877 | 2084 | 208.17 | 240 |
| bn_folded_seed43 | bn_folded+nsv+rr_norm+incart | 100 | 43 | 11 | int8 | int8_val | 0.450 | 0.850 | 0.846 | 0.783 | 0.813 | 3960 | 723 | 1095 | 0.977 | 0.793 | 0.144 | 0.369 | 545 | 5 | 0.821 | 608 | 1089 | 0.881 | 0.877 | 0.956 | 0.2187 | 0.360 | 0.922 | 8300 | 208.17 | 244 |
| bn_folded_seed44 | bn_folded+nsv+rr_norm+incart | 100 | 44 | 12 | int8 | int8_val | 0.400 | 0.818 | 0.865 | 0.686 | 0.765 | 3470 | 541 | 1585 | 0.752 | 0.958 | 0.343 | 0.425 | 50 | 368 | 0.763 | 538 | 1574 | 0.862 | 0.860 | 0.947 | 0.1172 | 0.535 | 0.886 | 3893 | 208.17 | 202 |
| bn_folded_seed45 | bn_folded+nsv+rr_norm+incart | 100 | 45 | 5 | int8 | int8_val | 0.450 | 0.832 | 0.852 | 0.768 | 0.808 | 3883 | 677 | 1172 | 0.933 | 0.801 | 0.167 | 0.377 | 546 | 27 | 0.810 | 626 | 1165 | 0.882 | 0.877 | 0.962 | 0.1523 | 0.333 | 0.957 | 9680 | 208.17 | 253 |
| bn_folded_seed46 | bn_folded+nsv+rr_norm+incart | 100 | 46 | 14 | int8 | int8_val | 0.400 | 0.823 | 0.694 | 0.842 | 0.761 | 4255 | 1877 | 800 | 0.942 | 0.602 | 0.353 | 0.592 | 468 | 107 | 0.788 | 1457 | 799 | 0.879 | 0.871 | 0.956 | 0.1016 | 0.280 | 0.947 | 12316 | 208.17 | 236 |
