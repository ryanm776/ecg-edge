# Grouped CV over DS1: final model on DS2

## Mean ± std over seeds

Sample std (ddof=1) across the seeds listed; `—` with a single seed. `pr_auc` is on the full
test set; float and INT8 are separate rows.

| variant | calib_samples | model | threshold_from | n_seeds | seeds | pr_auc | test_f1 | fp | fn | se_V | se_S | pp_V | pp_S | S_as_V | V_as_S | f1_excl_202 | fp_excl_202 | fn_excl_202 | pr_auc_excl_202 | threshold | final_epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bn_folded+nsv+rr_norm+repeat | 100 | float | int8_val | 5 | 42 43 44 45 46 | 0.868 ± 0.026 | 0.810 ± 0.026 | 699.8 ± 82.9 | 1137.2 ± 230.9 | 0.884 ± 0.059 | 0.339 ± 0.190 | 0.865 ± 0.102 | 0.469 ± 0.104 | 258.8 ± 283.2 | 188.6 ± 191.4 | 0.813 ± 0.027 | 647.4 ± 37.5 | 1121.6 ± 228.3 | 0.871 ± 0.025 | 0.610 ± 0.065 | 12.8 ± 3.3 |
| bn_folded+nsv+rr_norm+repeat | 100 | float | float_val | 5 | 42 43 44 45 46 | 0.868 ± 0.026 | 0.808 ± 0.025 | 766.8 ± 230.2 | 1104.2 ± 277.0 | 0.887 ± 0.058 | 0.343 ± 0.187 | 0.857 ± 0.117 | 0.462 ± 0.115 | 275.8 ± 317.3 | 189.6 ± 192.1 | 0.813 ± 0.027 | 694.8 ± 142.0 | 1089.0 ± 272.4 | 0.871 ± 0.025 | 0.590 ± 0.065 | 12.8 ± 3.3 |
| bn_folded+nsv+rr_norm+repeat | 100 | int8 | int8_val | 5 | 42 43 44 45 46 | 0.866 ± 0.026 | 0.808 ± 0.026 | 691.2 ± 84.8 | 1153.2 ± 232.7 | 0.881 ± 0.059 | 0.338 ± 0.190 | 0.867 ± 0.101 | 0.467 ± 0.104 | 249.2 ± 271.7 | 195.0 ± 195.5 | 0.812 ± 0.028 | 640.6 ± 40.6 | 1137.2 ± 230.4 | 0.869 ± 0.026 | 0.610 ± 0.065 | 12.8 ± 3.3 |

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
| bn_folded_seed42 | bn_folded+nsv+rr_norm+repeat | 100 | 42 | 13 | float | int8_val | 0.650 | 0.808 | 0.831 | 0.818 | 0.825 | 4136 | 841 | 919 | 0.863 | 0.705 | 0.193 | 0.342 | 707 | 297 | 0.833 | 711 | 916 | 0.889 | 0.886 | 0.961 | 0.0875 | 0.235 | 0.963 | 15867 | — | — |
| bn_folded_seed43 | bn_folded+nsv+rr_norm+repeat | 100 | 43 | 10 | float | int8_val | 0.550 | 0.865 | 0.846 | 0.722 | 0.779 | 3650 | 664 | 1405 | 0.949 | 0.894 | 0.221 | 0.453 | 127 | 61 | 0.780 | 646 | 1384 | 0.838 | 0.835 | 0.937 | 0.2427 | 0.541 | 0.843 | 3615 | — | — |
| bn_folded_seed44 | bn_folded+nsv+rr_norm+repeat | 100 | 44 | 15 | float | int8_val | 0.700 | 0.812 | 0.845 | 0.734 | 0.786 | 3709 | 678 | 1346 | 0.920 | 0.831 | 0.193 | 0.430 | 368 | 27 | 0.789 | 617 | 1337 | 0.849 | 0.844 | 0.943 | 0.1256 | 0.337 | 0.918 | 9120 | — | — |
| bn_folded_seed45 | bn_folded+nsv+rr_norm+repeat | 100 | 45 | 9 | float | int8_val | 0.600 | 0.831 | 0.864 | 0.782 | 0.821 | 3955 | 624 | 1100 | 0.895 | 0.935 | 0.511 | 0.626 | 53 | 84 | 0.822 | 623 | 1069 | 0.886 | 0.884 | 0.969 | 0.0908 | 0.260 | 0.970 | 13952 | — | — |
| bn_folded_seed46 | bn_folded+nsv+rr_norm+repeat | 100 | 46 | 17 | float | int8_val | 0.550 | 0.828 | 0.857 | 0.819 | 0.837 | 4139 | 692 | 916 | 0.796 | 0.959 | 0.580 | 0.493 | 39 | 474 | 0.841 | 640 | 902 | 0.892 | 0.889 | 0.956 | 0.1916 | 0.498 | 0.917 | 4667 | — | — |
| bn_folded_seed42 | bn_folded+nsv+rr_norm+repeat | 100 | 42 | 13 | float | float_val | 0.550 | 0.808 | 0.785 | 0.851 | 0.817 | 4301 | 1176 | 754 | 0.877 | 0.667 | 0.209 | 0.308 | 792 | 302 | 0.833 | 948 | 753 | 0.889 | 0.886 | 0.961 | 0.0875 | 0.235 | 0.963 | 15867 | — | — |
| bn_folded_seed43 | bn_folded+nsv+rr_norm+repeat | 100 | 43 | 10 | float | float_val | 0.550 | 0.865 | 0.846 | 0.722 | 0.779 | 3650 | 664 | 1405 | 0.949 | 0.894 | 0.221 | 0.453 | 127 | 61 | 0.780 | 646 | 1384 | 0.838 | 0.835 | 0.937 | 0.2427 | 0.541 | 0.843 | 3615 | — | — |
| bn_folded_seed44 | bn_folded+nsv+rr_norm+repeat | 100 | 44 | 15 | float | float_val | 0.700 | 0.812 | 0.845 | 0.734 | 0.786 | 3709 | 678 | 1346 | 0.920 | 0.831 | 0.193 | 0.430 | 368 | 27 | 0.789 | 617 | 1337 | 0.849 | 0.844 | 0.943 | 0.1256 | 0.337 | 0.918 | 9120 | — | — |
| bn_folded_seed45 | bn_folded+nsv+rr_norm+repeat | 100 | 45 | 9 | float | float_val | 0.600 | 0.831 | 0.864 | 0.782 | 0.821 | 3955 | 624 | 1100 | 0.895 | 0.935 | 0.511 | 0.626 | 53 | 84 | 0.822 | 623 | 1069 | 0.886 | 0.884 | 0.969 | 0.0908 | 0.260 | 0.970 | 13952 | — | — |
| bn_folded_seed46 | bn_folded+nsv+rr_norm+repeat | 100 | 46 | 17 | float | float_val | 0.550 | 0.828 | 0.857 | 0.819 | 0.837 | 4139 | 692 | 916 | 0.796 | 0.959 | 0.580 | 0.493 | 39 | 474 | 0.841 | 640 | 902 | 0.892 | 0.889 | 0.956 | 0.1916 | 0.498 | 0.917 | 4667 | — | — |
| bn_folded_seed42 | bn_folded+nsv+rr_norm+repeat | 100 | 42 | 13 | int8 | int8_val | 0.650 | 0.808 | 0.831 | 0.813 | 0.822 | 4110 | 837 | 945 | 0.855 | 0.709 | 0.200 | 0.344 | 675 | 315 | 0.830 | 707 | 942 | 0.887 | 0.883 | 0.960 | 0.0859 | 0.237 | 0.963 | 15695 | 208.17 | 237 |
| bn_folded_seed43 | bn_folded+nsv+rr_norm+repeat | 100 | 43 | 10 | int8 | int8_val | 0.550 | 0.863 | 0.846 | 0.722 | 0.779 | 3648 | 663 | 1407 | 0.947 | 0.896 | 0.223 | 0.452 | 120 | 69 | 0.780 | 645 | 1386 | 0.836 | 0.833 | 0.937 | 0.2422 | 0.548 | 0.841 | 3503 | 208.17 | 251 |
| bn_folded_seed44 | bn_folded+nsv+rr_norm+repeat | 100 | 44 | 15 | int8 | int8_val | 0.700 | 0.812 | 0.849 | 0.726 | 0.783 | 3671 | 655 | 1384 | 0.918 | 0.832 | 0.179 | 0.423 | 363 | 26 | 0.785 | 601 | 1374 | 0.847 | 0.842 | 0.943 | 0.1250 | 0.337 | 0.917 | 9113 | 208.17 | 204 |
| bn_folded_seed45 | bn_folded+nsv+rr_norm+repeat | 100 | 45 | 9 | int8 | int8_val | 0.600 | 0.830 | 0.865 | 0.781 | 0.821 | 3947 | 618 | 1108 | 0.893 | 0.937 | 0.511 | 0.627 | 51 | 84 | 0.822 | 618 | 1076 | 0.884 | 0.882 | 0.968 | 0.0898 | 0.262 | 0.970 | 13843 | 208.17 | 187 |
| bn_folded_seed46 | bn_folded+nsv+rr_norm+repeat | 100 | 46 | 17 | int8 | int8_val | 0.550 | 0.829 | 0.858 | 0.818 | 0.837 | 4133 | 683 | 922 | 0.794 | 0.960 | 0.577 | 0.492 | 37 | 481 | 0.841 | 632 | 908 | 0.891 | 0.888 | 0.957 | 0.1875 | 0.495 | 0.918 | 4729 | 208.17 | 157 |
