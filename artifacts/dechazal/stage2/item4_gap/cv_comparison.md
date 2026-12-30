# Grouped CV over DS1: final model on DS2

## Mean ± std over seeds

Sample std (ddof=1) across the seeds listed; `—` with a single seed. `pr_auc` is on the full
test set; float and INT8 are separate rows.

| variant | calib_samples | model | threshold_from | n_seeds | seeds | pr_auc | test_f1 | fp | fn | se_V | se_S | pp_V | pp_S | S_as_V | V_as_S | f1_excl_202 | fp_excl_202 | fn_excl_202 | pr_auc_excl_202 | threshold | final_epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bn_folded+nsv+rr_norm+gap | 100 | float | int8_val | 5 | 42 43 44 45 46 | 0.801 ± 0.064 | 0.455 ± 0.274 | 19311.8 ± 19370.9 | 602.0 ± 775.9 | 0.600 ± 0.547 | 0.266 ± 0.290 | 0.102 ± 0.049 | 0.329 ± 0.143 | 967.8 ± 918.4 | 1067.2 ± 1466.0 | 0.469 ± 0.280 | 18082.0 ± 18517.7 | 599.4 ± 771.4 | 0.812 ± 0.060 | 0.440 ± 0.074 | 11.4 ± 4.0 |
| bn_folded+nsv+rr_norm+gap | 100 | float | float_val | 5 | 42 43 44 45 46 | 0.801 ± 0.064 | 0.455 ± 0.274 | 19311.8 ± 19370.9 | 602.0 ± 775.9 | 0.600 ± 0.547 | 0.266 ± 0.290 | 0.102 ± 0.049 | 0.329 ± 0.143 | 967.8 ± 918.4 | 1067.2 ± 1466.0 | 0.469 ± 0.280 | 18082.0 ± 18517.7 | 599.4 ± 771.4 | 0.812 ± 0.060 | 0.440 ± 0.074 | 11.4 ± 4.0 |
| bn_folded+nsv+rr_norm+gap | 100 | int8 | int8_val | 5 | 42 43 44 45 46 | 0.657 ± 0.287 | 0.455 ± 0.276 | 19536.8 ± 19761.0 | 602.2 ± 768.8 | 0.600 ± 0.547 | 0.269 ± 0.289 | 0.103 ± 0.054 | 0.304 ± 0.132 | 960.8 ± 919.8 | 1067.6 ± 1465.6 | 0.469 ± 0.282 | 18316.2 ± 18901.2 | 599.8 ± 764.8 | 0.670 ± 0.290 | 0.440 ± 0.074 | 11.4 ± 4.0 |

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
| bn_folded_seed42 | bn_folded+nsv+rr_norm+gap | 100 | 42 | 16 | float | int8_val | 0.450 | 0.818 | 0.228 | 0.953 | 0.368 | 4819 | 16333 | 236 | 0.998 | 0.158 | 0.217 | 0.483 | 1204 | 2 | 0.386 | 14860 | 236 | 0.882 | 0.879 | 0.956 | 0.1516 | 0.146 | 0.984 | 29106 | — | — |
| bn_folded_seed43 | bn_folded+nsv+rr_norm+gap | 100 | 43 | 8 | float | int8_val | 0.550 | 0.822 | 0.130 | 0.996 | 0.230 | 5036 | 33776 | 19 | 1.000 | 0.083 | 0.010 | 0.419 | 1799 | 0 | 0.238 | 31728 | 19 | 0.725 | 0.727 | 0.902 | 0.2451 | 0.106 | 1.000 | 42592 | — | — |
| bn_folded_seed44 | bn_folded+nsv+rr_norm+gap | 100 | 44 | 7 | float | int8_val | 0.400 | 0.816 | 0.729 | 0.812 | 0.768 | 4107 | 1530 | 948 | 0.000 | — | 0.686 | 0.223 | 0 | 2848 | 0.796 | 1120 | 946 | 0.790 | 0.757 | 0.957 | 0.1196 | 0.318 | 0.959 | 10395 | — | — |
| bn_folded_seed45 | bn_folded+nsv+rr_norm+gap | 100 | 45 | 11 | float | int8_val | 0.350 | 0.832 | 0.103 | 1.000 | 0.186 | 5055 | 44218 | 0 | 1.000 | 0.065 | 0.000 | — | 1836 | 0 | 0.191 | 42159 | 0 | 0.852 | 0.852 | 0.951 | 0.1576 | 0.103 | 1.000 | 44218 | — | — |
| bn_folded_seed46 | bn_folded+nsv+rr_norm+gap | 100 | 46 | 15 | float | int8_val | 0.450 | 0.821 | 0.822 | 0.643 | 0.721 | 3248 | 702 | 1807 | 0.000 | — | 0.415 | 0.193 | 0 | 2486 | 0.731 | 543 | 1796 | 0.812 | 0.790 | 0.941 | 0.1856 | 0.709 | 0.778 | 1616 | — | — |
| bn_folded_seed42 | bn_folded+nsv+rr_norm+gap | 100 | 42 | 16 | float | float_val | 0.450 | 0.818 | 0.228 | 0.953 | 0.368 | 4819 | 16333 | 236 | 0.998 | 0.158 | 0.217 | 0.483 | 1204 | 2 | 0.386 | 14860 | 236 | 0.882 | 0.879 | 0.956 | 0.1516 | 0.146 | 0.984 | 29106 | — | — |
| bn_folded_seed43 | bn_folded+nsv+rr_norm+gap | 100 | 43 | 8 | float | float_val | 0.550 | 0.822 | 0.130 | 0.996 | 0.230 | 5036 | 33776 | 19 | 1.000 | 0.083 | 0.010 | 0.419 | 1799 | 0 | 0.238 | 31728 | 19 | 0.725 | 0.727 | 0.902 | 0.2451 | 0.106 | 1.000 | 42592 | — | — |
| bn_folded_seed44 | bn_folded+nsv+rr_norm+gap | 100 | 44 | 7 | float | float_val | 0.400 | 0.816 | 0.729 | 0.812 | 0.768 | 4107 | 1530 | 948 | 0.000 | — | 0.686 | 0.223 | 0 | 2848 | 0.796 | 1120 | 946 | 0.790 | 0.757 | 0.957 | 0.1196 | 0.318 | 0.959 | 10395 | — | — |
| bn_folded_seed45 | bn_folded+nsv+rr_norm+gap | 100 | 45 | 11 | float | float_val | 0.350 | 0.832 | 0.103 | 1.000 | 0.186 | 5055 | 44218 | 0 | 1.000 | 0.065 | 0.000 | — | 1836 | 0 | 0.191 | 42159 | 0 | 0.852 | 0.852 | 0.951 | 0.1576 | 0.103 | 1.000 | 44218 | — | — |
| bn_folded_seed46 | bn_folded+nsv+rr_norm+gap | 100 | 46 | 15 | float | float_val | 0.450 | 0.821 | 0.822 | 0.643 | 0.721 | 3248 | 702 | 1807 | 0.000 | — | 0.415 | 0.193 | 0 | 2486 | 0.731 | 543 | 1796 | 0.812 | 0.790 | 0.941 | 0.1856 | 0.709 | 0.778 | 1616 | — | — |
| bn_folded_seed42 | bn_folded+nsv+rr_norm+gap | 100 | 42 | 16 | int8 | int8_val | 0.450 | 0.820 | 0.235 | 0.951 | 0.376 | 4805 | 15667 | 250 | 0.998 | 0.164 | 0.240 | 0.488 | 1149 | 2 | 0.395 | 14237 | 250 | 0.879 | 0.876 | 0.955 | 0.1523 | 0.149 | 0.982 | 28405 | 17.53 | 116 |
| bn_folded_seed43 | bn_folded+nsv+rr_norm+gap | 100 | 43 | 8 | int8 | int8_val | 0.550 | 0.825 | 0.124 | 0.998 | 0.221 | 5047 | 35595 | 8 | 1.000 | 0.079 | 0.005 | 0.310 | 1819 | 0 | 0.229 | 33539 | 8 | 0.711 | 0.713 | 0.902 | 0.2461 | 0.105 | 1.000 | 43141 | 17.53 | 167 |
| bn_folded_seed44 | bn_folded+nsv+rr_norm+gap | 100 | 44 | 7 | int8 | int8_val | 0.400 | 0.816 | 0.732 | 0.808 | 0.768 | 4082 | 1491 | 973 | 0.000 | — | 0.680 | 0.224 | 0 | 2833 | 0.795 | 1095 | 971 | 0.788 | 0.756 | 0.957 | 0.1211 | 0.329 | 0.957 | 9886 | 17.53 | 93 |
| bn_folded_seed45 | bn_folded+nsv+rr_norm+gap | 100 | 45 | 11 | int8 | int8_val | 0.350 | 0.832 | 0.103 | 1.000 | 0.186 | 5055 | 44218 | 0 | 1.000 | 0.065 | 0.000 | — | 1836 | 0 | 0.191 | 42159 | 0 | 0.162 | 0.155 | 0.688 | 0.1602 | 0.103 | 1.000 | 44218 | 17.53 | 151 |
| bn_folded_seed46 | bn_folded+nsv+rr_norm+gap | 100 | 46 | 15 | int8 | int8_val | 0.450 | 0.822 | 0.821 | 0.648 | 0.724 | 3275 | 713 | 1780 | 0.000 | — | 0.420 | 0.194 | 0 | 2503 | 0.735 | 551 | 1770 | 0.808 | 0.786 | 0.941 | 0.1836 | 0.701 | 0.781 | 1684 | 17.53 | 177 |
