# False positives on normal beats by rhythm

Runs: `artifacts\dechazal\stage2\item1_207_fix\cv`, seeds 42 43 44 45 46, INT8. Definitions are in
`scripts/rhythm_fp.py` and diagnosis.md, "Stage 2 item 5 design". DS2 is descriptive.

## AF and flutter against sinus rhythm

`excess`: the mean rate is above the sinus rate by more than the larger seed std. `called_S`: share of the
false positives called S (the rest are called V). `gone_regular`: share no longer flagged with regular
timing, mean over the seeds that have false positives.

| dataset | threshold_kind | record_id | group | n_N | fp_by_seed | fp_rate | fp_rate_std | sinus_from | sinus_rate | sinus_rate_std | excess | called_S | gone_regular | seeds_with_fp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OOF | selected | 203 | AF | 2050 | 511 / 217 / 320 / 471 / 368 | 0.184 | 0.058 | pooled | 0.003 | 0.001 | True | 0.669 | 0.919 | 5 |
| OOF | selected | 203 | flutter | 473 | 151 / 80 / 116 / 161 / 124 | 0.267 | 0.067 | pooled | 0.003 | 0.001 | True | 0.589 | 0.824 | 5 |
| OOF | selected | all | AF | 2050 | 511 / 217 / 320 / 471 / 368 | 0.184 | 0.058 | pooled | 0.003 | 0.001 | True | 0.669 | 0.919 | 5 |
| OOF | selected | all | flutter | 473 | 151 / 80 / 116 / 161 / 124 | 0.267 | 0.067 | pooled | 0.003 | 0.001 | True | 0.589 | 0.824 | 5 |
| OOF | recall90 | 203 | AF | 2050 | 735 / 869 / 677 / 1011 / 628 | 0.382 | 0.076 | pooled | 0.041 | 0.012 | True | 0.694 | 0.709 | 5 |
| OOF | recall90 | 203 | flutter | 473 | 194 / 174 / 186 / 243 / 174 | 0.411 | 0.060 | pooled | 0.041 | 0.012 | True | 0.647 | 0.545 | 5 |
| OOF | recall90 | all | AF | 2050 | 735 / 869 / 677 / 1011 / 628 | 0.382 | 0.076 | pooled | 0.041 | 0.012 | True | 0.694 | 0.709 | 5 |
| OOF | recall90 | all | flutter | 473 | 194 / 174 / 186 / 243 / 174 | 0.411 | 0.060 | pooled | 0.041 | 0.012 | True | 0.647 | 0.545 | 5 |
| DS2 | selected | 202 | AF | 932 | 259 / 107 / 2 / 3 / 50 | 0.090 | 0.115 | same record | 0.000 | 0.000 | False | 0.971 | 0.971 | 5 |
| DS2 | selected | 202 | flutter | 104 | 80 / 72 / 0 / 0 / 26 | 0.342 | 0.370 | same record | 0.000 | 0.000 | False | 0.989 | 0.469 | 3 |
| DS2 | selected | 210 | AF | 2401 | 173 / 37 / 2 / 3 / 25 | 0.020 | 0.030 | pooled | 0.008 | 0.007 | False | 0.950 | 1 | 5 |
| DS2 | selected | 219 | AF | 1752 | 199 / 73 / 2 / 31 / 125 | 0.049 | 0.045 | same record | 0.117 | 0.099 | False | 0.991 | 1 | 5 |
| DS2 | selected | 221 | AF | 1993 | 117 / 15 / 0 / 5 / 67 | 0.020 | 0.025 | pooled | 0.008 | 0.007 | False | 1 | 1 | 4 |
| DS2 | selected | 222 | AF | 188 | 106 / 105 / 34 / 68 / 108 | 0.448 | 0.174 | same record | 0.025 | 0.025 | True | 0.843 | 0.917 | 5 |
| DS2 | selected | 222 | flutter | 741 | 396 / 428 / 205 / 315 / 378 | 0.465 | 0.119 | same record | 0.025 | 0.025 | True | 0.660 | 0.758 | 5 |
| DS2 | selected | all | AF | 7266 | 854 / 337 / 40 / 110 / 375 | 0.047 | 0.044 | pooled | 0.008 | 0.007 | False | 0.945 | 0.953 | 5 |
| DS2 | selected | all | flutter | 845 | 476 / 500 / 205 / 315 / 404 | 0.450 | 0.144 | pooled | 0.008 | 0.007 | True | 0.691 | 0.727 | 5 |
| DS2 | recall90 | 202 | AF | 932 | 424 / 360 / 102 / 108 / 355 | 0.289 | 0.164 | same record | 0.000 | 0.001 | True | 0.898 | 0.856 | 5 |
| DS2 | recall90 | 202 | flutter | 104 | 99 / 95 / 45 / 50 / 91 | 0.731 | 0.252 | same record | 0.000 | 0.001 | True | 0.879 | 0.164 | 5 |
| DS2 | recall90 | 210 | AF | 2401 | 501 / 261 / 92 / 62 / 309 | 0.102 | 0.074 | pooled | 0.062 | 0.050 | False | 0.904 | 0.993 | 5 |
| DS2 | recall90 | 219 | AF | 1752 | 387 / 325 / 154 / 180 / 317 | 0.156 | 0.057 | same record | 0.255 | 0.039 | False | 0.935 | 1 | 5 |
| DS2 | recall90 | 221 | AF | 1993 | 360 / 80 / 84 / 85 / 276 | 0.089 | 0.066 | pooled | 0.062 | 0.050 | False | 1 | 1 | 5 |
| DS2 | recall90 | 222 | AF | 188 | 125 / 129 / 97 / 118 / 118 | 0.624 | 0.066 | same record | 0.076 | 0.056 | True | 0.855 | 0.806 | 5 |
| DS2 | recall90 | 222 | flutter | 741 | 475 / 526 / 426 / 459 / 450 | 0.630 | 0.050 | same record | 0.076 | 0.056 | True | 0.654 | 0.545 | 5 |
| DS2 | recall90 | all | AF | 7266 | 1797 / 1155 / 529 / 553 / 1375 | 0.149 | 0.075 | pooled | 0.062 | 0.050 | True | 0.921 | 0.938 | 5 |
| DS2 | recall90 | all | flutter | 845 | 574 / 621 / 471 / 509 / 541 | 0.643 | 0.068 | pooled | 0.062 | 0.050 | True | 0.686 | 0.489 | 5 |

## Regular-timing controls

| dataset | threshold_kind | seed | fp_new_regular | quiet | S_lost_regular | S_flagged | V_lost_regular | V_flagged | sinus_newly_flagged | S_lost | V_lost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OOF | selected | 42 | 19 | 39493 | 308 | 410 | 1546 | 3287 | 0.000 | 0.751 | 0.470 |
| OOF | recall90 | 42 | 81 | 38457 | 359 | 530 | 918 | 3432 | 0.002 | 0.677 | 0.267 |
| DS2 | selected | 42 | 14 | 33674 | 1304 | 1334 | 1786 | 3115 | 0.000 | 0.978 | 0.573 |
| DS2 | recall90 | 42 | 274 | 32284 | 1517 | 1567 | 1019 | 3179 | 0.008 | 0.968 | 0.321 |
| OOF | selected | 43 | 12 | 39483 | 266 | 370 | 1774 | 3261 | 0.000 | 0.719 | 0.544 |
| OOF | recall90 | 43 | 117 | 37951 | 406 | 513 | 860 | 3438 | 0.003 | 0.791 | 0.250 |
| DS2 | selected | 43 | 93 | 33417 | 1210 | 1271 | 984 | 3172 | 0.003 | 0.952 | 0.310 |
| DS2 | recall90 | 43 | 513 | 31556 | 1395 | 1585 | 615 | 3201 | 0.016 | 0.880 | 0.192 |
| OOF | selected | 44 | 8 | 39478 | 282 | 376 | 1623 | 3095 | 0.000 | 0.750 | 0.524 |
| OOF | recall90 | 44 | 168 | 37328 | 355 | 538 | 926 | 3423 | 0.005 | 0.660 | 0.271 |
| DS2 | selected | 44 | 2 | 33978 | 459 | 465 | 1024 | 3005 | 0.000 | 0.987 | 0.341 |
| DS2 | recall90 | 44 | 605 | 29199 | 1209 | 1263 | 527 | 3201 | 0.021 | 0.957 | 0.165 |
| OOF | selected | 45 | 15 | 39527 | 322 | 323 | 1327 | 3249 | 0.000 | 0.997 | 0.408 |
| OOF | recall90 | 45 | 209 | 38400 | 443 | 504 | 986 | 3452 | 0.005 | 0.879 | 0.286 |
| DS2 | selected | 45 | 4 | 33905 | 1147 | 1153 | 1530 | 2954 | 0.000 | 0.995 | 0.518 |
| DS2 | recall90 | 45 | 19 | 33273 | 1485 | 1528 | 688 | 3127 | 0.001 | 0.972 | 0.220 |
| OOF | selected | 46 | 23 | 39441 | 301 | 374 | 1547 | 3304 | 0.001 | 0.805 | 0.468 |
| OOF | recall90 | 46 | 113 | 37702 | 401 | 515 | 948 | 3444 | 0.003 | 0.779 | 0.275 |
| DS2 | selected | 46 | 1 | 33936 | 977 | 993 | 1874 | 3113 | 0.000 | 0.984 | 0.602 |
| DS2 | recall90 | 46 | 25 | 33436 | 1305 | 1335 | 1016 | 3185 | 0.001 | 0.978 | 0.319 |

## All rhythms, selected threshold, mean over seeds

| dataset | record_id | group | n_N | fp_mean | fp_rate | n_S | S_flagged_mean | n_V | V_recall |
|---|---|---|---|---|---|---|---|---|---|
| DS2 | 202 | AF | 932 | 84.200 | 0.090 | 5 | 4.600 | 2 | 0.700 |
| DS2 | 202 | flutter | 104 | 35.600 | 0.342 | 0 | 0.000 | 0 | — |
| DS2 | 202 | sinus | 1023 | 0.000 | 0.000 | 50 | 37.600 | 17 | 1 |
| DS2 | 210 | AF | 2401 | 48 | 0.020 | 22 | 7.600 | 157 | 0.861 |
| DS2 | 210 | other | 20 | 0.000 | 0.000 | 0 | 0.000 | 38 | 0.805 |
| DS2 | 219 | AF | 1752 | 86 | 0.049 | 0 | 0.000 | 47 | 0.979 |
| DS2 | 219 | other | 12 | 0.000 | 0.000 | 0 | 0.000 | 11 | 0.945 |
| DS2 | 219 | sinus | 316 | 37 | 0.117 | 7 | 2.200 | 6 | 1 |
| DS2 | 221 | AF | 1993 | 40.800 | 0.020 | 0 | 0.000 | 362 | 0.995 |
| DS2 | 221 | other | 36 | 0.000 | 0.000 | 0 | 0.000 | 34 | 1 |
| DS2 | 222 | AF | 188 | 84.200 | 0.448 | 0 | 0.000 | 0 | — |
| DS2 | 222 | flutter | 741 | 344.400 | 0.465 | 0 | 0.000 | 0 | — |
| DS2 | 222 | other | 252 | 2.200 | 0.009 | 120 | 99.600 | 0 | — |
| DS2 | 222 | sinus | 1091 | 27.800 | 0.025 | 89 | 70.600 | 0 | — |
| DS2 | all | AF | 7266 | 343.200 | 0.047 | 27 | 12.200 | 568 | 0.956 |
| DS2 | all | flutter | 845 | 380 | 0.450 | 0 | 0.000 | 0 | — |
| DS2 | all | other | 2046 | 7 | 0.003 | 1552 | 864.800 | 1185 | 0.962 |
| DS2 | all | sinus | 34061 | 279 | 0.008 | 257 | 166.200 | 1466 | 0.948 |
| OOF | 203 | AF | 2050 | 377.400 | 0.184 | 2 | 1.400 | 299 | 0.972 |
| OOF | 203 | flutter | 473 | 126.400 | 0.267 | 0 | 0.000 | 63 | 0.987 |
| OOF | 203 | other | 4 | 0.200 | 0.050 | 0 | 0.000 | 82 | 0.927 |
| OOF | all | AF | 2050 | 377.400 | 0.184 | 2 | 1.400 | 299 | 0.972 |
| OOF | all | flutter | 473 | 126.400 | 0.267 | 0 | 0.000 | 63 | 0.987 |
| OOF | all | other | 2059 | 1.400 | 0.001 | 426 | 113 | 1457 | 0.872 |
| OOF | all | sinus | 39599 | 114.600 | 0.003 | 387 | 256.200 | 1770 | 0.913 |

## Record-level false positives of earlier runs

Seeds 42 / 43 / 44, each run at its own INT8 threshold.

| dataset | record_id | run | fp_by_seed | fp_mean |
|---|---|---|---|---|
| DS2 | 202 | stage1 | 1 / 93 / 2 | 32 |
| DS2 | 202 | step1b | 15 / 60 / 167 | 80.667 |
| DS2 | 202 | item1 | 339 / 179 / 2 | 173.333 |
| DS2 | 219 | stage1 | 0 / 190 / 4 | 64.667 |
| DS2 | 219 | step1b | 25 / 4 / 193 | 74 |
| DS2 | 219 | item1 | 275 / 105 / 2 | 127.333 |
| DS2 | 222 | stage1 | 203 / 712 / 491 | 468.667 |
| DS2 | 222 | step1b | 551 / 322 / 545 | 472.667 |
| DS2 | 222 | item1 | 581 / 564 / 248 | 464.333 |
| OOF | 203 | stage1 | 225 / 152 / 65 | 147.333 |
| OOF | 203 | step1b | 487 / 170 / 330 | 329 |
| OOF | 203 | item1 | 663 / 297 / 436 | 465.333 |
