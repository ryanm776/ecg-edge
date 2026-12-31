# ECG classifier: investigation and experiment log

> **Current status:** Stage 2 is finished. The configuration carried forward is nsv_matched (N/S/V, weights N 0.75 / S 0.25 / V 0.25, 10-interval lookback) with `--normalize-rr`, on features with the record 207 fix (`stage2/item1_207_fix`). Items 2 and 3 of "Remaining Stage 2 plan" were dropped before any run, and item 4 (global average pooling instead of Flatten) didn't win, so item1 is unchanged. Item 5 is done: AF and flutter stay a known limitation. Item 6 (INCART patients in training only) gave no detectable gain, so item1 is unchanged. The first final-model procedure (17 fixed epochs, constant or decaying learning rate) stopped: neither arm passes its floor, item1's OOF numbers turned out to be optimistic, and DS2 wasn't used. The second procedure, early stopping on separate patients, narrowly wins on DS1 (INT8 OOF S PR-AUC 0.205 against 0.145). In its one DS2 evaluation, seed 42 flags 89% of V beats, 25% of S beats and 0.64% of normal beats. **The demo uses that model at a lower threshold, 0.25**, which flags 97% of V beats, 65% of S beats and 2.9% of normal beats. That was decided after seeing DS2, and replaces an earlier choice of item1 (last two sections). A recall-first redesign is parked. The recall-first final model, trained on all of MIT-BIH, failed its one INCART test (last section), so the demo model stays. Firmware is a separate decision. No model has been exported to firmware since the old-split baseline.

## Contents

Investigations in the order they were run, each with its outcome:

- **Float → INT8 gap** (old split): the root cause is BatchNorm after ReLU6, which can't be folded into the conv. Fixed by the bn_folded architecture (Conv → BN → ReLU6). QAT is parked.
- **Validation/test mismatch** (old split): validation's abnormal beats were mostly one patient's S beats, test's were mostly V, and train had no LBBB. This led to the switch to the de Chazal split.
- **de Chazal split results:** bn_folded matches the baseline's float PR-AUC on DS2 with ~10× less seed variance and no INT8 gap, so it is the architecture going forward. A fixed 5-record validation set gives an unstable threshold.
- **Grouped CV results:** patient-grouped CV over DS1 stabilizes the threshold (0.50 for all three seeds). S beats from unseen patients are almost never detected (OOF S recall 0.08–0.11).
- **Stage 1: S-beat and FP diagnosis:** the S failure lies mainly in the training objective, plus an R-R input bug (intervals spanning non-beat annotations).
- **Stage 2 plan:** the fixes in order, one at a time, each decided on OOF per-class AUC against the seed-to-seed spread.
- **Stage 2 step 1 results: beat-only R-R:** a real V gain (INT8 OOF V PR-AUC 0.860 → 0.894); the S gain is within the seed spread.
- **Stage 2 step 1b results: MLII by signal name:** record 114's swapped leads are fixed, with no pooled gain beyond the seed spread. The S gap is still open.
- **Stage 2 step 2a results: binary vs. N/S/V:** no structural multiclass benefit; N/S/V matched shows no loss against binary and carries forward for AAMI comparability and a separate S weight.
- **Stage 2 step 2b results: balanced class weights:** no weighting wins on S PR-AUC. Balanced weights fail the V guard and mainly shift scores up rather than ranking S better. nsv_matched carries forward; step 3 is designed with 5 seeds.
- **Stage 2 step 3a results: 30-interval R-R lookback:** no gain beyond the seed spread on any decision metric (S PR-AUC −0.002, 5 seeds). Record 209, the motivating case, ranks S worse. 3b builds on nsv_matched.
- **Stage 2 step 3b results: R-R standardization:** `--normalize-rr` wins (INT8 OOF S PR-AUC 0.146 → 0.230, gain 0.084 against a spread of 0.043; the V guard holds). The review found record 207's R-R intervals spanning its flutter episodes.
- **Remaining Stage 2 plan:** a fixed list of six items, declared before any further run.
- **Stage 2 item 1: record 207 flutter-episode R-R fix:** an interval with a `[`, `]` or `!` annotation between its beats is invalid, as in WFDB `bxb`. Only 207 changes.
- **Stage 2 item 1 results:** the sanity rerun passes (S PR-AUC 0.230 → 0.284, V PR-AUC 0.933 → 0.931, both within the spread). It is the reference for the next item.
- **Stage 2 items 2 and 3: dropped before any run:** the patient-relative R-R feature isn't workable as specified, and robust scaling lost its motivation with item 1. Item 4 is next.
- **Stage 2 item 4 design: global average pooling:** fixed and approved before any run.
- **Stage 2 item 4 results:** GAP as a drop-in replacement doesn't win (INT8 OOF S PR-AUC 0.284 → 0.276; V PR-AUC 0.931 → 0.941, both within the spread), so Flatten stays. GAP's final models fail because of their BatchNorm running statistics. Item 5 is next.
- **Stage 2 item 5 design: AF/flutter false-positive recheck:** a measurement on saved models, with no training. Approved before any code or run.
- **Stage 2 item 5 results:** normal beats in AF or flutter are flagged far more often in two of six patients (203, 222), mainly because of R-R timing. It stays a known limitation.
- **Stage 2 item 6 design:** new patients from INCART at a fixed class mix, with a repeated-DS1 control. Approved before any code, signal download or run.
- **Stage 2 item 6 results:** no detectable gain (INT8 OOF S PR-AUC 0.284 → 0.255 with INCART, 0.291 with DS1 repeated; V PR-AUC 0.931 → 0.946). item1 carries forward, and Stage 2 ends.
- **Final-model procedure design:** a fixed training length for fold and final models, constant against decaying learning rate, and a check that catches a bad final model without DS2. Approved before any code or training.
- **Final-model procedure results:** stop. Without early stopping on the scored patients, INT8 OOF S PR-AUC falls from 0.284 to 0.145 (constant) and 0.151 (cosine), and V PR-AUC from 0.931 to 0.879 and 0.899. No model is chosen and DS2 is unused.
- **Final-model procedure 2 design:** early stopping on patients who are never scored, against the constant arm, with a snapshot that separates the effect of early stopping from the cost of fewer patients. Approved before any code or training.
- **Final-model procedure 2 results:** early stopping on separate patients wins narrowly (INT8 OOF S PR-AUC 0.145 → 0.205, spread 0.055; V PR-AUC 0.879 → 0.900) and all final models pass their checks. S detection on new patients stays poor.
- **Final DS2 evaluation:** the one test-set result. Seed 42: F1 0.770, V beats flagged 89.3%, S 25.3%, normal 0.64%. V detection carries over to new patients, S detection doesn't.
- **Demo model (superseded):** item1's seed 42 model, chosen after seeing DS2 because missed beats matter more than false alarms. It misses 12% of abnormal beats and flags 3.9% of normal beats. A recall-first redesign is parked.
- **Recall-first final model design:** procedure 2 on all 44 MIT-BIH records, a threshold that flags 95% of V beats, and one INCART test. Written before any code or training.
- **Recall-first final model results:** it fails. Seed 42 flags 91.7% of V beats on INCART (needed 95%) and 3.8% of normal beats. The demo model stays.
- **Demo model, revised:** procedure 2's seed 42 model at threshold 0.25, set on DS1 to catch 95% of V beats. On DS2 it misses 14% of abnormal beats and flags 2.9% of normal beats.

> **Old split.** "Float → INT8 gap" and "Validation/test mismatch" use the old hand-picked train/val/test split, as does every committed file directly under `artifacts/` (model, `metrics.json`, `variant_comparison.*`, …). Everything from "de Chazal split results" on uses the de Chazal split; those results are in `artifacts/dechazal/` (see README.md, "Data split").

## Float → INT8 gap

Baseline model (`ecg_multiscale_model.keras` / `model_int8.tflite`, seed 42) on test, threshold 0.35:

| Model | Precision | Recall | FP | FP rec 214 | FP excl. 214 |
|---|---|---|---|---|---|
| float | 0.810 | 0.959 | 282 | 79 | 203 |
| INT8 | 0.433 | 0.917 | 1,502 | 1,146 | 356 |

**Hypothesis tested:** INT8 input quantization (calibrated on 100 samples) clips the unnormalized R-R features.
**Verdict:** rejected. The gap comes from inside the network: Conv → ReLU6 → BatchNorm ordering leaves BN unfolded and tensors with ~4–5 INT8 levels.

All numbers below were reproduced with seed 42, so the PTQ calibration indices are identical to the ones `scripts/train.py` used.

### 1. Float32 TFLite matches Keras

Converting the same model to an unquantized float32 `.tflite` (17,466 test beats):

- max |Δprob| = 6.17e-6
- mean |Δprob| = 4.13e-7
- 0 decision flips at threshold 0.35

So the conversion pipeline isn't the cause.

### 2. Input quantization parameters

| Tensor | Scale | Zero point | Representable range |
|---|---|---|---|
| `rr_input` | 0.009004 | −128 | [0, 2.296] |
| `spectrogram_input` | 0.003922 (1/255) | −128 | [0, 1.000] |
| output | 0.003906 (1/256) | −128 | [0, 1.000] |

- The `rr_input` upper bound (2.296) is the calibration sample's max `pre_post_ratio`.
- Spectrograms are min-max normalized to [0, 1], so that input never clips.

### 3. R-R values outside the representable range

| Set | Beats | Values clipped | Beats with any clip | Per feature (pre_rr / post_rr / local_mean / rr_ratio / pre_post_ratio) |
|---|---|---|---|---|
| calibration (100) | 100 | 0.000% | 0.000% | 0 / 0 / 0 / 0 / 0 |
| train | 38,582 | 0.203% | 1.006% | 0.01 / 0.00 / 0.00 / 0.02 / 0.99 % |
| val | 15,996 | 0.620% | 2.313% | 0.56 / 0.57 / 0.00 / 0.49 / 1.48 % |
| test | 17,466 | 0.134% | 0.670% | 0.00 / 0.00 / 0.00 / 0.01 / 0.66 % |
| record 214 | 2,257 | 0.133% | 0.665% | 0.00 / 0.00 / 0.00 / 0.00 / 0.66 % |
| record 232 | 1,779 | 5.329% | 19.562% | 5.06 / 5.12 / 0.00 / 4.44 / 12.03 % |

Record 232's max values are pre/post_rr 5.87 s, rr_ratio 4.64 and pre_post_ratio 12.4. Train's max `pre_post_ratio` is 8.76.

### 4. Fake-quantizing the inputs doesn't reproduce the gap

The float Keras model is run with inputs passed through quantize→dequantize using the INT8 model's own input scale/zero point, which reproduces the clipping and rounding exactly. Test set, threshold 0.35:

| Variant | FP | FP rec 214 | FP excl. 214 | TP | Precision | Recall |
|---|---|---|---|---|---|---|
| float | 282 | 79 | 203 | 1,202 | 0.810 | 0.959 |
| float, R-R fake-quant | 276 | 77 | 199 | 1,202 | 0.813 | 0.959 |
| float, spectrogram fake-quant | 276 | 75 | 201 | 1,201 | 0.813 | 0.958 |
| float, both inputs fake-quant | 273 | 75 | 198 | 1,200 | 0.815 | 0.958 |
| **INT8 `.tflite`** | **1,502** | **1,146** | **356** | **1,149** | **0.433** | **0.917** |

Validation set:

| Model | Best F1 (threshold) | F1 @ 0.35 | Record 232 F1 @ 0.35 |
|---|---|---|---|
| float | 0.499 (0.15) | 0.425 | 0.665 |
| float, R-R fake-quant | 0.499 (0.15) | 0.425 | 0.663 |
| INT8 | 0.488 (0.35) | 0.488 | 0.917 |

Clipping record 232's R-R values (19.6% of its beats) changes its F1 by 0.002. The low validation F1 is a float-model property, not a quantization one.

Note: the threshold (0.35) is picked from INT8 val predictions, but float's own best val threshold is 0.15. So the baseline compares float at a threshold that wasn't chosen for it.

Per-record test FPs (float → INT8):

| Record | 100 | 105 | 113 | 121 | 123 | 202 | 214 | 233 |
|---|---|---|---|---|---|---|---|---|
| float | 0 | 124 | 3 | 8 | 3 | 30 | 79 | 35 |
| INT8 | 42 | 118 | 56 | 10 | 5 | 78 | 1,146 | 47 |

### 5. Root cause: BatchNorm after ReLU6 can't be folded

`ecg/model.py` uses Conv2D(relu6) → BatchNormalization in both conv stages. The parallel branches are concatenated first, then BN. BN after an activation can't be folded into the conv weights, so the converter emits it as standalone INT8 `MUL` + `ADD` ops.

Two things then combine:

- **Tiny pre-BN activations.** L2 regularization (`kernel_regularizer="l2"`, factor 0.01) has shrunk the conv kernels (conv2d_2 kernel |w| mean 6.3e-4), and BN `moving_variance` is ~1e-5. Each BN therefore applies a per-channel gain of roughly 100–300×. The INT8 BN multiplier tensors span [0, 45.96] and [0, 56.08].
- **Coarse quantization of those activations.** The pre-BN tensors span only a few INT8 steps:

| Tensor (pre-BN) | Float range (record 214 normals) | INT8 scale | INT8 levels covering the float range |
|---|---|---|---|
| `concatenate` (conv branches) | [0, 0.088] | 0.01773 | **~5.0** |
| `conv2d_2` | [0, 0.177] | 0.04746 | **~3.7** |

BN then multiplies that rounding error by its gain.

Accumulated INT8-vs-float error, measured end to end on 300 record-214 normal beats (dequantized INT8 intermediate tensor vs. Keras layer output):

| Tensor | Float range | RMSE | RMSE / float std |
|---|---|---|---|
| `concatenate` | [0, 0.088] | 0.0031 | 0.22 |
| `batch_normalization` | [−1.79, 3.19] | 0.120 | 0.59 |
| `max_pooling2d` | [−0.89, 3.19] | 0.123 | 0.56 |
| `conv2d_2` | [0, 0.177] | 0.0021 | 1.47 |
| `batch_normalization_1` | [0, 9.91] | 0.108 | **1.44** |
| `dense` (R-R branch) | [0, 6.00] | 0.033 | 0.02 |
| `dense_1` | [0, 0.425] | 0.067 | **1.12** |
| `output` (prob) | [0.001, 0.907] | 0.400 | **2.60** |

By `batch_normalization_1`, the error exceeds the signal's own spread, so the spectrogram branch is effectively noise. The R-R branch is quantized cleanly (0.02× std).

The per-op TFLite `QuantizationDebugger` (local error only, not accumulated) shows every op at ≤ 0.34 LSB RMSE except the R-R `dense` (0.98 LSB). The problem isn't any single op being badly calibrated. It's that a ~4-level tensor gets amplified by an unfolded BN.

### 6. Calibration size is a secondary effect

Re-running PTQ with larger shuffled calibration sets (test FP @ 0.35):

| Calibration samples | FP | FP rec 214 | TP | Precision |
|---|---|---|---|---|
| 100 (baseline) | 1,502 | 1,146 | 1,149 | 0.433 |
| 1,000 | 1,218 | 936 | 1,135 | 0.482 |
| 5,000 | 1,271 | 975 | 1,136 | 0.472 |

### 7. QAT compatibility (tfmot)

- Versions: TF 2.21.0, Keras 3.15.1, tf_keras 2.21.0, tensorflow-model-optimization 0.8.1. tfmot imports fine.
- Importing tfmot makes `tf.keras` resolve to `tf_keras` (Keras 2) for the whole process. QAT therefore has to run in its own process, separate from the Keras 3 training path.
- `tfmot.quantization.keras.quantize_model` on the current architecture fails both with and without `TF_USE_LEGACY_KERAS=1`: `Layer batch_normalization ... is not supported`. Neither BN placement (after Concatenate, or after Conv+ReLU6) is supported by the default 8-bit registry.

### 8. Unrelated firmware bug found along the way

The INT8 flatbuffer's subgraph inputs are `[rr_input (tensor 0), spectrogram_input (tensor 1)]`. `deployment_model.ino` bound `input(0)` as the spectrogram, so on device the two inputs were swapped, and the `min(bytes, 5)` bounds check hid it. This is fixed in commit f94682d: inputs are now bound by element count.

### Next step (as planned at the time)

Compare, on the same seed:

- (a) this baseline
- (d) PTQ with Conv → BN → ReLU6 reordering, so BN folds into the conv
- (e) QAT on the reordered architecture

Then add R-R normalization to the better of d/e as a separate row. Results will go in `variant_comparison.md`.

### QAT follow-up (parked)

- **QAT isn't needed for the current architecture.** BN folding alone closed the float→INT8 gap. In Run 1, bn_folded PTQ has float precision 0.853 vs INT8 0.852, FP 177 vs 179, and record 214 FP 6 vs 6. Its narrowest tensor spans 230 INT8 levels, up from the baseline's 5.
- **The existing QAT run isn't a fair test of QAT.** Its float model, trained from scratch under tf_keras with the same architecture, data and seed as bn_folded, underperformed before any QAT fine-tuning:
  - best val F1: 0.378 (threshold 0.15) vs bn_folded's 0.455 (threshold 0.40)
  - its INT8 model's val F1: 0.359, vs bn_folded INT8's 0.451

  QAT fine-tuning doesn't modify the float model (checked: no shared variables), so the deficit comes from the tf_keras float training itself. The cause wasn't investigated.
- **A fair future test** should initialize QAT from bn_folded's trained float weights rather than retraining under tf_keras. For example, build the same model with `keras_mod=tf_keras` and copy the weights over with `get_weights`/`set_weights`, then run `quantize_aware` and fine-tune.
- `ecg/qat.py` and `train.py --variant qat` stay in place for that test.

## Validation/test mismatch

Generated by `scripts/analyze_splits.py`; full tables in `artifacts/split_analysis/summary.md`, which is gitignored and can be regenerated. Models: baseline float, bn_folded float, and bn_folded INT8. Baseline INT8 is left out because the quantization bug dominates it. Test totals reproduce `variant_comparison.md`: bn_folded INT8 at 0.45 has 179 FP, and baseline float at 0.35 has 282 FP.

**Verdict:** the hypothesis holds for the abnormal beats, but it's only half the story.
- Validation's abnormal beats are dominated by one patient's supraventricular beats, while test's are ventricular. So the two splits do measure different tasks.
- Validation's errors split between two records:
  - **record 109 drives false positives.** Its normal beats are LBBB, a morphology the training set never contains.
  - **record 232 drives false negatives.** Its A beats are mostly missed.
- Separately, both val and test results are effectively decided by 2–3 patients each.

### 1. Abnormal composition: val is supraventricular, train and test are ventricular

Usable beats, using the same window rule as the dataset. Train counts are uncapped and unaugmented.

| Split | Normal | of which L (LBBB) | of which R (RBBB) | Ventricular (V, E) | Supraventricular (A, a, J, S) | S share of abnormal | F (dropped) | Q (dropped) |
|---|---|---|---|---|---|---|---|---|
| train (22 rec.) | 47,219 | **0** | 3,989 | 5,084 | 1,007 | 16.5% | 782 | 8 |
| val (8 rec.) | 14,398 | 4,612 | 3,180 | 89 | 1,509 | **94.4%** | 7 | 0 |
| test (8 rec.) | 16,213 | 2,001 | 0 | 1,151 | 102 | **8.1%** | 13 | 7 |

- **Val:** record 232 contributes 1,381 of the 1,598 abnormal beats (86%), all of them `A`.
- **Test:** records 233 (837) and 214 (256) contribute 1,093 of the 1,253 abnormal beats (87%), almost all `V`.
- **Train has no LBBB beats.** The only L records in the current split are 109 and 111 (val) and 214 (test).

### 2. Per-record validation: record 109 drives false positives, record 232 drives false negatives

| Model @ threshold | Val FP | From 109 (LBBB) | 2nd FP source | Val FN | From 232 | Record 232 A-beat recall |
|---|---|---|---|---|---|---|
| baseline float @ 0.35 | 1,528 | 1,281 (84%) | 230: 169 | 755 | 690 (91%) | 0.500 |
| baseline float @ 0.15 (own) | 2,831 | 2,401 (85%) | 230: 225 | 126 | 78 | 0.944 |
| bn_folded float @ 0.45 | 382 | 251 (66%) | 111: 74 | 1,020 | 912 (89%) | 0.340 |
| bn_folded float @ 0.40 (own) | 803 | 542 (67%) | 111: 140 | 891 | 800 (90%) | 0.421 |
| bn_folded INT8 @ 0.45 | 416 | 282 (68%) | 111: 80 | 1,011 | 904 (89%) | 0.345 |

- **Record 232 produces few false positives** (5–9 per model) but **most of validation's false negatives.** At the deployed INT8-val thresholds, its A-beat recall is only 0.34–0.50.
- Missed abnormal beats are the clinically more important failure.
- Getting record 232's recall up costs false positives elsewhere. Baseline float at 0.15 reaches 0.944 but flags 87% more normal beats on record 109 (2,401 vs 1,281).

### 3. Excluding record 232 doesn't fix validation

| Model | Val PR-AUC, all → excl. 232 | Best val F1, all → excl. 232 (threshold) | Test PR-AUC |
|---|---|---|---|
| baseline float | 0.513 → 0.463 | 0.499 (0.15) → 0.471 (0.70) | 0.961 |
| bn_folded float | 0.506 → 0.370 | 0.455 (0.40) → 0.426 (0.60) | 0.893 |
| bn_folded INT8 | 0.501 → 0.362 | 0.451 (0.45) → 0.424 (0.60) | 0.891 |

- Without record 232, only 217 abnormal beats remain against roughly 14k normals. Record 109's false positives then dominate.
- The best threshold jumps from 0.15 to 0.70 for baseline float. So **record 232 sets the threshold** (§5), and record 109 caps the F1.

### 4. By abnormal type: the models are mainly ventricular detectors

Recall at the threshold picked on INT8 validation:

| Model | V recall, val / test | S recall, val / test |
|---|---|---|
| baseline float @ 0.35 | 0.798 / 0.979 | 0.512 / 0.735 |
| bn_folded float @ 0.45 | 0.719 / 0.847 | 0.341 / 0.520 |
| bn_folded INT8 @ 0.45 | 0.730 / 0.847 | 0.346 / 0.529 |

Threshold-independent: each type against normal beats, with the other abnormal type excluded. ROC-AUC is the comparable metric across splits; PR-AUC depends on how common each type is.

| Model | V vs. normal ROC-AUC, val / test | S vs. normal ROC-AUC, val / test | V PR-AUC, test | S PR-AUC, test |
|---|---|---|---|---|
| baseline float | 0.932 / 0.998 | 0.892 / 0.985 | 0.970 | 0.295 |
| bn_folded float | 0.887 / 0.990 | 0.871 / 0.935 | 0.905 | 0.297 |
| bn_folded INT8 | 0.889 / 0.989 | 0.872 / 0.935 | 0.902 | 0.294 |

- **S detection is weak in every model.**
  - Record 124's 31 S beats (29 `J`) are missed by every model at these thresholds.
  - bn_folded detects 0 of the 33 `A` beats in record 100. Baseline float detects 14 at 0.35.
- Even within a single type, val ROC-AUC is lower than test, because val's normal beats include record 109.
- **Where the bn_folded recall drop comes from** (0.959 → 0.821 against baseline float): record 233's V beats (165 of the 224 FN at 0.45) and record 100's A beats (33 FN).

### 5. Normal-beat probabilities: val has a heavier upper tail

| Model | p90, val / test | p99, val / test | Fraction above the INT8-val threshold, val / test | Fraction above its own float-val threshold, val / test |
|---|---|---|---|---|
| baseline float | 0.359 / 0.146 | 0.635 / 0.420 | 10.6% / 1.7% (0.35) | 19.7% / 9.7% (0.15) |
| bn_folded float | 0.353 / 0.211 | 0.527 / 0.469 | 2.7% / 1.1% (0.45) | 5.6% / 1.5% (0.40) |
| bn_folded INT8 | 0.359 / 0.215 | 0.539 / 0.469 | 2.9% / 1.1% (0.45) | — |

- **The tail comes from record 109.** There, 51.5% of normal beats score above 0.35 for baseline float, and 11.3% score above 0.45 for bn_folded INT8. bn_folded is much less fooled by LBBB beats than the baseline is.
- **This is how the thresholds break.** Baseline float's own val threshold (0.15) is the point where record 232's A-beat recall reaches 0.944. On test, 0.15 flags 22.9% of record 202's normal beats, 23.5% of 214's and 15.8% of 233's, which gives 1,565 FP.

### 6. Few patients drive each split

- **Test:** 8 patients. Two records hold 87% of the abnormal beats (233, 214), and one record holds 80% of bn_folded INT8's false positives (record 105: 144 of 179).
- **Val:** one record holds 86% of the abnormal beats and about 90% of the false negatives (232), and one holds 66–85% of the false positives (109).
- Every metric and decision rule is therefore effectively a 2–3 patient estimate, independent of the seed-to-seed noise that the multi-seed check will measure.

### Proposal: switch to the de Chazal et al. inter-patient split (not implemented)

Reference: P. de Chazal, M. O'Dwyer, and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," IEEE Transactions on Biomedical Engineering, 2004.

**Recommendation: adopt it, on a new branch after this one merges.**

**DS1 (train + val) and DS2 (test), 22 records each.** Sums over the 19 records per set that are already cached:

| Set | Normal | L | R | Ventricular | Supraventricular | F | Q |
|---|---|---|---|---|---|---|---|
| DS1 | 39,517 | 2,490 | 3,694 | 3,469 | 836 | 414 | 8 |
| DS2 | 38,313 | 4,123 | 3,475 | 2,855 | 1,782 | 388 | 7 |

The missing records are 116, 122 and 207 (DS1), and 117, 228 and 234 (DS2). Rerun `python scripts/analyze_splits.py` without `--no-dechazal` once they've downloaded.

**What it fixes:**
- **LBBB in training.** DS1 contains 109 and 207, both LBBB, so train is no longer LBBB-free.
- **A test set with both types.** DS2 has ventricular and supraventricular beats in volume. It includes 232 and 233, so S detection gets tested properly instead of being invisible in the test set.
- **Lower variance.** 22 test patients instead of 8.
- **Comparability.** Results become comparable with the inter-patient literature.

**Validation carved from DS1, patient-wise:**
- **Exactly one LBBB record in validation, the other in train.** Leaning toward 109 → train and 207 → val, but confirm from the full DS1 counts once 116, 122 and 207 are downloaded.
- Validation must contain both V and S beats. Records with both kinds of beats can fill this in, e.g. 201 (198 V, 128 S) and 220 (94 A). Keep 209 (383 A) and 118 in train so train keeps most of DS1's S beats.
- Finalize the record list, about 20% of DS1 beats, from the full counts.
- Validation will still be a few-patient estimate. Per-type metrics in the comparison table make that visible.
- **Future upgrade: grouped cross-validation over DS1,** with patient-wise folds and pooled out-of-fold predictions used for threshold selection. Thresholds would then rest on all DS1 patients instead of a handful.

**What changes:**
- `TRAIN_RECORDS`, `VAL_RECORDS` and `TEST_RECORDS` in `scripts/train.py`. `analyze_splits.py` already has DS1 and DS2.
- 6 more records to download.
- Paced records stay excluded.
- F and Q beats are still dropped. DS1 holds 414 F beats and DS2 holds 388, which matters for the AAMI multiclass experiment.

**What goes stale:**
- All Run 1 numbers: `variant_comparison.*`, and this file's split-dependent figures (record 214 FP, the threshold of 0.35, §§1–6 above).
- The quantization root cause and the bn_folded fix don't depend on the split and stay valid.
- The firmware headers are unaffected until a model is adopted.

**What reruns it requires (user-run):**
1. baseline and bn_folded trained on the new split (2 training runs)
2. the multi-seed check, seeds 42–44 (4 more runs)
3. Run 2 (R-R normalization)
4. Run 3 (calibration sweep)
5. `analyze_splits.py` on the new split, to confirm val and test now agree on type composition

## de Chazal split results

Baseline and bn_folded trained on the de Chazal split (test = DS2, val = 115, 122, 207, 220, 223), seeds 42, 43, 44.
Full tables: `artifacts/dechazal/variant_comparison.md`. Mean ± std uses ddof=1. Thresholds are picked on INT8 validation.

| Variant | Float PR-AUC | INT8 PR-AUC | INT8 test F1 | INT8 FP | INT8 FN | INT8 V recall | INT8 S recall |
|---|---|---|---|---|---|---|---|
| baseline | 0.771 ± 0.111 | 0.676 ± 0.042 | 0.609 ± 0.022 | 2,156 ± 845 | 1,910 ± 221 | 0.825 ± 0.061 | 0.267 ± 0.125 |
| bn_folded | 0.771 ± 0.010 | 0.766 ± 0.007 | 0.636 ± 0.108 | 3,665 ± 3,630 | 1,208 ± 529 | 0.950 ± 0.044 | 0.430 ± 0.218 |

**bn_folded is the architecture going forward.**
- **The INT8 fix holds on DS2.** Going from float to INT8, bn_folded loses 0.005 PR-AUC; the baseline loses 0.095.
- **The old-split float gap was a single-seed artifact.** The old split had a float PR-AUC gap of 0.961 (baseline) vs 0.893 (bn_folded), measured only at seed 42. On DS2 both variants average 0.771. Baseline float is highly seed-sensitive (0.654, 0.876, 0.782), while bn_folded matches its average with about 10× less variance. Conv → BN → ReLU6 costs no float accuracy, makes training far more stable, and closes the INT8 gap.
- **Excluding record 202 is negligible.** It changes F1 by at most 0.007 in every row.

**Record 207 does not dominate validation.** Per-record validation, INT8 at each run's threshold:

| Run | Threshold | Val FP | From 207 | Val FN | From 207 | From 223 | Threshold without 207 |
|---|---|---|---|---|---|---|---|
| baseline 42 | 0.50 | 108 | 90 | 256 | 16 | 185 | 0.45 |
| baseline 43 | 0.70 | 455 | 426 | 278 | 80 | 164 | 0.65 |
| baseline 44 | 0.55 | 96 | 92 | 384 | 120 | 215 | 0.30 |
| bn_folded 42 | 0.15 | 108 | 54 | 124 | 14 | 99 | 0.15 |
| bn_folded 43 | 0.25 | 80 | 26 | 234 | 21 | 195 | 0.25 |
| bn_folded 44 | 0.30 | 103 | 84 | 224 | 13 | 187 | 0.25 |

- 207 is the largest validation false-positive source, but the totals are small, except in baseline seed 43 (426 of 455).
- For bn_folded, 207 is among the best-classified validation records (F1 0.86–0.93). Leaving it out moves the selected threshold by at most one 0.05 step.
- Validation false negatives come mostly from record 223's missed V beats.

**Threshold instability is the main remaining issue.**
- bn_folded's INT8 PR-AUC varies little across seeds (± 0.007), but its test F1 (± 0.108) and FP (± 3,630) vary a lot. Most of that spread comes from the selected threshold.
- Seed 42 picks 0.15, which gives 108 false positives on validation and 7,849 on test.
- Five validation records don't pin down an operating point that transfers to DS2. Grouped CV over DS1 is next.

**Test error sources (INT8):**
- **False negatives:** record 232 dominates every run, with 553–1,276 of its 1,381 abnormal beats missed. It holds 75% of DS2's S beats, so S recall (0.27–0.43) is largely record 232's recall. The next FN sources are 233, 228 and 200.
- **False positives:** 222 is among the top four FP sources in every run (551–1,103). The others are 212, 213, 111 and 214. In bn_folded seed 42, 212 contributes 1,780 and 213 contributes 1,643. Record 105 contributes about 130–220 per run.
- **Unverified hypothesis:** test contains normal morphologies absent from validation: 222, 212 (RBBB), 111 and 214 (LBBB). That may explain why validation false positives don't predict test false positives.

## Grouped CV results

bn_folded, patient-grouped 5-fold CV over DS1 (`scripts/train_cv.py`), seeds 42, 43, 44. The threshold is picked on pooled out-of-fold (OOF) INT8 scores. The final model trains on all 22 DS1 records for the median of the folds' best epochs and is evaluated once on DS2. Full tables: `artifacts/dechazal/cv_comparison.md`. Mean ± std uses ddof=1.

| Setup | INT8 PR-AUC | INT8 test F1 | INT8 FP | INT8 FN | se_V | se_S | Threshold |
|---|---|---|---|---|---|---|---|
| fixed val (above) | 0.766 ± 0.007 | 0.636 ± 0.108 | 3,665 ± 3,630 | 1,208 ± 529 | 0.950 ± 0.044 | 0.430 ± 0.218 | 0.15 / 0.25 / 0.30 |
| grouped CV | 0.748 ± 0.011 | 0.690 ± 0.036 | 1,366 ± 598 | 1,681 ± 177 | 0.881 ± 0.107 | 0.293 ± 0.101 | 0.50 / 0.50 / 0.50 |

**CV fixes the threshold instability.**
- All three seeds pick 0.50. It is a real peak, not a flat curve: pooled-OOF INT8 F1 is 0.737 / 0.716 / 0.741 at 0.50 and drops 0.001–0.017 one step away (0.45, 0.55). Only 1.8–2.0% of OOF scores fall in [0.45, 0.55].
- Test F1 std drops from 0.108 to 0.036 and FP std from 3,630 to 598. The cost is more FNs (1,681 vs 1,208) and lower V and S sensitivity.
- PR-AUC is 0.018 lower than the fixed-val runs. The final model has no early stopping on a validation set, and its epoch count varies (28 / 16 / 26). The fold best epochs range from 5 to 56. Seed 43 (16 epochs) has the lowest PR-AUC (0.740), but three seeds can't separate an epoch effect from seed noise.
- Excluding record 202 changes F1 by at most 0.002.

**DS2 results depend strongly on which patients are in training.** Each fold model is trained on about 4/5 of DS1. On DS2 (diagnostic only, never used for a choice), fold models span PR-AUC 0.548–0.870, F1 0.463–0.750, FP 74–862 and FN 1,749–3,510. The final models (0.740–0.761) sit inside that range.

**S beats from unseen patients are almost never detected.**
- Pooled OOF S recall over DS1 (815 S beats, 201 excluded) is 0.108 / 0.080 / 0.093 (88 / 65 / 76 detected).
- Record 209 (383 A beats) is the largest OOF FN source in every seed: 369 / 369 / 378 of its 384 abnormal beats are missed. 207, 223 and 215 follow.
- Per fold, OOF S recall is 0.000–0.310, with one outlier at 0.667 (seed 42, fold 3: 220/208/230/115/114).
- This weakens the record-232 hypothesis. If 232 were the only problem, held-out DS1 S beats would be detected. Record 232's DS2 A-beat recall varies by seed (710 / 247 / 158 of 1,381 detected), and so does the S recall on the remaining 455 DS2 S beats: 0.086 / 0.488 / 0.523. The excl-232 figures are derived as se_S × 1,836 minus 232's TP, assuming all 232 abnormal beats are S. The record-232 diagnosis should compute them directly.

**Test error sources (final INT8 model):**
- **False negatives:** 232 contributes 671 / 1,134 / 1,223 (36% / 75% / 73% of FNs). Next are 228 (276 of 365, seed 42 only), 233, 222 and 200 (80–104 of 856).
- **False positives:** 222 is a top-three source in every seed: 203 / 712 / 491 (8.9% / 31.3% / 21.6% of its normal beats). LBBB records also contribute: 214 (282 / 412 in seeds 42 and 43) and 111 (10 / 330 / 121). In seed 42, record 212 (RBBB) is the largest source at 684 (54%). Record 105 contributes 57–122.
- **OOF false positives** come from 203, 114, 230, 215 and 208. None of these are bundle-branch-block records, so OOF FPs still don't predict the DS2 sources (222, 212, 214, 111).

## Stage 1: S-beat and FP diagnosis

These results use no training. They come from the grouped-CV bn_folded runs (seeds 42, 43, 44) and `scripts/diagnose_s_beats.py`. Full tables are in `artifacts/dechazal/stage1/step*.md`. Every input to a Stage 2 decision is DS1 out-of-fold (OOF); the DS2 rows are descriptive. Before any analysis the script checked three things: the recomputed R-R features equal `build_dataset`'s `X_rr` beat for beat, the OOF rows line up with `oof_predictions.npz`, and DS2 per-record FP/FN match each run's `per_record_metrics.csv`.

### Step 0: the R-R features are computed across non-beat annotations

`extract_beats_from_record` takes R-R intervals between consecutive annotations of any kind. MIT-BIH's `.atr` files also contain rhythm changes (`+`), noise (`~`), artifacts (`|`, `x`), flutter waves (`!`) and comments (`"`). A beat counts as affected when any of its 5 R-R features differs from the beat-only computation.

| Split | N affected | S affected | V affected | Median rr_ratio error (N / S / V) | p90 rr_ratio error (N / S / V) |
|---|---|---|---|---|---|
| DS1 | 5,956 / 45,834 (13.0%) | 268 / 943 (28.4%) | 1,207 / 3,788 (31.9%) | 0.114 / 0.139 / 0.119 | 0.417 / 0.473 / 0.442 |
| DS2 | 6,008 / 44,232 (13.6%) | 377 / 1,836 (20.5%) | 1,071 / 3,220 (33.3%) | 0.126 / 0.103 / 0.128 | 0.389 / 0.342 / 0.440 |

Errors are relative, |all-annotation − beat-only| / beat-only, over affected beats.

- **Most of the error enters through the 10-interval lookback.** The median pre_rr error among affected beats is 0. Only 772 N, 28 S and 179 V beats in DS1 have a non-beat annotation directly before them.
- **Abnormal beats are hit about twice as often as normal ones.** Rhythm annotations cluster at arrhythmia episodes.
- **The worst records:** 200 (51.9% of beats), 230 (50.6%), 119 (44.3%) and 222 (43.6%). In 207, 472 ventricular-flutter wave annotations (`!`) give E beats an rr_ratio of 3.28 where the beat-only value is 0.21. In 231, 427 comment annotations affect 34% of beats.
- **Fixing it improves R-R-only S-vs-N separation** (step 2b, current 5 features). Logistic regression: pooled ROC-AUC 0.916 → 0.929, PR-AUC 0.166 → 0.240. Gradient boosting: PR-AUC 0.462 → 0.499, while ROC-AUC goes 0.934 → 0.929. Single-feature `rr_ratio`: pooled AUC 0.775 → 0.814.
- **Training and deployment don't match.** The firmware will compute R-R from Pan-Tompkins detections, which contain beats only. So the deployed model would get beat-only R-R features while being trained on all-annotation ones.

### Step 1: within most patients the model ranks S beats correctly, but their scores are too low

| OOF INT8 (mean ± std over seeds) | ROC-AUC | PR-AUC | Recall at t = 0.50 |
|---|---|---|---|
| S vs N, pooled | 0.771 ± 0.060 | 0.075 ± 0.028 | 0.094 ± 0.014 |
| V vs N, pooled | 0.966 ± 0.003 | 0.860 ± 0.010 | 0.772 ± 0.007 |

Float gives the same numbers (S vs N ROC-AUC 0.772), so quantization isn't the cause.

**Within each patient, S vs. that patient's own N beats (INT8):**

| Record | S beats | ROC-AUC | S recall at t | That patient's N above t |
|---|---|---|---|---|
| 207 | 106 | 0.982 ± 0.007 | 0.053 ± 0.068 | 0.009 |
| 220 | 94 | 0.982 ± 0.011 | 0.323 ± 0.358 | 0.001 |
| 223 | 73 | 0.965 ± 0.019 | 0.037 ± 0.063 | 0.000 |
| 118 | 96 | 0.922 ± 0.069 | 0.181 ± 0.158 | 0.002 |
| 209 | 383 | 0.806 ± 0.198 | 0.029 ± 0.014 | 0.001 |
| 124 | 31 | 0.572 ± 0.016 | 0.000 | 0.000 |

- In four of six patients, the model ranks S above that patient's own normal beats (AUC 0.92–0.98). It still detects almost none of them.
- **S scores sit in the normal tail.** S beats have a median score of 0.233 and a 90th percentile of 0.499. Normal beats have a 90th percentile of 0.273 and a 99th of 0.526. V beats have a median of 0.728.
- **S scores are too low in absolute terms and overlap other patients' normal tails.** This isn't the threshold: the threshold sits at a real F1 peak dominated by V, and no single threshold can separate S from N across patients when pooled PR-AUC is 0.075.
- **209 and 124 are different.** There the model's ranking is also weak: 209 is unstable across seeds (0.583 / 0.869 / 0.964 in step 2b's comparison), and 124 is near chance.

### Step 2: the S information is in the R-R inputs, but the CNN doesn't use it

These are R-R-only S-vs-N classifiers under the same grouped folds: 201 always trains, N is capped at 600 per record, V beats are dropped, and the same beats as the CNN are used. All rows are OOF ROC-AUC.

| Source | Pooled | 118 | 124 | 207 | 209 | 220 | 223 | Pooled PR-AUC |
|---|---|---|---|---|---|---|---|---|
| logreg, current 5 features | 0.916 | 0.982 | 0.812 | 0.988 | 0.981 | 0.988 | 0.980 | 0.166 |
| logreg, 5 beat-only features | 0.929 | 0.996 | 0.836 | 0.989 | 0.992 | 0.993 | 0.996 | 0.240 |
| hgb, current 5 features | 0.934 | 0.998 | 0.474 | 0.846 | 0.995 | 0.970 | 0.974 | 0.462 |
| CNN INT8, seeds 42 / 43 / 44 | 0.781 / 0.707 / 0.826 | 0.843 / 0.964 / 0.960 | 0.569 / 0.589 / 0.558 | 0.975 / 0.983 / 0.988 | 0.583 / 0.869 / 0.964 | 0.994 / 0.974 / 0.977 | 0.959 / 0.951 / 0.987 | 0.078 / 0.045 / 0.101 |

- **A logistic regression on the CNN's own 5 R-R inputs beats the CNN on S.** That holds even with the annotation bug: pooled ROC-AUC 0.916 vs. 0.707–0.826, PR-AUC 0.166 vs. 0.045–0.101. Gradient boosting reaches PR-AUC 0.462. On 209, logreg gets 0.981.
- **So for S, the limit is not missing input information.**
- **Caveat:** the baselines are trained on S vs. N with balanced class weights. The CNN is trained on abnormal vs. normal, where V is 82% of train abnormals and focal alpha = 0.25 weights abnormal beats at 0.25. This step therefore shows that the information exists. It doesn't yet separate the objective from the architecture (an underused R-R branch). Step 3 addresses that.

**The median-based ratio doesn't help.**
- In the 5-feature sets, swapping the mean for the median of the same 10-interval window changes pooled ROC-AUC by +0.002 (logreg) and −0.006 (hgb). Alone, the two are similar: 0.722 for the median vs. 0.727 for the mean.
- **The 90th percentile and the max are worse.** Pooled, alone: 0.699 and 0.679. Within 232: 0.912 and 0.897.
- **232 isn't a masking case (DS2, descriptive).**
  - Its A beats are already separated from its own normal beats by the mean-based `rr_ratio`: within-patient AUC 0.973, or 0.992 beat-only.
  - Their `rr_ratio` (median 0.745, IQR 0.666–0.839) is inside the DS1 S range (pooled DS1 S median 0.883).
  - What's unusual in 232 is its normal beats: median `rr_ratio` 1.767 and `pre_post_ratio` 2.384. These are the long pauses of sinus bradycardia (the record's only rhythm annotation is `(SBR`).
  - So 232's misses aren't explained by unusual R-R values on its A beats.
- **Masking is real in 209, and a longer window fixes it, not the median.**
  - 209's S beats come in SVTA runs (10 `(SVTA` rhythm annotations). The runs fill the 10-interval window, so their `rr_ratio` median is 0.950, barely premature.
  - With a 30-interval mean the median drops to 0.825, and 209's single-feature AUC rises from 0.756 to 0.897. The median of 10 gives 0.731, because a run longer than half the window defeats a median too.
  - Pooled single-feature AUC: mean of 30 gives 0.849, vs. 0.727 for the mean of 10. Inside the 5-feature set the gain is small (0.916 → 0.923).

### Step 3: the CNN uses R-R timing for S and shape for V

Each held-out fold is re-scored by its own INT8 fold model after shuffling, among beats of the same record, the R-R inputs, the spectrograms, or both. Results are averaged over 3 shuffle seeds, then mean ± std over model seeds. The unshuffled scores reproduce `oof_predictions.npz` exactly.

| Pooled OOF | Unshuffled | R-R shuffled | Spectrogram shuffled | Both shuffled |
|---|---|---|---|---|
| S vs N ROC-AUC | 0.771 ± 0.060 | 0.621 ± 0.067 | 0.652 ± 0.106 | 0.482 ± 0.080 |
| V vs N ROC-AUC | 0.966 ± 0.003 | 0.891 ± 0.022 | 0.769 ± 0.052 | 0.554 ± 0.046 |
| S mean score | 0.263 | 0.180 | 0.205 | 0.134 |
| V share above t | 0.772 | 0.556 | 0.249 | 0.170 |
| N share above t | 0.012 | 0.015 | 0.040 | 0.047 |

**Within patient, S vs. own N, change in ROC-AUC:**

| Record | Unshuffled | R-R shuffled | Spectrogram shuffled |
|---|---|---|---|
| 118 | 0.922 | −0.386 ± 0.103 | +0.018 ± 0.076 |
| 207 | 0.982 | −0.347 ± 0.250 | −0.109 ± 0.047 |
| 223 | 0.965 | −0.329 ± 0.072 | −0.102 ± 0.032 |
| 220 | 0.982 | −0.074 ± 0.048 | −0.070 ± 0.046 |
| 209 | 0.806 | −0.065 ± 0.028 | −0.117 ± 0.181 |
| 124 | 0.572 | −0.031 ± 0.041 | −0.043 ± 0.040 |

- **The R-R branch is not ignored.** Shuffling R-R costs S 0.151 ± 0.024 pooled AUC and lowers the mean S score from 0.263 to 0.180. In 118, 207 and 223, S ranking comes mostly from timing: shuffling R-R costs 0.33–0.39 AUC, while shuffling the spectrogram changes it by −0.11 to +0.02.
- **V detection is mostly shape.** Shuffling the spectrogram drops V recall at t from 0.772 to 0.249; shuffling R-R drops it to 0.556. Shape is also what keeps normal beats low: with the spectrogram shuffled, the N share above t goes from 0.012 to 0.040.
- **220 uses both cues redundantly.** Each shuffle alone costs about 0.07, both together 0.475.
- **209 leans on shape (−0.117) more than timing (−0.065).** This fits step 2: its SVTA runs mask prematurity in the 10-interval `rr_ratio`.
- **124 is at chance under every condition.** Its 31 S beats (29 `J`) are separable by neither cue in this model.
- **Shuffling both drops within-patient S-vs-N AUC to 0.500–0.522,** the sanity floor.

**What Stage 1 shows together:**
- The CNN reads the R-R inputs and uses them to rank S beats within a patient (step 3).
- The inputs carry enough information to separate S from N across patients (step 2: logreg pooled AUC 0.916).
- Yet the CNN's S scores stay low in absolute terms, inside other patients' normal tail (step 1: median 0.233).
- So the remaining gap points at how strongly training pushes S beats toward "abnormal": the training objective (a binary label where V is 82% of abnormals, plus focal alpha = 0.25). Missing input information and an ignored R-R branch are ruled out as the main cause.
- Two caveats:
  - The CNN's pooled S ranking (0.771) is still below the R-R-only baseline's. Part of the gap may be how the R-R features are represented (raw seconds and ratios, unnormalized, 10-interval window), not only the objective.
  - The R-R bug (step 0) affects all of these numbers. They are measured on the current, buggy inputs.

## Stage 2 plan

Fixes are ordered from most fundamental to least: input correctness → objective → input representation → architecture → error re-check. Each step's result sets the baseline for the next.

**Rules for every step:**
- One change at a time.
- Each change is retrained under grouped CV (`train_cv.py`) with seeds 42, 43, 44. From step 3 on, seeds 42–46, the reference included ("Step 3 design").
- Decisions use only OOF per-class (S vs N, V vs N) ROC-AUC and PR-AUC. DS2 results are reported and never used for a choice.
- A change counts only if its gain is larger than the measured seed-to-seed spread.
- The decision table is `scripts/compare_oof.py`, run with the previous step's runs as the reference. Its INT8 rows decide, since INT8 is what's deployed; float rows are shown alongside.

**Step 1: beat-only R-R intervals.**
- Change: `extract_beats_from_record` computes R-R between consecutive beat annotations only (step 0), with tests.
- Retrain the CV baseline: binary bn_folded, current focal loss (gamma 2, alpha 0.25), seeds 42–44.

**Step 1b: read MLII by signal name.**
- Added after step 1 (see "Stage 2 step 1 results"): record 114 stores V5 in channel 0, and `build_dataset` read channel 0.
- Change: `build_dataset` selects the `MLII` channel by name, and a test checks every DS1/DS2 record.
- Retrain the same CV baseline. That run becomes the baseline for step 2a.

**Step 2a: separate class structure from weighting.** Binary vs. N/S/V multiclass under two weightings, with focal gamma = 2 in every run:

| Weighting | Binary | Multiclass |
|---|---|---|
| unweighted | no alpha | no class weights |
| matched | alpha 0.25 (the step-1 baseline) | N 0.75 / S 0.25 / V 0.25 |

- Binary and multiclass are compared within each pair.
- **Reading the result:** if multiclass wins under both weightings, the benefit is structural. If it wins under only one, structure and weighting interact.
- **Multiclass is N/S/V only:** F and Q are still dropped. The README must say so wherever results are compared with the literature.
- The threshold runs on `abnormal_score` (1 − P(N)), so the CV pipeline is unchanged.
- **Implementation choices (agreed before the runs):**
  - The binary-matched cell reuses the step 1b runs. A test pins the binary model's initial weights at seed 42 to the pre-2a builder's.
  - "No alpha" means weight 1 on both classes, not alpha = 0.5. Alpha 0.5 would halve the data loss against the fixed L2 penalty.
  - Decisions use OOF per-class AUC on `abnormal_score` for both models. AUCs on P(S) and P(V) are descriptive only.
  - A multiclass beat is called N unless 1 − P(N) > threshold, otherwise the likelier of S and V. Se and +P count that call, so an S beat called V is an S miss. S→V and V→S counts are reported.
  - The INT8 − float gap of each decision metric is reported for the multiclass runs, as for binary.
- **Final-model calibration is deferred until after Stage 2.** Step 2a decides from OOF results only, so the final-model procedure ("Required before deployment" below) doesn't affect the decision.

**Step 2b: balanced class weights.**
- Multiclass with inverse-frequency class weights, compared with both 2a N/S/V runs. The full design, fixed before any 2b run, is in "Stage 2 step 2a results", "Step 2b design".
- Once a multiclass model exists, +P for S and V is reported alongside Se.
- **Normalize the weights** so that their mean, weighted by class frequency in the training data, is 1 (not implemented yet).
  - 2b compares weighted with unweighted losses. Raw inverse-frequency weights would change the data loss's overall scale, and with it the balance against L2.
  - Normalizing keeps that scale fixed, so only the class balance changes.

**Step 3: R-R representation, only if a gap remains after step 2.** A gap remains, so step 3 runs. The full design, fixed before any step 3 run, is in "Stage 2 step 2b results", "Step 3 design".
- 3a: 30-interval lookback window.
- 3b: global standardization (`--normalize-rr`), on top of the 3a winner or nsv_matched.
- Afterwards: decide whether the SVDB/INCART data work starts before steps 4 and 5.
- The median-based ratio is dropped (step 2 of Stage 1).
- **Outcome:** 3a had no winner, and 3b won ("Stage 2 step 3b results"). Everything after step 3 follows "Remaining Stage 2 plan", which replaces steps 4 and 5 below and the post-step-3 decision point.

**Step 4: global average pooling instead of Flatten.**
- Judged on per-class AUC and model size.
- Flatten → Dense(64) holds 197,184 of the model's ~202.2k parameters: 3,072 spectrogram features (16 × 6 × 32) plus 8 R-R features, times 64.

**Step 5: re-check false positives.**
- **Re-measure after steps 1–2:** AF/flutter normal-beat false positives (222, 219, 202 on DS2; 203 in DS1 OOF).
- **Known limitations:**
  - Wide-QRS false positives: there are only 4 bundle-branch-block patients in DS1.
  - Record 124's junctional (`J`) beats: neither cue separates them.

**Parked:**
- Pan-Tompkins R-peaks. Also check what the detector emits across record 207's flutter episodes (see "Stage 2 item 1").
- DS2 sensitivity analysis
- pruning
- firmware header regeneration
- calibration sweep
- fair QAT
- more training data from other PhysioNet databases (below)
- the training normal-beat cap: cap vs. no cap, and random vs. first-N sampling under the cap (below)
- nested validation, the fix for early stopping on the held-out fold (below)
- patient-relative R-R features (relative to each patient's recent rhythm): was item 2 of "Remaining Stage 2 plan"; dropped before any run (see "Stage 2 items 2 and 3: dropped before any run").
- stabilized GAP: find out why the BatchNorm running statistics don't match the trained weights, fix that, and check stability on training beats before any comparison (see "Stage 2 item 4 results").
- robust scaling of the R-R features (median/IQR instead of mean/std): was item 3 of "Remaining Stage 2 plan"; no longer relevant after item 1, so skipped (same section).

**Known limitation: early stopping on the held-out fold.** This affects every OOF result, Stage 2 included.
- In grouped CV (`train_cv.py`), each fold model early-stops on its held-out fold, with best weights restored. Those same held-out beats become its OOF predictions.
- So each fold model's stopping epoch is chosen on the patients it is then scored on. That makes the OOF metrics optimistic, by an amount not measured.
- Comparisons between runs are fairer when the runs share a stopping criterion, since the bias then acts on all of them alike. That is why nsv_balanced stops on the unweighted val loss ("Step 2b design").
- **Fix, parked until after Stage 2: nested validation.** An inner, patient-grouped split inside each fold's training records would choose the stopping epoch. The held-out fold would then be used only for scoring.

**Parked idea: how the training cap samples normal beats.** Not changed in Stage 2.
- **Current behavior:** training keeps the first 600 N beats of each DS1 record in annotation order (`--max-normal-per-record-train`, `extract_beats_from_record`). Evaluation (OOF, DS2, val) is uncapped.
- **Every DS1 record hits the cap.** Each has 1,507–3,195 N-class annotations (`SYMBOL_MAP` class 0, before the window and R-R-neighbor rules), so the cap keeps about 19–40% of them. The 600th falls between minute 5.6 (215) and minute 12.5 (124) of the 30-minute recording, with a median of 8.2. So training normals come only from the start of each record.
- **Two questions, parked together:**
  - cap vs. no cap
  - under the cap, random vs. first-N sampling
- **What this affects:** training representativeness only. The evaluation numbers already cover every beat, so they're unaffected.

**Parked idea: add training data from other PhysioNet databases.** Not implemented.
- **Why:** DS1 has only 22 patients, so no single validation group is representative, and fold models vary a lot with the patients they train on.
  - Only 2 of the 22 are LBBB patients (109, 207).
  - Record 209 holds 383 of DS1's 944 S beats (41%), counted over all annotations.
  - Fold-model DS2 PR-AUC (diagnostic only, `folds.json`) ranges from 0.548 to 0.870 in the pre-fix runs, and from 0.683 to 0.873 in step 1.
- **Candidates:**
  - MIT-BIH Supraventricular Arrhythmia Database (SVDB): 78 recordings, rich in S beats, 128 Hz.
  - St. Petersburg INCART: 75 recordings from 32 patients, 12-lead, 257 Hz.
- **Rule:** the new data goes into training only. DS2 stays the untouched test set, so results stay comparable with de Chazal-split papers.
- **Work needed:**
  - Resample to 360 Hz.
  - Pick the lead closest to MLII: SVDB's leads differ, and INCART would use lead II. Add a test, like the step 1b MLII check.
  - Check that the annotation symbols map to the AAMI classes correctly (`SYMBOL_MAP`, `AAMI_CLASSES`).
  - Group CV folds by patient, since INCART has several recordings per patient.
- **When:** after the Stage 2 experiments, so there is a DS1-only baseline to compare against.
- **Success test:** pooled OOF S-beat PR-AUC (S vs. N) improves by more than the seed spread (seeds 42–44; 42–46 if the work follows step 3, see "Step 3 design").
  - Also recorded, but not pass/fail: S recall at the operating point that gives 0.90 overall abnormal recall on the pooled OOF scores. `compare_oof.py` doesn't report this yet; it reports S recall at the selected threshold.
  - The OOF pool stays the DS1 records; external recordings are only ever in training.
  - Decisions come from OOF results (`compare_oof.py`, INT8 rows), never DS2.

**Required before deployment (not yet fixed): the final-model procedure.**
- This covers the final model's epoch count (the median of the folds' best epochs, which range from 4 to 56 across the pre-fix and step 1 runs) and carrying the pooled-OOF threshold over to it.
- In step 1, seed 44's final model produced 12,917 DS2 FPs at its OOF threshold of 0.40, while seeds 42 and 43 produced 96 and 300 (see "Stage 2 step 1 results").
- OOF-based decisions are unaffected: they compare fold models scored on held-out patients. The deployable model, a single final model plus a transferred threshold, is not yet reliable.
- Stage 2 continues on OOF decisions. This must be fixed before any model is exported to firmware.

### Step 4: false positives on DS1 OOF are not wide-QRS; on DS2 they have two sources

- **OOF, INT8, at t = 0.50:**
  - L beats: 24.0 ± 13.9 FP of 3,947 (0.6%).
  - R beats: 4.7 ± 4.7 of 3,779 (0.1%).
  - N beats: 510.7 ± 89.9 of 36,452 (1.4%).
  - Every fold model trains on 1–2 LBBB patients (515–1,115 beats) and 2–3 RBBB patients (683–1,283 beats).
- **DS2, final models (descriptive).** Seeds 42 / 43 / 44, FP / normal beats of that symbol:

| Source | Record | Symbol | FP, seeds 42 / 43 / 44 | Total |
|---|---|---|---|---|
| Wide QRS | 212 | R | 684 / 78 / 2 | 1,825 |
| Wide QRS | 214 | L | 282 / 412 / 12 | 2,001 |
| Wide QRS | 111 | L | 10 / 330 / 121 | 2,122 |
| AF/flutter | 222 | N | 203 / 706 / 479 | 2,060 |
| AF/flutter | 219 | N | 0 / 190 / 4 | 2,081 |
| AF/flutter | 202 | N | 1 / 93 / 2 | 2,060 |
| Noise | 105 | N | 57 / 113 / 122 | 2,525 |

  Rhythm annotations: 222 has AFIB 24, AFL 42 and NOD 31; 219 has AFIB 10; 202 has AFIB 4 and AFL 1. 105 has 88 noise annotations (`~`).

- **Wide-QRS false positives depend heavily on the seed.** For example, 214 has 282 / 412 / 12, even though every fold model handles DS1's L and R beats. This looks like generalization variance across a few bundle-branch-block patients (4 in DS1), not missing coverage.
- **The AF/flutter normal beats are an R-R problem, not a shape problem.** An irregular rhythm makes normal beats look premature. 222 is also one of the records most affected by the annotation bug (43.6% of beats). In DS1, 203 (AFIB 21, AFL 2) is the top OOF FP source.

## Stage 2 step 1 results: beat-only R-R

The CV baseline was retrained with beat-only R-R intervals (`train_cv.py --seeds 42 43 44 --artifacts-dir artifacts/dechazal/stage2/step1_beat_rr`). Everything else is unchanged: binary bn_folded, focal gamma 2 / alpha 0.25. The pre-fix runs are `artifacts/dechazal/cv/`. The OOF pool shrinks from 48,605 to 48,596 beats: 9 normal beats at record edges are no longer usable.

**Decision metrics: pooled OOF, INT8, per class vs. N.** Values are seeds 42 / 43 / 44, then mean ± std.

| Metric | Pre-fix | Beat-only R-R | Gain | Exceeds the seed spread? |
|---|---|---|---|---|
| V ROC-AUC | 0.968 / 0.965 / 0.963 = 0.966 ± 0.003 | 0.976 / 0.972 / 0.972 = 0.973 ± 0.002 | +0.008 | Yes. Every new seed beats every pre-fix seed. |
| V PR-AUC | 0.865 / 0.849 / 0.868 = 0.860 ± 0.010 | 0.879 / 0.892 / 0.912 = 0.894 ± 0.016 | +0.034 | Yes. The lowest new seed (0.879) beats the highest pre-fix seed (0.868). |
| S ROC-AUC | 0.781 / 0.707 / 0.826 = 0.771 ± 0.060 | 0.795 / 0.782 / 0.793 = 0.790 ± 0.007 | +0.019 | No. The gain is smaller than the pre-fix spread (0.060), and pre-fix seed 44 (0.826) beats every new seed. The spread itself shrinks about 9×. |
| S PR-AUC | 0.078 / 0.045 / 0.101 = 0.075 ± 0.028 | 0.104 / 0.086 / 0.176 = 0.122 ± 0.048 | +0.047 | No. The gain is about the same as the new spread (0.048), and pre-fix seed 44 (0.101) beats new seed 43 (0.086). |

Full table: `artifacts/dechazal/stage2/step1_beat_rr/oof_comparison.md` (`compare_oof.py`). The float AUCs agree with INT8 to within 0.018; the largest gap is seed 43's S PR-AUC, 0.104 float vs. 0.086 INT8. That gap matters for one metric. On float, the S PR-AUC gain does exceed the spread: +0.053 vs. 0.040, with seeds separated, since the lowest new seed (0.104) beats the highest pre-fix seed (0.100). On INT8 it doesn't. The INT8 rows decide.

- **Verdict under the Stage 2 rules:**
  - The fix gives a real V gain.
  - S doesn't improve by more than the seed noise. The S gap is still open, so step 2 goes ahead as planned.
  - The fix stays in regardless, because it corrects an input bug. This run is the baseline for step 2a.
- **Per-record S ranking (OOF INT8 ROC-AUC, seeds 42 / 43 / 44):**
  - 118: 0.992 / 0.978 / 0.999 (pre-fix 0.843 / 0.964 / 0.960)
  - 207: 0.995 / 0.987 / 0.992
  - 223: 0.978 / 0.992 / 0.990
  - 220: 0.846 / 0.914 / 0.983 (pre-fix 0.994 / 0.974 / 0.977)
  - 209 is still unstable from seed to seed: 0.853 / 0.859 / 0.577 (pre-fix 0.583 / 0.869 / 0.964).
  - 124 is still near chance: 0.630 / 0.510 / 0.664.

**At the selected threshold (OOF INT8; descriptive, not decision metrics):**
- The threshold is no longer the same for every seed: it is 0.50 / 0.55 / 0.40 (pre-fix: 0.50 for all three).
- **FN side:**
  - S recall: 0.238 / 0.103 / 0.371 = 0.237 ± 0.134 (pre-fix 0.094 ± 0.014).
  - V recall: 0.853 ± 0.024 (pre-fix 0.772 ± 0.007).
  - Median S score: 0.279 ± 0.052 (pre-fix 0.233 ± 0.033).
- **FP side:**
  - FP rate on N beats: 0.016 ± 0.006 (pre-fix 0.012 ± 0.002).
  - Total OOF FPs: 985 / 447 / 687 (pre-fix 537 / 638 / 443).
  - Top sources: 203 (AF/flutter) with 493 / 366 / 411 (pre-fix 225 / 152 / 65), and 114 with 418 / ≤7 / 182 (pre-fix 105 / 149 / 286).

**DS2, final models (reported, never used for a choice):**
- INT8 PR-AUC 0.925 / 0.770 / 0.777 = 0.824 ± 0.087 (pre-fix 0.748 ± 0.011).
- F1 0.716 / 0.753 / 0.429 = 0.633 ± 0.177 (pre-fix 0.690 ± 0.036).
- S sensitivity 0.190 / 0.132 / 0.974; V sensitivity 0.784 / 0.929 / 0.969.
- **Seed 44 collapses at its OOF threshold.** It produces 12,917 FPs at t = 0.40:
  - wide QRS: 212 (R) 1,863, 214 (L) 1,753, 111 (L) 746
  - AF/flutter: 222 1,305, 219 844, 202 679
  - noise: 105 155
- **Seeds 42 and 43 have few FPs:** 96 and 300.
  - 222: 83 / 239
  - 105: 10 / 37
  - Wide QRS: 212, 214 and 111 together 2 / 13
- **DS2 variance went up, not down.** OOF-to-DS2 threshold transfer is fragile: a threshold 0.10 lower, plus a final model trained for a different epoch count (23), turned a ranking with ROC-AUC 0.953 into 12,917 FPs. This ties into the parked final-model epoch-count item. It's recorded here and not acted on, because DS2 is never used for a choice.

**New input finding: record 114's leads are swapped.**
- `build_dataset` uses `p_signal[:, 0]` as MLII. In record 114, channel 0 is V5 and channel 1 is MLII.
- It is the only such record among DS1 and DS2; 102 and 104 are the others in MIT-BIH, and they are excluded as paced.
- 114 is a top OOF FP source in both the pre-fix and the beat-only runs (counts above).
- Like the R-R bug, this is an input-correctness issue. It is not fixed in step 1 (one change per step); it becomes step 1b.

## Stage 2 step 1b results: MLII by signal name

The CV baseline was retrained with record 114 read from its MLII channel (`train_cv.py --seeds 42 43 44 --artifacts-dir artifacts/dechazal/stage2/step1b_mlii`). Everything else matches step 1: beat-only R-R, binary bn_folded, focal gamma 2 / alpha 0.25. The OOF pool is the same 48,596 beats. Only record 114's 1,873 DS1 spectrograms changed (all of them).

**Decision metrics: pooled OOF, INT8, per class vs. N.** Values are seeds 42 / 43 / 44, then mean ± std. The full table is `artifacts/dechazal/stage2/step1b_mlii/oof_comparison.md`, with step 1 as the reference.

| Metric | Step 1 | Step 1b | Gain | Exceeds the seed spread? |
|---|---|---|---|---|
| S ROC-AUC | 0.795 / 0.782 / 0.793 = 0.790 ± 0.007 | 0.772 / 0.842 / 0.788 = 0.801 ± 0.037 | +0.011 | No (spread 0.037) |
| S PR-AUC | 0.104 / 0.086 / 0.176 = 0.122 ± 0.048 | 0.096 / 0.151 / 0.232 = 0.160 ± 0.068 | +0.038 | No (spread 0.068) |
| V ROC-AUC | 0.976 / 0.972 / 0.972 = 0.973 ± 0.002 | 0.975 / 0.973 / 0.984 = 0.977 ± 0.006 | +0.004 | No (spread 0.006) |
| V PR-AUC | 0.879 / 0.892 / 0.912 = 0.894 ± 0.016 | 0.889 / 0.914 / 0.939 = 0.914 ± 0.025 | +0.020 | No (spread 0.025) |

No float row exceeds the spread either.

- **Verdict under the Stage 2 rules:**
  - No pooled gain exceeds the seed spread. That is expected, since one record of 21 in the OOF pool changed.
  - The fix stays in regardless, because it corrects an input bug. This run is the baseline for step 2a.
  - The S gap is still open.
- **Record 114 is fixed** (OOF INT8, at each run's threshold, seeds 42 / 43 / 44):
  - **FP side:** normal-beat false positives in 114 fall from 418 / 0 / 182 to 0 / 0 / 0, out of 1,818.
  - **FN side:** for its 43 V beats, V-vs-N ROC-AUC rises from 0.857 / 0.542 / 0.730 to 0.978 / 1.000 / 0.966, and V recall from 0.814 / 0.000 / 0.465 to 0.674 / 1.000 / 0.744.
  - Under the swapped lead, 114's V beats were barely separable from its normal beats for seed 43.
- **Per-record S ranking (OOF INT8 ROC-AUC):** 118, 207 and 223 stay at 0.928–0.999, and 124 stays near chance (0.555–0.697). 209 is 0.809 / 0.814 / 0.708, against step 1's 0.853 / 0.859 / 0.577.

**At the selected threshold (OOF INT8; descriptive):**
- The threshold is 0.45 for every seed (step 1: 0.50 / 0.55 / 0.40).
- **FN side:**
  - S recall: 0.177 / 0.156 / 0.387 = 0.240 ± 0.128 (step 1: 0.237 ± 0.134).
  - V recall: 0.852 ± 0.034.
  - Median S score: 0.310 ± 0.067.
- **FP side:**
  - FP rate on N beats: 0.010 ± 0.004 (step 1: 0.016 ± 0.006).
  - Total OOF FPs: 603 / 235 / 529 (step 1: 985 / 447 / 687).
  - 203 (AF/flutter) is now the only large source: 487 / 170 / 330.

**DS2, final models (reported, never used for a choice):**
- INT8 PR-AUC 0.821 / 0.820 / 0.809 = 0.817 ± 0.007 (step 1: 0.824 ± 0.087).
- F1 0.736 / 0.780 / 0.747 = 0.754 ± 0.023 (step 1: 0.633 ± 0.177).
- FP / FN: 739 / 1,679, 485 / 1,513 and 1,051 / 1,415.
- S sensitivity 0.301 / 0.304 / 0.371; V sensitivity 0.877 / 0.927 / 0.919.
- **No seed collapses this time.**
  - AF/flutter normal beats are now the main FP source: 222 gives 551 / 322 / 545, 219 gives 25 / 4 / 193, and 202 gives 15 / 60 / 167.
  - Wide-QRS FPs (212, 214 and 111 combined) are 38 / 58 / 28.
  - Noise (105): 99 / 37 / 33.
- **The deployment requirement still stands.** One set of three seeds without a collapse doesn't show that the final-model procedure is reliable.
  - Final epochs were 13 / 15 / 26.
  - Fold best epochs now go as low as 1 (seed 43, fold 0: `[1, 22, 24, 15, 11]`).

## Stage 2 step 2a results: binary vs. N/S/V

Binary and N/S/V multiclass models were trained under two weightings, with focal gamma 2 throughout (`train_cv.py --seeds 42 43 44`). Everything else matches step 1b: beat-only R-R, MLII by name, bn_folded.

| Weighting | Binary | N/S/V |
|---|---|---|
| unweighted | `--loss-weights none`, in `stage2/step2a_binary_unweighted` | `--classes nsv --loss-weights none`, in `stage2/step2a_nsv_unweighted` |
| matched | alpha 0.25: the step 1b runs, `stage2/step1b_mlii` | N 0.75 / S 0.25 / V 0.25: `--classes nsv`, in `stage2/step2a_nsv_matched` |

- The binary-matched cell reuses step 1b. A test pins the binary model's seed-42 initial weights to the pre-2a builder's.
- The OOF pool is the same 48,596 beats: 44,191 N, 815 S, 3,590 V. 201 is never held out.
- The multiclass model covers N, S and V only. F and Q beats are dropped, as in the binary runs.

**Decision metrics: pooled OOF, INT8, per class vs. N.** Values are seeds 42 / 43 / 44, then mean ± std. "Exceeds" means |gain| > the larger seed std. "Separated" means every candidate seed is on the gain's side of every reference seed. Tables: `stage2/step2a_unweighted/oof_comparison.md` (reference binary_unweighted) and `stage2/step2a_matched/oof_comparison.md` (reference step 1b).

Unweighted row:

| Metric | Binary | N/S/V | Gain | Exceeds / separated |
|---|---|---|---|---|
| S ROC-AUC | 0.821 / 0.869 / 0.772 = 0.821 ± 0.049 | 0.857 / 0.832 / 0.782 = 0.824 ± 0.038 | +0.003 | no / no |
| S PR-AUC | 0.201 / 0.242 / 0.196 = 0.213 ± 0.025 | 0.213 / 0.104 / 0.115 = 0.144 ± 0.060 | −0.069 | yes / no: N/S/V seed 42 (0.213) beats binary seeds 42 and 44 |
| V ROC-AUC | 0.968 / 0.987 / 0.982 = 0.979 ± 0.010 | 0.969 / 0.971 / 0.968 = 0.969 ± 0.001 | −0.010 | yes, by under 0.001 / no |
| V PR-AUC | 0.895 / 0.936 / 0.932 = 0.921 ± 0.022 | 0.880 / 0.884 / 0.886 = 0.883 ± 0.003 | −0.038 | yes / yes: the highest N/S/V seed (0.886) is below the lowest binary seed (0.895) |

Matched row:

| Metric | Binary (step 1b) | N/S/V | Gain | Exceeds / separated |
|---|---|---|---|---|
| S ROC-AUC | 0.772 / 0.842 / 0.788 = 0.801 ± 0.037 | 0.874 / 0.828 / 0.883 = 0.862 ± 0.030 | +0.061 | yes / no: N/S/V seed 43 (0.828) is below step 1b seed 43 (0.842) |
| S PR-AUC | 0.096 / 0.151 / 0.232 = 0.160 ± 0.068 | 0.117 / 0.087 / 0.168 = 0.124 ± 0.041 | −0.036 | no / no |
| V ROC-AUC | 0.975 / 0.972 / 0.984 = 0.977 ± 0.006 | 0.973 / 0.976 / 0.982 = 0.977 ± 0.005 | −0.001 | no / no |
| V PR-AUC | 0.889 / 0.914 / 0.939 = 0.914 ± 0.025 | 0.904 / 0.899 / 0.934 = 0.912 ± 0.019 | −0.002 | no / no |

The float rows give the same verdicts. INT8 − float: the largest per-seed gap of any decision metric is 0.021 (binary unweighted, S PR-AUC). For both N/S/V runs it is at most 0.007, so the N/S/V head has no quantization gap.

- **Reading under the plan's rule:**
  - Unweighted: N/S/V is worse. The V PR-AUC loss is separated; the S PR-AUC loss exceeds the spread but isn't separated.
  - Matched: N/S/V shows no loss. Three metrics are within the spread. S ROC-AUC gains beyond the spread but isn't separated.
  - N/S/V doesn't win under both weightings, so it has no structural benefit. The two rows disagree, so class structure and weighting interact.
- **Decision: nsv_matched carries forward.** It is the reference for step 2b, and the default if 2b produces no winner. The grounds don't depend on the 2a numbers:
  - AAMI comparability. An N/S/V model gives per-class Se and +P, as reported in de Chazal-split papers; for a binary model, +P per class is undefined.
  - Only N/S/V lets the loss weight S separately from V, and S is the open gap.
  - The matched row is read as no loss against binary, not as a win.

**Descriptive (never decisive):**
- **For S, the class's own probability ranks worse than the abnormal score.** S vs. N ROC-AUC on P(S) is 0.752 ± 0.074 (unweighted) and 0.805 ± 0.074 (matched), against 0.824 and 0.862 on the abnormal score. For V, P(V) and the abnormal score agree (0.969–0.979).
- **S ↔ V mix-ups at the selected threshold:**
  - nsv_unweighted: S called V 193 / 109 / 31, V called S 88 / 75 / 153.
  - nsv_matched: S called V 44 / 13 / 101, V called S 258 / 211 / 374.
- **Per-record S ranking (OOF INT8 ROC-AUC, seeds 42 / 43 / 44):**
  - 209: nsv_matched 0.975 / 0.931 / 0.917 against step 1b's 0.809 / 0.814 / 0.708. Every N/S/V seed is above every step 1b seed.
  - 118: nsv_matched 0.384 / 0.898 / 0.984 (step 1b: 0.989 / 0.928 / 0.999); nsv_unweighted 0.956 / 0.905 / 0.564.
  - 207, 220 and 223 stay at 0.886–0.997 in every cell; 124 stays near chance (0.359–0.754).
- **At the selected threshold** (pooled-OOF INT8, F1-maximizing):
  - Thresholds: binary unweighted 0.65 / 0.60 / 0.50, nsv_unweighted 0.70 / 0.60 / 0.70, step 1b 0.45 for every seed, nsv_matched 0.65 / 0.60 / 0.50.
  - S recall (flagged abnormal): binary unweighted 0.307 ± 0.083, nsv_unweighted 0.273 ± 0.143, step 1b 0.240 ± 0.128, nsv_matched 0.188 ± 0.105.
  - FP rate on N beats: 0.010–0.013 in every cell.

**Operating points at fixed target recall** (pooled OOF, INT8, mean ± std over seeds; `oof_comparison.md`, "Operating points"). The target recall is abnormal recall (S and V beats with abnormal_score > threshold), and each threshold is the highest that reaches it. "Flagged" Se counts a beat flagged abnormal. The "call" columns (N/S/V only) use the call rule, so an S beat called V is an S miss and counts against +P_V.

| Cell | Target recall | Precision | FP | Se_S flagged | Se_V flagged | Se_S call | Se_V call | +P_S call | +P_V call |
|---|---|---|---|---|---|---|---|---|---|
| binary unweighted | 0.90 | 0.370 ± 0.111 | 7,540 ± 4,008 | 0.630 ± 0.039 | 0.963 ± 0.008 | — | — | — | — |
| nsv_unweighted | 0.90 | 0.384 ± 0.014 | 6,368 ± 383 | 0.678 ± 0.030 | 0.951 ± 0.007 | 0.426 ± 0.036 | 0.892 ± 0.015 | 0.210 ± 0.155 | 0.399 ± 0.049 |
| step 1b | 0.90 | 0.358 ± 0.077 | 7,448 ± 2,195 | 0.653 ± 0.080 | 0.958 ± 0.018 | — | — | — | — |
| nsv_matched | 0.90 | 0.468 ± 0.137 | 5,020 ± 2,693 | 0.665 ± 0.044 | 0.955 ± 0.010 | 0.463 ± 0.043 | 0.844 ± 0.006 | 0.141 ± 0.097 | 0.592 ± 0.029 |
| binary unweighted | 0.95 | 0.211 ± 0.077 | 17,417 ± 7,234 | 0.813 ± 0.041 | 0.984 ± 0.009 | — | — | — | — |
| nsv_unweighted | 0.95 | 0.191 ± 0.034 | 18,264 ± 4,433 | 0.853 ± 0.023 | 0.973 ± 0.005 | 0.593 ± 0.042 | 0.905 ± 0.017 | 0.048 ± 0.019 | 0.291 ± 0.033 |
| step 1b | 0.95 | 0.203 ± 0.046 | 17,123 ± 4,316 | 0.821 ± 0.052 | 0.981 ± 0.013 | — | — | — | — |
| nsv_matched | 0.95 | 0.270 ± 0.050 | 11,718 ± 3,295 | 0.853 ± 0.023 | 0.974 ± 0.005 | 0.640 ± 0.034 | 0.855 ± 0.003 | 0.067 ± 0.023 | 0.419 ± 0.024 |

- **FN side, at target recall 0.90:**
  - S recall is 0.63–0.68 flagged, so 32–37% of S beats are missed. Under the call rule it is 0.43–0.46, since some flagged S beats are called V.
  - V is 0.95–0.96 flagged. Under the call rule it drops to 0.84–0.89, since V beats called S count as V misses.
  - So S recall at the F1 threshold (0.19–0.31, above) understates what the models can reach, but reaching it costs precision.
- **FP side, at target recall 0.90:**
  - 5,020–7,540 N false positives, 11.4–17.1% of the 44,191 N beats, for abnormal precision 0.36–0.47.
  - +P_S is 0.14–0.21: most beats called S aren't S.
  - At target recall 0.95, FPs rise to 11,718–18,264 (26.5–41.3% of N) and +P_S falls to 0.05–0.07.
- **S is the gap on both sides,** recall and precision.
- nsv_matched has the fewest FPs and the highest precision at both target recalls, but its seed spread at 0.90 is wide (FP 2,561–7,898 by seed).

**DS2, final models (INT8, at each seed's pooled-OOF threshold; reported, never used for a choice):**

| Cell | PR-AUC | F1 | FP | FN | Se_S | +P_S | Se_V | +P_V |
|---|---|---|---|---|---|---|---|---|
| binary unweighted | 0.793 ± 0.060 | 0.678 ± 0.066 | 1,930 ± 1,327 | 1,416 ± 1,058 | 0.466 ± 0.391 | — | 0.865 ± 0.139 | — |
| nsv_unweighted | 0.789 ± 0.083 | 0.698 ± 0.097 | 1,962 ± 1,280 | 1,341 ± 388 | 0.225 ± 0.178 | 0.354 ± 0.137 | 0.887 ± 0.076 | 0.653 ± 0.161 |
| step 1b | 0.817 ± 0.007 | 0.754 ± 0.023 | 758 ± 283 | 1,536 ± 133 | 0.326 ± 0.040 | — | 0.908 ± 0.027 | — |
| nsv_matched | 0.752 ± 0.036 | 0.646 ± 0.053 | 2,022 ± 1,768 | 1,733 ± 478 | 0.108 ± 0.099 | 0.329 ± 0.053 | 0.888 ± 0.092 | 0.656 ± 0.208 |

- **nsv_matched calls 223 ± 7 of DS2's 1,836 S beats V.** Its DS2 S sensitivity is 0.108 ± 0.099.
- Every cell's DS2 numbers carry the unresolved final-model procedure (epoch count and threshold transfer; see "Required before deployment"). Final epochs in the three new 2a runs range from 9 to 28.

### Step 2b design

Fixed before any 2b run.

- **Cells:** a three-way comparison within N/S/V.
  - nsv_unweighted (from 2a)
  - nsv_matched, N 0.75 / S 0.25 / V 0.25 (from 2a)
  - nsv_balanced (new, seeds 42, 43, 44)
- **Balanced weights:**
  - Inverse class frequency in each fold's training view: after the 600-per-record normal cap, before augmentation (which duplicates every beat once and leaves the frequencies unchanged).
  - Normalized so the frequency-weighted mean weight is 1, i.e. w_c = 1 / (3 f_c). The final model uses the same rule on all of DS1.
  - Each run records its weights in `metrics.json`.
- **Decision:**
  - Primary metric: pooled-OOF INT8 S PR-AUC.
  - A cell wins only if its mean beats each other cell's by more than the larger of the two runs' seed std.
  - Guard: the winner's V PR-AUC must not fall below nsv_matched's by more than the larger seed std.
  - Step 1b is reported as a reference row, not a gate.
  - If no cell clears the rule, nsv_matched carries forward, and the result is read as evidence that loss weighting isn't the main lever for S.
  - No seeds are added after seeing the 2b results.
- **Loss scale:** the cells don't have the same data-loss scale against the fixed L2 penalty. Frequency-weighted mean weight:
  - unweighted and balanced: 1
  - matched: 0.627 / 0.618 / 0.615 / 0.620 / 0.608 in folds 0–4, and 0.618 on all of DS1

  So comparing balanced with matched changes two things at once: class balance, and loss scale (with it the relative L2 strength).
- **Early stopping: nsv_balanced stops on the unweighted validation loss.**
  - Fold models early-stop on their held-out fold, the same beats that become the OOF predictions (see "Known limitation: early stopping on the held-out fold" under "Parked").
  - With balanced weights in the val loss, S beats would dominate the stopping criterion (S weight 5.5–9.1). The balanced cell would then pick its stopping epoch by S performance on exactly the patients it is scored on, and S PR-AUC is the 2b primary metric.
  - So nsv_balanced keeps the balanced weights in its training loss, but early-stops on the unweighted focal loss plus L2 over the held-out fold. That is exactly the val_loss nsv_unweighted stopped on. `metrics.json` and `folds.json` record the monitor (`early_stopping_monitor`: `unweighted_val_loss`).
  - nsv_unweighted and nsv_matched are the existing 2a runs. Each stopped on its own val_loss: unweighted for nsv_unweighted, and N 0.75 / S 0.25 / V 0.25 for nsv_matched, which is N-dominated.
  - **Remaining asymmetry:** matched's criterion weights S at a third of N, while the unweighted criterion weights them equally. So nsv_balanced still stops on a slightly more S-sensitive criterion than nsv_matched. A 2b win also needs a win over nsv_unweighted, and that comparison uses an identical criterion, so the asymmetry alone can't produce a win.
- **Pre-declared follow-up, only if nsv_balanced wins:**
  - Train nsv_matched_normalized: the 0.75 / 0.25 / 0.25 ratios rescaled to a frequency-weighted mean of 1, seeds 42, 43, 44. It early-stops on the unweighted validation loss, like nsv_balanced.
  - Compare it with nsv_balanced under the same rule, to tell whether the gain came from class balance or from scale.
  - If nsv_balanced doesn't win, the follow-up is skipped.

Class counts in each training view (capped, before augmentation) and the balanced weights they give:

| Training view | N / S / V | Frequency | Balanced weights N / S / V |
|---|---|---|---|
| fold 0 (209, 203, 215 held out) | 11,400 / 555 / 3,179 | 0.753 / 0.037 / 0.210 | 0.443 / 9.089 / 1.587 |
| fold 1 | 10,800 / 835 / 3,058 | 0.735 / 0.057 / 0.208 | 0.453 / 5.865 / 1.602 |
| fold 2 | 10,800 / 843 / 3,148 | 0.730 / 0.057 / 0.213 | 0.457 / 5.849 / 1.566 |
| fold 3 | 10,200 / 835 / 2,752 | 0.740 / 0.061 / 0.200 | 0.451 / 5.504 / 1.670 |
| fold 4 | 10,200 / 832 / 3,213 | 0.716 / 0.058 / 0.226 | 0.466 / 5.707 / 1.478 |
| all DS1 (final model) | 13,200 / 943 / 3,788 | 0.736 / 0.053 / 0.211 | 0.453 / 6.338 / 1.578 |

Fold 0 holds out 209, 203 and 215, which carry 388 of the 943 S beats in this view, most of them from 209. So fold 0's S weight is the largest (9.1).

## Stage 2 step 2b results: balanced class weights

nsv_balanced was trained with seeds 42, 43 and 44 (`train_cv.py --classes nsv --loss-weights balanced`, in `stage2/step2b_nsv_balanced`). Each run's per-fold and final weights equal the "Step 2b design" table, its loss scale is 1, and every fold model early-stopped on the unweighted val loss. The OOF pool is the same 48,596 beats as in 2a.

**Decision metrics: pooled OOF, INT8.** Seeds 42 / 43 / 44, then mean ± std. Tables: `stage2/step2b/oof_comparison.md` (reference nsv_matched, with nsv_unweighted, nsv_balanced and step 1b) and `stage2/step2b/vs_unweighted/oof_comparison.md` (reference nsv_unweighted).

| Metric | nsv_matched | nsv_unweighted | nsv_balanced | step 1b (reference row) |
|---|---|---|---|---|
| **S PR-AUC (primary)** | 0.118 / 0.087 / 0.168 = 0.124 ± 0.041 | 0.213 / 0.104 / 0.115 = 0.144 ± 0.060 | 0.136 / 0.172 / 0.094 = 0.134 ± 0.039 | 0.096 / 0.151 / 0.232 = 0.160 ± 0.068 |
| S ROC-AUC | 0.862 ± 0.030 | 0.824 ± 0.038 | 0.808 / 0.872 / 0.783 = 0.821 ± 0.046 | 0.801 ± 0.037 |
| V PR-AUC (guard) | 0.904 / 0.899 / 0.934 = 0.912 ± 0.019 | 0.883 ± 0.003 | 0.826 / 0.879 / 0.856 = 0.853 ± 0.027 | 0.914 ± 0.025 |
| V ROC-AUC | 0.977 ± 0.005 | 0.969 ± 0.001 | 0.971 ± 0.006 | 0.977 ± 0.006 |

- **No cell clears the rule.** S PR-AUC gains, against the larger seed std of the pair:
  - balanced − matched: +0.010 (spread 0.041); balanced − unweighted: −0.010 (spread 0.060)
  - unweighted − matched: +0.020 (spread 0.060); unweighted − balanced: +0.010 (spread 0.060)
  - matched has the lowest mean, so it beats neither.
- **nsv_balanced also fails the V guard, and the loss is separated.** V PR-AUC is 0.059 below nsv_matched (spread 0.027); balanced's best seed (0.879) is below matched's worst (0.899). It is also 0.030 below nsv_unweighted (spread 0.027, separated).
- The float rows give the same verdicts. INT8 − float: the largest per-seed gap of any decision metric for nsv_balanced is 0.008 (V PR-AUC).
- **Decision (rule pre-declared in "Step 2b design"): nsv_matched carries forward.** The result is read as evidence that loss weighting isn't the main lever for S. The nsv_matched_normalized follow-up was conditional on a balanced win, so it is skipped.

**Balanced weights mainly shift scores up; they don't rank S better (descriptive).**
- Median OOF abnormal score of S beats: 0.624 ± 0.033 (balanced), against 0.337 ± 0.060 (matched) and 0.473 ± 0.135 (unweighted). The pooled-OOF thresholds move up with it: 0.75 / 0.80 / 0.85, against 0.65 / 0.60 / 0.50 for matched.
- S ranking doesn't improve: S ROC-AUC on the abnormal score is 0.821 ± 0.046, against 0.862 ± 0.030 (matched). On the class's own probability P(S) it is worse in every seed: 0.715 / 0.727 / 0.650 = 0.697 ± 0.041, against 0.805 ± 0.074 (matched) and 0.752 ± 0.074 (unweighted).
- **At each run's selected threshold:**
  - FN side: S recall (flagged abnormal) is 0.321 ± 0.086, against 0.188 ± 0.105 for matched.
  - FP side: the N false-positive rate rises to 0.023 ± 0.005, against 0.013 ± 0.004.
- **At target recall 0.90:**
  - FN side: S flagged 0.665 ± 0.037 (matched 0.665 ± 0.044), S under the call rule 0.455 ± 0.111 (matched 0.463 ± 0.043), V under the call rule 0.856 ± 0.027 (matched 0.844 ± 0.006).
  - FP side: 7,742 ± 1,941 N false positives (matched 5,020 ± 2,693), precision 0.345 ± 0.057 (matched 0.468 ± 0.137), +P_S 0.094 ± 0.012 (matched 0.141 ± 0.097), +P_V 0.421 ± 0.121 (matched 0.592 ± 0.029).
  - At target recall 0.95: 17,740 ± 5,772 FPs (matched 11,718 ± 3,295), +P_S 0.041 ± 0.014 (matched 0.067 ± 0.023).
- **S ↔ V mix-ups at the selected threshold:** S called V 175 / 14 / 107, V called S 177 / 296 / 226.
- **Per-record S ranking (OOF INT8 ROC-AUC, seeds 42 / 43 / 44):**
  - 124 falls to 0.375 / 0.566 / 0.252 (matched 0.754 / 0.512 / 0.724).
  - 209: 0.867 / 0.895 / 0.907, between matched (0.975 / 0.931 / 0.917) and step 1b (0.809 / 0.814 / 0.708).
  - 118 varies less across seeds than under matched: 0.972 / 0.818 / 0.930, against 0.384 / 0.898 / 0.984.
  - 207, 220 and 223: 0.814–0.991.

**DS2, final models (INT8, at each seed's pooled-OOF threshold; reported, never used for a choice):**

| Cell | PR-AUC | F1 | FP | FN | Se_S | +P_S | Se_V | +P_V |
|---|---|---|---|---|---|---|---|---|
| nsv_balanced | 0.786 ± 0.062 | 0.729 ± 0.003 | 1,545 ± 1,032 | 1,266 ± 611 | 0.164 ± 0.022 | 0.261 ± 0.045 | 0.915 ± 0.010 | 0.754 ± 0.198 |

- Seed 43 calls 1,012 of DS2's 1,836 S beats V (seeds 42 and 44: 182 and 105). It also has 2,736 FPs, against 931 and 967.
- Final epochs are 14 / 26 / 14. The unresolved final-model procedure applies, as in every cell.

**Where Stage 2 stands after step 2.** S PR-AUC hasn't moved beyond the seed spread in steps 1, 1b, 2a or 2b: every cell is between 0.12 and 0.16, with seed std 0.04–0.07. The gap after step 2 is large, so step 3 runs. Its design is below, fixed before any step 3 run.

### Step 3 design

Fixed before any step 3 run.

- **Cells, all N/S/V with matched weights (N 0.75 / S 0.25 / V 0.25), focal gamma 2, early stopping on their own val_loss:**
  - **nsv_matched**, the reference. Seeds 42–44 are the 2a runs. Seeds 45 and 46 are new, trained with the same configuration.
  - Directories: the reference's runs are in `stage2/step3_nsv_matched`. Its seeds 42–44 are byte-identical copies of the `stage2/step2a_nsv_matched` run dirs, so 2a's committed tables stay the 3-seed record. 3a goes to `stage2/step3a_rr30` and 3b to `stage2/step3b_rr_norm`.
  - **3a, nsv_rr30:** nsv_matched with a 30-interval R-R lookback instead of 10 (`train_cv.py --rr-lookback 30`).
  - **3b, rr_norm:** `--normalize-rr` on top of the 3a winner, or on top of nsv_matched if 3a has no winner.
- **Seeds: 42, 43, 44, 45 and 46 in every step 3 cell, the reference included.**
  - This is declared before any step 3 result, in response to the 2b observation that with 3 seeds only gains of about 0.04–0.07 in S PR-AUC can count.
  - What 5 seeds buy: the means and the spread estimate are more reliable. A real gain larger than the spread is less likely to be masked by one unlucky seed, and a 3-seed std that is small by chance (V PR-AUC for nsv_unweighted: 0.003) can't set the bar.
  - What they don't buy: the rule's bar is the seed std itself, not a standard error, so it doesn't shrink with more seeds. The smallest gain that can count stays about one seed std.
  - The added nsv_matched seeds are used only in step 3. The 2a and 2b decisions stand as made on seeds 42–44 ("No seeds are added after seeing the 2b results").
  - No seeds are added after seeing step 3 results.
- **Decision, for 3a and again for 3b:**
  - Primary metric: pooled-OOF INT8 S PR-AUC.
  - The candidate wins only if its mean beats the reference's by more than the larger of the two runs' seed std (over seeds 42–46).
  - Guard: its V PR-AUC must not fall below the reference's by more than the larger seed std.
  - `separated`, S and V ROC-AUC, the float rows, P(S) / P(V) AUCs, operating points and per-record AUCs are reported, not decisive.
  - 3a's reference is nsv_matched. 3b's reference is the cell it builds on: the 3a winner, or nsv_matched.
  - If neither 3a nor 3b wins, nsv_matched carries forward. The result is then read as evidence that R-R representation isn't the main lever for S either.
- **What 3a changes.** `local_mean_rr` becomes the mean of the 30 intervals before the beat (the window includes `pre_rr`, as with 10), and `rr_ratio` = `pre_rr` / that mean. `pre_rr`, `post_rr` and `pre_post_ratio` are unchanged.
  - The beat set doesn't change: a beat is usable if it has a beat annotation on each side, whatever the lookback. So the OOF pool stays the same 48,596 beats.
  - Near the start of a record, fewer than 30 intervals exist, and the window uses the ones available, as the 10-interval window does now.
  - Motivation: Stage 1, step 2. 209's SVTA runs fill the 10-interval window and mask prematurity. A 30-interval mean drops their median `rr_ratio` from 0.950 to 0.825 and raises pooled single-feature S-vs-N AUC from 0.727 to 0.849, but only 0.916 → 0.923 inside the 5-feature logistic regression.
- **What 3b changes.** Each R-R feature is standardized, (x − mean) / std, with statistics fitted on the training view of the model that uses them:
  - a fold model's: DS1 minus the held-out fold, after the 600-per-record normal cap and augmentation, exactly the arrays it trains on
  - the final model's: the same view of all DS1
  - The same statistics are applied to that model's held-out fold, its DS2 inputs and its INT8 calibration sample. They are never fitted on held-out or DS2 beats. Each run records them per fold and for the final model in `folds.json` / `metrics.json`.
  - A per-feature affine change could in principle be absorbed by the first Dense layer. Any effect therefore comes through optimization (initialization scale, the fixed L2 penalty, Adam step sizes) or through INT8: the R-R input is one tensor with one scale and zero point, shared by features with very different ranges (intervals in seconds, and ratios whose maximum was 8.76 in the old split's training set; see "3. R-R values outside the representable range"). The INT8 − float table is reported for 3b as for every step.

**Leakage checks for the normalization.**
- **Fitted per model, on its own training view.** Fitting once on all of DS1 would put each held-out fold's R-R distribution into the statistics of the fold model scored on it. A test checks that each fold's recorded statistics equal those fitted on its training view alone, and that the saved fold and final INT8 models, re-scored on inputs normalized with those statistics, reproduce the OOF scores and the DS2 row.
- **Global, not per-recording.** 3b does not standardize each record by its own statistics. Per-recording statistics over a 30-minute recording use beats after the one being classified, so they can't run on a device in real time. They also carry the patient's rhythm, so a record dense with S beats would shift its own mean. A causal, running per-patient version is a different experiment (`local_mean_rr` / `rr_ratio` already are one), and it isn't in step 3.
- **The statistics come from the capped view.** Training keeps 600 N per record (73% N, against 91% in the uncapped OOF pool), so the means and stds are those of the training mix, not of any patient population. That is correct for the model trained on them, but it means the firmware's statistics must be the final model's own, not recomputed from other data.
- **Not changed by step 3, recorded here for deployment:**
  - `post_rr` and `pre_post_ratio` need the next beat, so on a device every classification waits one beat. That is a latency, not a leak.
  - The band-pass filter uses `filtfilt` (zero-phase, non-causal) over the whole recording. The firmware will need a causal filter; that preprocessing mismatch is a separate, existing issue.

**What the firmware would need.**
- **If 3a wins:** a ring buffer of the last 30 beat-to-beat intervals from the on-device R-peak detector (120 bytes as floats). Until it fills, the mean runs over the intervals available, which matches the truncated window at the start of a training record.
- **If 3b wins:**
  - `rr_norm.h` (per-feature mean and std, `export.write_rr_norm_header`) from the final model's training view, generated in the same run as `model_data.h` and `threshold.h`. They are a pair: a stale `rr_norm.h` would silently shift every R-R input.
  - In `deployment_model.ino`: z = (x − mean) / std for each of the 5 features, then `quantize_float_to_int8` with the R-R input tensor's scale and zero point. Those change with the normalization and are regenerated with the model.
  - `train.py` refuses `--normalize-rr` with firmware export until the firmware applies it. That guard lifts in the same change.
- Firmware export stays blocked until the final-model procedure is fixed ("Required before deployment").

**Decision point after step 3.** Once step 3 is decided, and before step 4, decide whether to start the SVDB/INCART training-data work ("Parked idea: add training data from other PhysioNet databases") ahead of Stage 2's remaining steps 4 (global average pooling) and 5 (false-positive re-check). The inputs:
- whether S PR-AUC moved beyond the seed spread in any of steps 1–3
- how much of the S result rests on few patients: 209 holds 383 of DS1's 944 S beats, 124's S ranking is near chance in every cell, and 118's swings by seed
- the step 3 per-record S AUCs

The data work's success test would then use the step 3 reference with seeds 42–46.

## Stage 2 step 3a results: 30-interval R-R lookback

nsv_rr30 (`train_cv.py --classes nsv --rr-lookback 30`, in `stage2/step3a_rr30`) and the nsv_matched reference (`stage2/step3_nsv_matched`: the 2a seeds 42–44 plus new seeds 45 and 46) were trained with seeds 42–46, as fixed in "Step 3 design". Every run has the configuration it should: matched weights N 0.75 / S 0.25 / V 0.25, early stopping on val_loss, lookback 10 or 30, no normalization. The OOF pool is the same 48,596 beats in every run.

- **The longer window does change the input.** On record 209, the median `rr_ratio` of the 383 S beats falls from 0.895 (10 intervals) to 0.801 (30 intervals). Its N beats stay at 1.006 / 1.011.
  - Stage 1's 0.950 → 0.825 was measured on the pre-fix, all-annotation R-R.

**Decision metrics: pooled OOF, INT8.** Seeds 42 / 43 / 44 / 45 / 46, then mean ± std. Table: `stage2/step3a/oof_comparison.md`.

| Metric | nsv_matched | nsv_rr30 | Gain | Spread | Exceeds / separated |
|---|---|---|---|---|---|
| **S PR-AUC (primary)** | 0.117 / 0.087 / 0.168 / 0.168 / 0.191 = 0.146 ± 0.043 | 0.195 / 0.151 / 0.114 / 0.179 / 0.079 = 0.144 ± 0.047 | −0.002 | 0.047 | no / no |
| S ROC-AUC | 0.874 / 0.828 / 0.883 / 0.821 / 0.863 = 0.854 ± 0.028 | 0.852 / 0.786 / 0.822 / 0.860 / 0.768 = 0.817 ± 0.040 | −0.036 | 0.040 | no / no |
| V PR-AUC (guard) | 0.904 / 0.899 / 0.934 / 0.903 / 0.884 = 0.905 ± 0.018 | 0.876 / 0.912 / 0.903 / 0.919 / 0.887 = 0.899 ± 0.018 | −0.005 | 0.018 | no / no |
| V ROC-AUC | 0.973 ± 0.006 | 0.972 ± 0.006 | −0.002 | 0.006 | no / no |

- **No gain on S.** The S PR-AUC change is −0.002 against a spread of 0.047. The V guard holds, at −0.005 against 0.018.
- The float rows give the same verdicts. INT8 − float: the largest per-seed gap of any decision metric is 0.007 (nsv_matched, S PR-AUC).
- Per seed, the S PR-AUC change goes both ways: rr30 is higher for seeds 42, 43 and 45, and lower for 44 and 46.
- Seeds 45 and 46 raise the reference's S PR-AUC from 0.124 ± 0.041 (seeds 42–44) to 0.146 ± 0.043.
- **Decision (rule pre-declared in "Step 3 design"): 3a has no winner.** 3b therefore builds on nsv_matched (lookback 10) and is compared with the same 5-seed reference.

**Descriptive (never decisive):**
- **209, the motivating record, ranks S worse with the longer window.** S vs. own-N ROC-AUC is 0.876 / 0.698 / 0.598 / 0.780 / 0.891 under rr30, against 0.975 / 0.931 / 0.917 / 0.732 / 0.947 for nsv_matched. 209 is in fold 0, so these scores come from fold models that never saw 209.
  - So the separation the 30-interval ratio adds to 209's S beats doesn't carry into the CNN's ranking, even though the ratio alone separates them better (Stage 1, step 2).
- **Other records, S ROC-AUC, rr30 against nsv_matched:**
  - 220: 0.967–0.996 against 0.948–0.982.
  - 118: 0.790–0.991 against 0.384–0.984. Its worst seed improves.
  - 124: 0.532–0.713 against 0.400–0.754, near chance in both.
  - 207 and 223: 0.903–0.997 in both.
- S vs. N ROC-AUC on P(S): 0.779 ± 0.049 (rr30), against 0.814 ± 0.062.
- **At each run's selected threshold:**
  - Thresholds: rr30 0.45 / 0.50 / 0.60 / 0.50 / 0.65, nsv_matched 0.65 / 0.60 / 0.50 / 0.55 / 0.55.
  - FN side: S recall (flagged abnormal) 0.270 ± 0.158 against 0.256 ± 0.133; V recall 0.864 ± 0.021 against 0.865 ± 0.032.
  - FP side: N false-positive rate 0.015 ± 0.006 against 0.014 ± 0.005.
  - S ↔ V mix-ups: S called V 70.8 ± 49.4 against 83.8 ± 53.2; V called S 168.4 ± 85.1 against 260.4 ± 74.4.
- **At target recall 0.90:**
  - FN side: S flagged 0.658 ± 0.032 (nsv_matched 0.680 ± 0.039), S under the call rule 0.445 ± 0.028 (0.462 ± 0.036), V under the call rule 0.878 ± 0.015 (0.846 ± 0.006).
  - FP side: 8,144 ± 2,633 N false positives (5,777 ± 2,988), precision 0.340 ± 0.075 (0.438 ± 0.129), +P_S 0.101 ± 0.051 (0.141 ± 0.093), +P_V 0.457 ± 0.135 (0.538 ± 0.079).
  - At target recall 0.95: 18,682 ± 3,509 FPs (14,413 ± 4,759), +P_S 0.045 ± 0.012 (0.063 ± 0.026).

**DS2, final models (INT8, at each seed's pooled-OOF threshold; reported, never used for a choice):**

| Cell | PR-AUC | F1 | FP | FN | Se_S | +P_S | Se_V | +P_V |
|---|---|---|---|---|---|---|---|---|
| nsv_matched (seeds 42–46) | 0.763 ± 0.045 | 0.669 ± 0.048 | 1,882 ± 1,265 | 1,607 ± 382 | 0.165 ± 0.112 | 0.292 ± 0.063 | 0.887 ± 0.076 | 0.737 ± 0.190 |
| nsv_rr30 | 0.777 ± 0.059 | 0.734 ± 0.025 | 872 ± 782 | 1,596 ± 657 | 0.092 ± 0.036 | 0.381 ± 0.154 | 0.886 ± 0.068 | 0.796 ± 0.178 |

- DS2 S beats called V: nsv_rr30 337.6 ± 507.7, nsv_matched 161.8 ± 92.5.
- Final epochs: rr30 15 / 8 / 20 / 13 / 9, nsv_matched 12 / 15 / 19 / 10 / 16. The unresolved final-model procedure applies, as in every cell.

## Stage 2 step 3b results: R-R standardization

**What `--normalize-rr` does.** It z-scores each of the 5 R-R features: z = (x − mean) / std.
- The mean and std are global statistics, one value per feature, fitted on the training view of the model that uses them.
  - A fold model's training view is DS1 minus its held-out fold, after the 600-per-record normal cap and augmentation.
  - The final model's training view is the same, over all of DS1.
- That model's held-out fold, DS2 inputs and INT8 calibration sample are transformed with the same statistics.
- **It is not per-patient normalization.** No beat's features are scaled by statistics of its own record, and no statistics are fitted on held-out or DS2 beats.
- The final model's statistics (`rr_norm.json`) are the same for every seed. The cap keeps the first N beats, and the augmentation jitter moves the spectrogram window but not the annotation-derived R-R. So the training view's R-R features don't depend on the seed.
- Mean: `pre_rr` 0.752, `post_rr` 0.808, `local_mean_rr` 0.787, `rr_ratio` 0.955, `pre_post_ratio` 0.970.
- Std: 0.794, 0.293, 0.315, 0.197, 0.490. The `pre_rr` std is inflated by a feature-extraction bug in record 207 (below).

**Runs.** rr_norm is nsv_matched plus `--normalize-rr`, with lookback 10 (`train_cv.py --classes nsv --normalize-rr`, in `stage2/step3b_rr_norm`). It was trained with seeds 42–46 and compared with the same 5-seed nsv_matched reference as 3a (`stage2/step3_nsv_matched`), as fixed in "Step 3 design".
- Every run has the intended configuration: matched weights N 0.75 / S 0.25 / V 0.25, early stopping on val_loss, lookback 10, `normalize_rr` true. The OOF pool is the same 48,596 beats.
- **Leakage check on the real runs (seed 42), in addition to the unit test.** I rebuilt the DS1 views and refit the statistics:
  - Each fold's recorded statistics equal those fitted on its own training view.
  - The final model's statistics equal those fitted on all of DS1.
  - Each saved fold INT8 model, re-scored on its held-out fold normalized with that fold's statistics, reproduces the saved OOF scores exactly.

**Decision metrics: pooled OOF, INT8.** Seeds 42 / 43 / 44 / 45 / 46, then mean ± std. Table: `stage2/step3b/oof_comparison.md`.

| Metric | nsv_matched | rr_norm | Gain | Spread | Exceeds / separated |
|---|---|---|---|---|---|
| **S PR-AUC (primary)** | 0.117 / 0.087 / 0.168 / 0.168 / 0.191 = 0.146 ± 0.043 | 0.244 / 0.211 / 0.186 / 0.288 / 0.223 = 0.230 ± 0.038 | +0.084 | 0.043 | **yes** / no |
| S ROC-AUC | 0.874 / 0.828 / 0.883 / 0.821 / 0.863 = 0.854 ± 0.028 | 0.876 / 0.878 / 0.777 / 0.867 / 0.852 = 0.850 ± 0.042 | −0.004 | 0.042 | no / no |
| V PR-AUC (guard) | 0.904 / 0.899 / 0.934 / 0.903 / 0.884 = 0.905 ± 0.018 | 0.911 / 0.932 / 0.942 / 0.947 / 0.934 = 0.933 ± 0.014 | +0.029 | 0.018 | yes / no |
| V ROC-AUC | 0.973 ± 0.006 | 0.983 ± 0.006 | +0.010 | 0.006 | yes / no |

- **S PR-AUC gains +0.084, about twice the spread of 0.043.**
  - It is higher on every seed when paired by seed.
  - It is not `separated`: rr_norm's lowest seed (44, 0.186) is below the reference's highest (46, 0.191).
- **The V guard holds**, and V PR-AUC also rises beyond the spread (+0.029 against 0.018).
- **S ROC-AUC is flat while S PR-AUC rises.** The gain is at the top of the ranking: the highest-scored beats are more often truly S. The ranking as a whole doesn't change.
- **The float rows give the same verdicts.** INT8 − float: the largest per-seed gap of any decision metric is 0.009 (rr_norm, S PR-AUC).
  - "Step 3 design" named two routes for an effect: optimization, or the shared INT8 scale of the R-R input tensor.
  - The float gain equals the INT8 gain, so the effect comes through optimization, not quantization.
- **Decision (rule pre-declared in "Step 3 design"): 3b wins.** nsv_matched + `--normalize-rr` carries forward, subject to the record 207 fix and its sanity rerun (item 1 of "Remaining Stage 2 plan").

**Record 207: R-R intervals that span ventricular flutter episodes (feature-extraction bug).**
- 207 has ventricular flutter episodes, marked by `[` ... `]` with flutter-wave (`!`) annotations and no beat annotations inside.
- Beat-only R-R (Stage 2 step 1) measures from the last beat before an episode to the first beat after it. That gives 6 intervals of 5.8–100.0 s, all in 207. No other DS1 or DS2 record has an interval that spans `[`, `]` or `!`.
- Each bad interval is the `pre_rr` of one beat and the `post_rr` of another, and it sits in the `local_mean_rr` window of the next 10 beats. In all, 45 usable beats of 207 have at least one bad interval in their features: 25 N and 20 abnormal.
  - In the capped, augmented training view, the 6 `pre_rr` values each appear twice. Those are the "12 values over 3 s" first seen in the 3b review.
- Removing those rows changes the training-view statistics a lot. By an approximate threshold rule, about 80 of 35,862 seed-42 rows would go, and the std of `pre_rr` would fall from 0.794 to about 0.225. The other features' std would also fall: `post_rr` 0.293 → about 0.238, `local_mean_rr` 0.315 → about 0.183, `rr_ratio` 0.197 → about 0.175, `pre_post_ratio` 0.490 → about 0.285.
- The bug affects nsv_matched's raw features in the same beats. 3b's comparison is internally fair, since both arms had it. But the bug inflated exactly the statistics that 3b introduces, so whether 3b's gain survives the fix is tested before anything builds on it (item 1 below).
- Other long intervals are not this bug, and the fix leaves them alone:
  - DS2 record 232 has many genuine 2.5–5.9 s pauses (sinus bradycardia).
  - 201 has two 3.7 s intervals at an AF → nodal rhythm change, and 219 has 2.6–3.1 s intervals at AF → N changes.
  - 208 has one 3.13 s interval between two noise (`~`) annotations, where beats probably go unannotated. Its neighbors are 0.49–0.57 s. This is noise, not a rhythm episode. It is a single interval, left as is and noted here.

**Descriptive (never decisive):**
- **Per-record S vs. own-N ROC-AUC, rr_norm against nsv_matched:**
  - 118: 0.979–0.998 on every seed, against 0.384–0.984. The reference's unstable record becomes stable.
  - 220: 0.986–1.000 against 0.948–0.982.
  - 209: 0.830–0.976 against 0.732–0.975, lower in 3 of 5 seeds.
  - 124: 0.386–0.616 against 0.400–0.754, near chance in both.
  - 207 and 223: 0.934–0.997 in both.
- S vs. N ROC-AUC on P(S): 0.845 ± 0.043, against 0.814 ± 0.062.
- **At each run's selected threshold:**
  - Thresholds: rr_norm 0.50 / 0.50 / 0.60 / 0.45 / 0.55, nsv_matched 0.65 / 0.60 / 0.50 / 0.55 / 0.55.
  - FN side: S recall (flagged abnormal) 0.362 ± 0.092 against 0.256 ± 0.133; V recall 0.891 ± 0.032 against 0.865 ± 0.032.
  - FP side: N false-positive rate 0.015 ± 0.006 against 0.014 ± 0.005.
  - S ↔ V mix-ups: S called V 136.0 ± 50.5 against 83.8 ± 53.2; V called S 268.2 ± 110.9 against 260.4 ± 74.4.
- **At target recall 0.90:**
  - FN side: S flagged 0.637 ± 0.027 (nsv_matched 0.680 ± 0.039), S under the call rule 0.435 ± 0.044 (0.462 ± 0.036), V under the call rule 0.865 ± 0.027 (0.846 ± 0.006).
  - FP side: 3,610 ± 1,233 N false positives (5,777 ± 2,988), precision 0.535 ± 0.092 (0.438 ± 0.129), +P_S 0.192 ± 0.052 (0.141 ± 0.093), +P_V 0.568 ± 0.103 (0.538 ± 0.079).
  - At target recall 0.95: 14,333 ± 4,700 FPs (14,413 ± 4,759), +P_S 0.061 ± 0.023 (0.063 ± 0.026). No difference there.

**DS2, final models (INT8, at each seed's pooled-OOF threshold; reported, never used for a choice):**

| Cell | PR-AUC | F1 | FP | FN | Se_S | +P_S | Se_V | +P_V |
|---|---|---|---|---|---|---|---|---|
| nsv_matched (seeds 42–46) | 0.763 ± 0.045 | 0.669 ± 0.048 | 1,882 ± 1,265 | 1,607 ± 382 | 0.165 ± 0.112 | 0.292 ± 0.063 | 0.887 ± 0.076 | 0.737 ± 0.190 |
| rr_norm | 0.867 ± 0.033 | 0.771 ± 0.038 | 1,321 ± 1,013 | 1,065 ± 544 | 0.329 ± 0.225 | 0.355 ± 0.100 | 0.839 ± 0.079 | 0.811 ± 0.138 |

- DS2 S beats called V: rr_norm 321.2 ± 269.8, nsv_matched 161.8 ± 92.5.
- Final epochs: rr_norm 18 / 19 / 20 / 14 / 16, nsv_matched 12 / 15 / 19 / 10 / 16. The unresolved final-model procedure applies, as in every cell. DS2 seed spread stays large (Se_S 0.081–0.580 across rr_norm seeds).

## Remaining Stage 2 plan

Fixed on 2026-11-02, after the step 3b results and before any further run. This is the complete list. Nothing is added after seeing a result.

**Why a fixed list:** every step reuses the same DS1 out-of-fold predictions. Open-ended tuning against them would overfit DS1, and the OOF numbers would stop measuring generalization to new patients.

**Same decision rule throughout:**
- Seeds 42–46 in every cell, the reference included.
- Primary metric: pooled-OOF INT8 S PR-AUC. Guard: V PR-AUC.
- A candidate wins only if its S PR-AUC gain exceeds the larger of the two runs' seed std.
- Its V PR-AUC must not fall below the reference's by more than that run pair's larger seed std.
- DS2 is never used for a choice.
- Each item's reference is the configuration carried forward by the item before it.

1. **Record 207 fix.**
   - R-R intervals that span a non-beat rhythm episode are invalid. This is a feature-extraction bug in the same family as the Stage 1 R-R annotation bug, not an experiment.
   - The fix comes with a test. The implementation plan is agreed before the code.
   - Then a sanity rerun of nsv_matched + `--normalize-rr`, seeds 42–46, against the current `stage2/step3b_rr_norm` runs.
   - **It passes if neither S PR-AUC nor V PR-AUC drops by more than the larger seed std.** It is not a decision to adopt anything.
   - The rerun becomes the reference for item 2.
2. **Patient-relative R-R features.**
   - Causal only: each beat's features use past beats only, never whole-recording statistics, so they can run on the device in real time.
   - A defined warm-up at the start of each record.
   - Compared with item 1's rerun.
   - Overlap to resolve in its design, before any run: `local_mean_rr` and `rr_ratio` are already a causal, 10-beat patient-relative feature. The design must state what item 2 adds beyond them.
   - **Dropped before any run (2026-11-26):** see "Stage 2 items 2 and 3: dropped before any run".
3. **Robust scaling (median/IQR instead of mean/std).**
   - Only if still relevant after items 1 and 2. Before running it, record why it is or isn't.
   - Its original motivation was the outlier-inflated `pre_rr` std, which item 1 removes.
   - **Skipped: no longer relevant after item 1 (2026-11-26).** Same section.
4. **Global average pooling instead of Flatten.**
   - Flatten → Dense(64) holds 197,184 of the ~202.2k parameters.
   - Model size and the 16 KB tensor arena are reported alongside.
5. **False-positive recheck on AF/flutter normal beats:** 222, 219 and 202 on DS2, and 203 in DS1 OOF.
   - Known limitations, recorded there: wide-QRS false positives (only 4 bundle-branch-block patients in DS1), and record 124's `J` beats.
6. **SVDB/INCART added to training only,** as in "Parked idea: add training data from other PhysioNet databases". The OOF pool and DS2 stay MIT-BIH only.
   - **INCART only (approved 2026-12-30).** SVDB's leads are unnamed, 37 of its 78 records are uncalibrated, and patient overlap with MIT-BIH can't be ruled out. See "Stage 2 item 6 design".
   - **Done: no detectable gain.** item1 carries forward ("Stage 2 item 6 results").

**After item 6, Stage 2 stops.** No further tuning on DS1 OOF. Then:
- the final-model procedure ("Required before deployment")
- one DS2 evaluation of the result
- firmware: `rr_norm.h`, regenerated `model_data.h` / `threshold.h`, and on-device testing

## Stage 2 item 1: record 207 flutter-episode R-R fix

**The bug** (found in the 3b review, above). Inside each of 207's six ventricular flutter episodes the heart is active throughout, with a flutter wave every 0.28–0.34 s. An interval from the last beat before an episode to the first beat after it measures how long the episode lasted, not a cardiac cycle.

| Episode | Duration | Flutter waves (`!`) | Median spacing | Rate | Longest gap |
|---|---|---|---|---|---|
| 40.7–51.0 s | 10.2 s | 28 | 0.34 s | 179/min | 0.45 s |
| 54.8–60.4 s | 5.6 s | 16 | 0.32 s | 189/min | 0.49 s |
| 242.1–246.4 s | 4.3 s | 12 | 0.34 s | 176/min | 0.38 s |
| 247.9–261.4 s | 13.6 s | 40 | 0.31 s | 191/min | 0.42 s |
| 269.5–280.9 s | 11.4 s | 36 | 0.30 s | 200/min | 0.42 s |
| 1540.8–1638.7 s | 97.9 s | 340 | 0.28 s | 214/min | 0.52 s |

**The rule** (`features.EPISODE_SYMBOLS`, `features.valid_rr_mask`). In beat-only R-R, an interval with any `[`, `]` or `!` annotation between its two beats is invalid.
- A beat is extracted only if both of its intervals are valid. So the beats on either side of an episode are dropped, as at the two ends of a record.
- After an episode, `local_mean_rr` averages only the intervals since the episode, the same warm-up as at a record start.
- The rule keys on annotations, not on interval length. 232's pauses (up to 5.9 s) and the long intervals in 201, 208 and 219 have no such annotation inside them and are kept.
- `rr_from_all_annotations=True` (pre-fix reproduction) is unchanged.
- This is the rule of WFDB `bxb`, the reference implementation of the AAMI EC38/EC57 beat-by-beat statistics (`bxb.c`, revised 27 April 2020). Annotations between VFON (`[`) and VFOFF (`]`) are "read and ignored", and "T-TT is not a valid RR interval if [...] a period of VF or shutdown occurs between TT and T".

**Effect on MIT-BIH.** Every DS1 and DS2 record except 207 gives identical spectrograms and R-R features. In 207, extractable beats go from 1,858 to 1,847:
- **11 beats dropped:** 6 L and 4 R (N), 1 E (V), no S. Each had a `pre_rr` or `post_rr` of 5.8–100.0 s. The R at 247.6 s lies between two episodes 1.5 s apart, so both of its intervals are invalid.
- **34 beats keep `pre_rr`/`post_rr` and get corrected `local_mean_rr`/`rr_ratio`:** 10 V, 14 L, 9 E, 1 R. For example, the E run after the 98 s episode had `local_mean_rr` ≈ 11.3 s; it is now 1.5–2.4 s.
- The largest `pre_rr` in 207 goes from 100.02 s to 2.51 s.
- 207 is in CV fold 1. DS2 is unaffected.

**Alternative considered: flutter waves as R-R neighbors.** `!` would be treated like F and Q: a neighbor for R-R, never extracted. Every interval would then be a real cycle from one activation to the next (0.6–2.6 s for the boundary beats), and the 11 beats would be kept. Not chosen, because:
- For about 10 beats after each episode, `local_mean_rr` would average flutter cycles of about 0.3 s, giving normal beats an `rr_ratio` of about 3 (up to 4.45). The ratio exists to compare a beat's timing with the conducted rhythm. An S beat right after an episode would look late instead of early.
- It works only for organized flutter. Ventricular fibrillation has no discrete waves to annotate. A database that marks episodes but not flutter waves would also keep the episode-spanning interval. Either way, the reset rule would be needed anyway.
- The reset is the mechanism the device needs anyway after lead-off, noise or detector dropout, and item 2 needs the same warm-up.
- The cost of the chosen rule: the escape beat at 1640.5 s is dropped, although its 2.57 s interval from the last flutter wave is informative (escape beats are late).

**Differences from AAMI EC57 scoring:**
- `bxb` still scores the beats beside an episode; only their R-R is invalid. These 11 beats have no valid features, so our metrics leave them out.
- `bxb` starts the comparison 5 minutes into each record by default (the "learning period"). Our metrics score whole records. This matters only for EC57-compliant comparisons with the literature, and it is not changed.

**Runs before item 1 used the old features.** Every run before this fix, including `step3b_rr_norm` and all earlier Stage 2 runs, used R-R intervals that span 207's episodes. No configuration field records this; the commit that introduces `EPISODE_SYMBOLS` is the boundary.

**Out of scope: flutter/fibrillation detection.** It is a rhythm-level problem, not a beat class. DS1 and DS2 have one patient with it (207: 6 episodes, 472 flutter waves), and DS2 has none. A detector would need its own data, such as PhysioNet's CU Ventricular Tachyarrhythmia Database and MIT-BIH Malignant Ventricular Ectopy Database.

**Descriptive check: the beat model on flutter waves.**
- Models: the fold-1 INT8 models of `step3b_rr_norm` (207 held out, pre-fix features), with fold 1's R-R statistics and each seed's pooled-OOF threshold.
- Inputs: windows centred on each of 207's 472 flutter waves. R-R as if a detector fired on every wave and beat (beats and `!` as neighbors, no reset): median `pre_rr` 0.29 s, `rr_ratio` 0.98.

| Seed | Threshold | Flutter waves called abnormal | Called N / S / V | Median abnormal score | 207 N beats flagged | 207 V beats flagged |
|---|---|---|---|---|---|---|
| 42 | 0.50 | 91.9% | 38 / 14 / 420 | 0.836 | 0.7% | 62.7% |
| 43 | 0.50 | 95.6% | 21 / 8 / 443 | 0.926 | 1.0% | 62.7% |
| 44 | 0.60 | 91.3% | 41 / 3 / 428 | 0.953 | 0.5% | 45.5% |
| 45 | 0.45 | 69.7% | 143 / 35 / 294 | 0.648 | 0.7% | 83.7% |
| 46 | 0.55 | 83.7% | 77 / 49 / 346 | 0.789 | 0.3% | 55.0% |

(207 beats with current features: 1,532 N, 209 V, 106 S.)
- 70–96% of flutter waves are called abnormal, nearly all as V. The same models flag 46–84% of 207's real V beats.
- So a beat model fed flutter detections would produce a stream of V calls. This is incidental, not designed: it comes from one patient and varies with the seed. It is not a flutter detector, and the device must not rely on it.
- Not checked: what a real detector emits during these episodes (recorded under the parked Pan-Tompkins item).

**Deployment requirements (added to the firmware needs):**
- When the R-R history breaks (detected flutter/fibrillation, lead-off, long noise, detector dropout), restart it with the same warm-up as at a record start. Clip extreme z-scores rather than feed them: one 100 s interval would be z ≈ 430 at fold 1's `pre_rr` std of 0.23 s.
- During a detected episode, raise the rhythm alarm and keep running the beat model, marking its output. Never drop beats because of a detector's verdict:
  - Ventricular flutter and fast VT overlap in rate (207's flutter: 176–214/min; VT roughly 150–250/min), so a detector can mistake a VT run for flutter.
  - Artifacts are a common cause of false VF/VT alarms.

**Sanity rerun (done, passes; see "Stage 2 item 1 results").** nsv_matched + `--normalize-rr` with the fixed features, seeds 42–46, in `stage2/item1_207_fix`, compared with `stage2/step3b_rr_norm` by `compare_oof.py`.
- It passes if neither INT8 OOF S PR-AUC nor V PR-AUC drops by more than the larger of the two runs' seed std. It is not a decision to adopt anything.
- Expected direction: `pre_rr` std is 0.855–0.897 in the four folds that train on 207 (seed 42) and 0.794 for the final model, against 0.232 in fold 1. The fix should bring all of them near fold 1's value, so every beat's normalized inputs change, not just 207's.
- The rerun becomes the reference for item 2.

## Stage 2 item 1 results: sanity rerun with the 207 fix

**Runs.** item1 is nsv_matched + `--normalize-rr` with lookback 10, trained on the fixed features with seeds 42–46 (`stage2/item1_207_fix`). The reference is rr_norm (`stage2/step3b_rr_norm`), the same configuration on the pre-fix features.
- Every run has the intended configuration: matched weights N 0.75 / S 0.25 / V 0.25 (loss_scale 0.627), early stopping on val_loss, lookback 10, `normalize_rr` true.
- The OOF pool is 48,585 beats. That is rr_norm's 48,596 minus the 11 beats of 207 the fix drops.

**R-R statistics moved as expected.**
- `pre_rr` std, seed 42, folds 0–4: 0.216 / 0.232 / 0.234 / 0.228 / 0.218, against 0.855 / 0.232 / 0.870 / 0.897 / 0.881 before. Fold 1 holds 207 out, so its training view and statistics are unchanged, as they should be.
- Final model (`rr_norm.json`, the same for every seed): mean 0.744 / 0.806 / 0.779 / 0.955 / 0.965, std 0.226 / 0.238 / 0.184 / 0.175 / 0.285 (`pre_rr`, `post_rr`, `local_mean_rr`, `rr_ratio`, `pre_post_ratio`). Before: std 0.794 / 0.293 / 0.315 / 0.197 / 0.490. The approximate estimates in the 3b review (0.225 / 0.238 / 0.183 / 0.175 / 0.285) were close.
- So every beat's normalized R-R inputs changed, not just 207's. This rerun can't separate the effect of 207's corrected features from the effect of the new scaling on all beats, and it isn't meant to.

**Pass check: pooled OOF, INT8.** Seeds 42 / 43 / 44 / 45 / 46, then mean ± std. Table: `stage2/item1/oof_comparison.md`.

| Metric | rr_norm (pre-fix) | item1 | Change | Spread | Exceeds / separated |
|---|---|---|---|---|---|
| **S PR-AUC** | 0.244 / 0.211 / 0.186 / 0.288 / 0.223 = 0.230 ± 0.038 | 0.318 / 0.345 / 0.254 / 0.201 / 0.303 = 0.284 ± 0.057 | +0.054 | 0.057 | no / no |
| S ROC-AUC | 0.876 / 0.878 / 0.777 / 0.867 / 0.852 = 0.850 ± 0.042 | 0.895 / 0.876 / 0.892 / 0.898 / 0.889 = 0.890 ± 0.008 | +0.040 | 0.042 | no / no |
| **V PR-AUC** | 0.911 / 0.932 / 0.942 / 0.947 / 0.934 = 0.933 ± 0.014 | 0.924 / 0.953 / 0.908 / 0.923 / 0.947 = 0.931 ± 0.019 | −0.002 | 0.019 | no / no |
| V ROC-AUC | 0.983 ± 0.006 | 0.984 ± 0.005 | +0.001 | 0.006 | no / no |

- **It passes:** neither S nor V PR-AUC drops by more than the larger seed std. S PR-AUC rises; V PR-AUC is flat.
- None of the changes exceeds the spread, so by the decision rule nothing here counts as a gain. Paired by seed, S PR-AUC is higher in 4 of 5 seeds and lower in seed 45 (0.288 → 0.201).
- S ROC-AUC spread falls from 0.042 to 0.008, mostly from seed 44 (0.777 → 0.892).
- The float rows give the same verdicts. INT8 − float: the largest per-seed gap of any decision metric is 0.003 (S PR-AUC). No quantization gap.
- **item1 (`stage2/item1_207_fix`) is the reference for the next item.** Items 2 and 3 were later dropped before any run, so that is item 4.

**Descriptive (never decisive):**
- **Per-record S vs. own-N ROC-AUC, item1 against rr_norm:**
  - 118: 0.998–1.000 against 0.979–0.998.
  - 207: 0.987–0.996 against 0.969–0.996. 220: 0.990–0.999 against 0.986–1.000. 223: 0.983–0.996 against 0.980–0.997.
  - 209: 0.815–0.972 against 0.830–0.976.
  - 124: 0.274–0.589 against 0.386–0.616, still near or below chance.
- **Record 207 at each seed's threshold** (item1 / rr_norm, seeds 42–46):
  - FP side, N beats flagged: 27 / 25 / 9 / 4 / 29 of 1,532, against 15 / 22 / 13 / 22 / 19 of 1,542.
  - FN side, S beats flagged: 105 / 106 / 99 / 10 / 83 of 106, against 72 / 93 / 98 / 99 / 57. In seed 45 (threshold 0.65), 96 of 207's 106 S beats are missed, although its S ROC-AUC there is 0.993: the S beats are ranked above the N beats but score below the threshold.
  - FN side, V beats flagged: 115 / 193 / 135 / 170 / 185 of 209, against 136 / 136 / 100 / 182 / 124 of 210.
- S vs. N ROC-AUC on P(S): 0.857 ± 0.032, against 0.845 ± 0.043.
- **At each run's selected threshold:**
  - Thresholds: item1 0.45 / 0.45 / 0.65 / 0.65 / 0.40, rr_norm 0.50 / 0.50 / 0.60 / 0.45 / 0.55.
  - FN side: S recall (flagged abnormal) 0.455 ± 0.038 against 0.362 ± 0.092; V recall 0.903 ± 0.023 against 0.891 ± 0.032.
  - FP side: N false-positive rate 0.014 ± 0.003 against 0.015 ± 0.006.
  - S ↔ V mix-ups: S called V 154.4 ± 28.6 against 136.0 ± 50.5; V called S 290.8 ± 92.4 against 268.2 ± 110.9.
- **At target recall 0.90:**
  - FN side: S flagged 0.643 ± 0.013 (rr_norm 0.637 ± 0.027), S under the call rule 0.418 ± 0.033 (0.435 ± 0.044), V under the call rule 0.849 ± 0.020 (0.865 ± 0.027).
  - FP side: 2,691 ± 362 N false positives (3,610 ± 1,233), precision 0.597 ± 0.033 (0.535 ± 0.092), +P_S 0.160 ± 0.040 (0.192 ± 0.052), +P_V 0.698 ± 0.080 (0.568 ± 0.103).
  - At target recall 0.95: 9,627 ± 806 FPs (14,333 ± 4,700), +P_S 0.080 ± 0.019 (0.061 ± 0.023).

**DS2, final models (INT8, at each seed's pooled-OOF threshold; reported, never used for a choice):**

| Cell | PR-AUC | F1 | FP | FN | Se_S | +P_S | Se_V | +P_V |
|---|---|---|---|---|---|---|---|---|
| rr_norm (pre-fix) | 0.867 ± 0.033 | 0.771 ± 0.038 | 1,321 ± 1,013 | 1,065 ± 544 | 0.329 ± 0.225 | 0.355 ± 0.100 | 0.839 ± 0.079 | 0.811 ± 0.138 |
| item1 | 0.884 ± 0.020 | 0.809 ± 0.023 | 1,009 ± 594 | 940 ± 399 | 0.438 ± 0.225 | 0.526 ± 0.101 | 0.906 ± 0.067 | 0.847 ± 0.072 |

- DS2 S beats called V: item1 239.4 ± 160.1, rr_norm 321.2 ± 269.8.
- Final epochs: item1 18 / 17 / 9 / 18 / 16, rr_norm 18 / 19 / 20 / 14 / 16.
- The unresolved final-model procedure applies. Seed 44's final model trains for 9 epochs and gets DS2 Se_S 0.080 at threshold 0.65 (FN 1,585, FP 328). DS2 Se_S ranges 0.080–0.657 across seeds.

## Stage 2 items 2 and 3: dropped before any run

Neither item was run. Both are dropped from "Remaining Stage 2 plan". The fixed list allows dropping an item before it runs; what it forbids is adding one after seeing a result, and nothing is added here. **item1 (`stage2/item1_207_fix`) stays the reference, now for item 4.**

### Item 2: causal patient-relative R-R features

**Candidates considered.** Each was framed by what `local_mean_rr` (a plain mean of the last 10 intervals, `pre_rr` included) and `rr_ratio` get wrong:
- **A. Gated reference:** a running mean of only the intervals within 92–116% of the running average, as in Pan-Tompkins' RR AVERAGE2. It targets premature beats pulling the reference down.
- **B. Prematurity scaled by the patient's own variability:** z = (`pre_rr` − running median) / max(running MAD, 20 ms), over the 10 valid intervals before `pre_rr`, as a 6th R-R feature. It targets normal beats in AF looking premature.
- **C. Long-horizon baseline:** `pre_rr` over an exponential moving average with a time constant of minutes.

**A and C are dropped on existing evidence.** Both address a short or contaminated reference, and fixes for that have failed twice: the median ratio in Stage 1 (step 2), and the 30-interval lookback in step 3a, which ranked 209's S beats worse. C is the closest to 3a.

**B was the recommended candidate, and a review of the design found it unworkable as specified.**
- **How the review worked:** two independent prototypes of the feature, run on the real records. One reproduces `build_dataset`'s beats and 5 base features exactly (DS1 50,544 rows, DS2 49,273).
- **What it used:** no model was trained and no classifier or AUC computed. The review used DS1 labels for per-class feature summaries, and DS2 for R-R mechanics only, with no class labels.

**Findings on option B:**
- **The warm-up is undefined.** The first extractable beat of a record has no interval before `pre_rr`.
  - That is 27 beats in DS1: one per record, plus 207's first beat after each of its 5 episode resets. DS2 has 22.
  - Left as NaN, they make the `--normalize-rr` mean and std NaN, so the column is NaN for every training row. The `std < 1e-12` guard doesn't catch NaN.
  - With one interval of history the MAD is 0, so the floor applies and z is extreme. There are 26 such beats in DS1, with |z| up to 39.3 (207, L beat at 264.5 s), against steady-state normal beats at about ±3.
- **The 20 ms floor applies to most S beats, and there z repeats existing inputs.**
  - The floor applies (MAD < 20 ms) to 52.1% of DS1 beats: N 55.1%, S 61.3%, V 13.7%. The median MAD is 19.4 ms. In regular-rhythm records it applies to 96.6–99.6% of beats (112, 116, 122, 205).
  - Where it applies, z × 0.02 s has Pearson 0.985 with `pre_rr − local_mean_rr`, an exact function of two existing inputs. Spearman(z, `rr_ratio`) is 0.957 there and 0.918 over all of DS1.
  - A lower floor doesn't help: the median MAD in those records is 6.9–9.7 ms, so z would blow up instead.
- **Heavy tails with no clip defined.**
  - In the training view, z's excess kurtosis is 30.9, against 0.2–6.4 for the other five features. Its normalized max is 22.8, against at most 15.5.
  - On DS2 (mechanics only), 232's sinus pauses give a normalized z of 70.2.
  - A clip value chosen after a run would be tuning.
- **Not a single change.** The R-R input tensor has one INT8 scale. Adding z widens its range in 93% of 500 simulated 100-row calibration draws, which makes the other five features' quantization 1.28× coarser (median; 1.66× at q90). The width of 5 is also fixed in `ecg/model.py`, `evaluate._bind_inputs` and the firmware sketch.
- **Its one confirmed strength is on the FP side in AF.** Among normal beats in 201 and 203's AF rhythm (n = 3,416), 4.7% are at or below the median S value on z, against 22.4% on `rr_ratio`. Making that usable would need a warm-up rule, a clip, a floor decision and separate R-R quantization, all fixed before a run. That is a lot of new design for a feature that, on most S beats, only repeats existing inputs.

**Decision: item 2 is dropped.** AF/flutter normal-beat false positives remain a known limitation and are rechecked in item 5.

### Item 3: robust scaling (median/IQR instead of mean/std)

"Remaining Stage 2 plan" makes item 3 conditional: before running it, record why it is or isn't still relevant.

**It is no longer relevant.**
- Its stated motivation was the outlier-inflated `pre_rr` std, and item 1 removed that cause.
  - The final model's `pre_rr` std went from 0.794 to 0.226.
  - The seed-42 fold models are now 0.216–0.234. Fold 1, which never trained on 207, was already 0.232 before the fix.
- The long intervals that remain are real rhythm, not a feature bug: 232's pauses of up to 5.9 s on DS2, and the intervals of 2.6–3.7 s in 201 and 219.
- Robust scaling changes the divisor, not the shape of the distribution: a 5.9 s pause stays an outlier under either scaling. What bounds such values is clipping, and that is already a firmware requirement ("Stage 2 item 1", "Deployment requirements").

**Decision: item 3 is skipped.** The next item to run is item 4 (global average pooling instead of Flatten), with `stage2/item1_207_fix` as its reference.

## Stage 2 item 4 design: global average pooling

Written before any item 4 code or run. Status: approved on 2026-12-30, before any code or run.

**The change.** In `build_multiscale_bn_folded_model`, `GlobalAveragePooling2D` replaces `Flatten` after the last ReLU6. Dense(64), dropout, L2, the loss, the features and the training procedure stay the same.
- Candidate: item1's configuration (nsv_matched, `--normalize-rr`, lookback 10) plus `--pooling gap`, seeds 42-46, in `stage2/item4_gap`.
- Reference: `stage2/item1_207_fix`, not retrained.

**What pooling discards.** The last feature map is 16 frequency × 6 time positions × 32 channels. Pooling keeps one mean per channel, so 3,072 values become 32.
- Dense(64) no longer sees where in the beat, or at what frequency, a channel responded. Only what the convolutions encode in the channels survives.
- A response at 1 of the 96 positions is divided by 96.
- V detection relies on shape (Stage 1, step 3), so V PR-AUC is the main risk.

**What else changes with it.** These follow from the smaller Dense input and can't be separated from pooling in this run:

| | Flatten | GAP |
|---|---|---|
| Dense(64) parameters | 197,184 | 2,624 |
| Model parameters (N/S/V) | 202,355 | 7,795 |
| R-R share of the Dense(64) inputs | 8 of 3,080 (0.3%) | 8 of 40 (20%) |
| Initial weight limit of Dense(64) (Glorot) | 0.044 | 0.240 |
| L2 penalty at initialization (seed 42) | 1.50 | 0.75 |

- S information is mainly in the R-R inputs (Stage 1, step 2). An S gain could therefore come from the larger R-R share, not from fewer parameters or from pooling itself. The result must not claim one cause.
- `val_loss` includes L2, so early stopping uses the same definition but a different L2 level. Best epochs are reported. The reference's fold models stop at epochs 3-33 of 100. If a GAP fold's best epoch is above 88, patience 12 can't trigger before the cap. That is reported as a limitation, and the run isn't extended.

**INT8 risk: few levels for the pooled features.**
- The converter gives both inputs of the second concatenate one scale. The R-R branch reaches 6.0, so that scale is about 6/255 = 0.0235.
- Pooled means are much smaller. Averaging the feature maps of item1's five final models (3,000 DS1 training beats) gives maxima of 0.34-1.34, which is 14-56 levels at that scale. The median channel spans less than one level.
- Those models were trained with Flatten, so this shows the mechanism and doesn't predict the GAP models. Trained GAP models may produce larger means.
- Checks: `compare_oof.py`'s INT8 minus float table, and `min_int8_levels` in `metrics.json`. The second is per tensor, so the levels per pooled channel are also reported.
- The INT8 rows decide. If float wins and INT8 doesn't, GAP is not adopted. Separate scaling would be a new item, and the list is fixed.

**Decision (the rule of "Remaining Stage 2 plan").**
- Win: pooled-OOF INT8 S PR-AUC gains more than the larger seed std of the two runs. Item1 is 0.284 ± 0.057, so GAP needs a mean above 0.341, or higher if its own std is larger.
- Guard: V PR-AUC must not fall by more than the larger seed std. Item1 is 0.931 ± 0.019, so the floor is 0.912, or lower if GAP's std is larger.
- A noisier GAP model loosens its own guard. The rule stays, but the result also states whether V would pass against item1's std alone.

| Outcome | What carries forward to items 5 and 6 |
|---|---|
| S wins, V guard holds | GAP |
| S wins, V guard fails | Flatten |
| S within the spread, whatever the size saving | Flatten |
| S drops beyond the spread | Flatten |

- **A tie keeps Flatten, although GAP is about 14× smaller as a file.** The rule makes size a reported number, not a criterion. GAP saves flash but not peak RAM (below).

**Reported, never decisive:**
- S and V ROC-AUC, float rows, thresholds, operating points, S and V +P, S ↔ V mix-ups, per-record S AUC, best and final epochs, and DS2.
- Per-record V vs. own-N ROC-AUC for the 12 records with at least 20 V beats, computed from the saved OOF predictions. Five records (208, 106, 223, 203, 119) hold 2,873 of the 3,589 V beats (80%), so the pooled value can hide a loss in the others.

**Implementation.**
- `ecg/model.py`: `pooling="flatten"` argument. `"gap"` selects the new layer, and any other value raises an error.
- `scripts/train.py`: `build_model` passes `pooling` through. No new `train.py` option.
- `scripts/train_cv.py`: `--pooling {flatten,gap}`, default `flatten`. It goes into `run_config` (and so `metrics.json`) and `DEFAULT_CONFIG`, so older runs read as `flatten` and one directory can't mix the two. Table label: `+gap`.
- Run directories stay `bn_folded_seed<S>`. `compare_oof.py` needs no change.
- `ecg/CLAUDE.md` and `scripts/CLAUDE.md` describe the option.

**Tests.**
- The seed-42 digest test passes unchanged, for the default and for an explicit `pooling="flatten"`.
- At one seed, GAP and Flatten start with identical weights except the Dense(64) kernel (checked on untrained models).
- The N/S/V GAP model has 7,795 parameters. Its INT8 conversion contains `MEAN` and no `MUL` or `ADD`.
- A run without the `pooling` key reads as `flatten`, a mixed directory is refused, and `--pooling gap` reaches the fold and final models and `metrics.json`.
- Both the fast and the slow suites pass before any training.

**Firmware (nothing is exported).**
- **MEAN is supported.** The installed `TensorFlowLite_ESP32` 1.0.0 registers it in `AllOpsResolver`, which the sketch uses. Its INT8 kernel accepts different input and output scales and needs 128 bytes of scratch memory. This comes from reading the source, not from running it on the device.
- The GAP model also drops Flatten's `SHAPE`, `STRIDED_SLICE`, `PACK` and `RESHAPE` ops.
- **Flash:** the INT8 file goes from 209,704 to 14,544 bytes (untrained models; item1's trained files are 213,168).
- **Arena: no saving at the peak.** Live tensors peak at 12,680 bytes in both models, at the first concatenate (two 33 × 12 × 8 inputs and their 33 × 12 × 16 output). That leaves 3,704 of the 16,384 bytes for the interpreter's own structures and scratch memory.
- 12,680 is a lower bound computed from tensor lifetimes. The results give it for both models, plus a host measurement with the `tflite-micro` Python package under WSL if it installs. Host pointers are 64-bit, so that number is an estimate. The real one is `arena_used_bytes()` on the device, during firmware work.
- **Separate issue, for any N/S/V model:** the sketch compares `output[0]` with the threshold. For N/S/V, `output[0]` is P(N), so it would alert on normal beats. The firmware step must use 1 − P(N).

**Run procedure, after approval.**
1. Implement the option and tests, and run both suites.
2. Train: `python scripts/train_cv.py --seeds 42 43 44 45 46 --classes nsv --normalize-rr --pooling gap --artifacts-dir artifacts/dechazal/stage2/item4_gap`. Item1 took about 20 minutes per seed. GAP's epoch count is unknown.
3. Before reading any result, check every run's configuration, that the OOF pool is the same 48,585 beats, and that the R-R statistics equal item1's.
4. Compare: `python scripts/compare_oof.py --runs item1=artifacts/dechazal/stage2/item1_207_fix/cv item4=artifacts/dechazal/stage2/item4_gap/cv --seeds 42 43 44 45 46 --out-dir artifacts/dechazal/stage2/item4`. `--seeds` is required because the default is 42 43 44.
5. Record the results here and report them before item 5 starts.

No seeds, pooling variants or Dense sizes are added after seeing a result.

## Stage 2 item 4 results: global average pooling

**Runs.** item4 is item1's configuration plus `--pooling gap`, seeds 42–46 (`stage2/item4_gap`). The reference is `stage2/item1_207_fix`.
- Checked before reading any score: every run has the intended configuration. Loss weights, fold and final R-R statistics, and the 48,585 OOF beats and their labels are identical to item1's.
- The seeds ran two at a time in separate processes. A short GAP training gave bit-identical weights alone and as three parallel copies.

**Decision metrics: pooled OOF, INT8.** Seeds 42 / 43 / 44 / 45 / 46, then mean ± std. Table: `stage2/item4/oof_comparison.md`.

| Metric | item1 (Flatten) | item4 (GAP) | Gain | Spread | Exceeds / separated |
|---|---|---|---|---|---|
| **S PR-AUC (primary)** | 0.318 / 0.345 / 0.254 / 0.201 / 0.303 = 0.284 ± 0.057 | 0.252 / 0.289 / 0.207 / 0.377 / 0.255 = 0.276 ± 0.064 | −0.008 | 0.064 | no / no |
| S ROC-AUC | 0.890 ± 0.008 | 0.916 ± 0.032 | +0.027 | 0.032 | no / no |
| **V PR-AUC (guard)** | 0.924 / 0.953 / 0.908 / 0.923 / 0.947 = 0.931 ± 0.019 | 0.943 / 0.930 / 0.934 / 0.950 / 0.949 = 0.941 ± 0.009 | +0.010 | 0.019 | no / no |
| V ROC-AUC | 0.984 ± 0.005 | 0.987 ± 0.002 | +0.003 | 0.005 | no / no |

- **Decision: GAP as a drop-in replacement doesn't win. Flatten carries forward, and item1 stays the reference.** S PR-AUC doesn't gain, and is lower in 4 of 5 seeds.
- The V guard holds, also against item1's std alone. The expected V loss from discarding position didn't happen in V vs. N ranking.
- The float rows give the same verdicts. INT8 − float: the largest per-seed gap of any decision metric is 0.007 (S PR-AUC), so the shared scale cost nothing measurable in OOF, although 3–17 of the 32 pooled channels span fewer than 10 levels (final models, 1,000 DS1 beats).

**Descriptive (never decisive):**
- **Per-record S vs. own-N ROC-AUC:** 209 rises to 0.986–0.997 (item1 0.815–0.972). 124 falls to 0.138–0.256 (0.274–0.589). 118, 207, 220 and 223 are at least 0.990 on every seed.
- **Per-record V vs. own-N ROC-AUC** (12 records): 215 is 0.985–0.995 (item1 0.835–0.985). 205 drops to 0.894 in seed 43, and 124 is 0.962–0.990 (0.982–0.993). The rest are close.
- **At each run's selected threshold:**
  - FN side: S recall (flagged abnormal) 0.325 ± 0.066 against 0.455 ± 0.038; V recall 0.887 ± 0.017 against 0.903 ± 0.023.
  - FP side: N false-positive rate 0.012 ± 0.004 against 0.014 ± 0.003.
  - S ↔ V mix-ups: V called S 453 ± 82 against 291 ± 92; S called V 152 ± 61 against 154 ± 29.
- **At target recall 0.90:** 2,708 ± 1,087 N false positives (2,691 ± 362), +P_S 0.169 ± 0.011 (0.160 ± 0.040), +P_V 0.641 ± 0.126 (0.698 ± 0.080). At 0.95: 6,003 ± 3,467 (9,627 ± 806).
- Best epochs are 2–42, so no fold reached the 100-epoch cap.

**GAP training is unstable, and its final models are unusable.**

| DS2, final models (INT8, never used for a choice) | PR-AUC | F1 | FP | FN | Se_S | Se_V |
|---|---|---|---|---|---|---|
| item1 | 0.884 ± 0.020 | 0.809 ± 0.023 | 1,009 ± 594 | 940 ± 399 | 0.438 ± 0.225 | 0.906 ± 0.067 |
| item4 | 0.657 ± 0.287 | 0.455 ± 0.276 | 19,537 ± 19,761 | 602 ± 769 | 0.269 ± 0.289 | 0.600 ± 0.547 |

- Seed 45 flags all 44,218 DS2 normal beats. Seeds 44 and 46 never call a beat V.
- **It isn't a DS2 effect.** On 6,400 of their own training beats, the GAP final models' accuracy is 0.775 / 0.356 / 0.764 / 0.208 / 0.750 in inference mode. With each batch's own statistics in BatchNorm and dropout active, it is 0.935–0.947. The item1 models score 0.960–0.970 in both modes. So the weights fit, and the BatchNorm running averages used at inference don't match them. Why GAP makes this worse was not investigated.
- Validation loss swings from epoch to epoch in the two seeds inspected. In seed 42's first fold it goes 0.17, 1.53, 0.08, 0.05, 0.75.
- Fold models avoid this because early stopping restores the best epoch. The final model trains a fixed number of epochs with no such selection. That is the open final-model problem ("Required before deployment"), much stronger here.
- The fold models are affected too, so GAP's OOF scores may be biased in either direction, by an amount not measured. Picking lucky epochs on the held-out patients would raise them. Stopping before training settles would lower them: 7 of 25 GAP folds have their best epoch at 5 or earlier, against 2 of 25 for item1.
- **What the result covers:** GAP as a drop-in replacement, with everything else unchanged, doesn't win. It doesn't show that GAP can't win with training that suits it. The design covered INT8 scaling, L2 and the epoch cap, but not training stability. A short trial run, looking only at validation loss and training-beat accuracy, would probably have shown the problem.
- A stabilized GAP run is parked for after Stage 2 ("Stage 2 plan", "Parked"). Running it now would add an item after seeing a result.

**Size and arena:**

| | Flatten | GAP |
|---|---|---|
| Parameters (N/S/V) | 202,355 | 7,795 |
| INT8 file, trained | 208.2 KB | 17.5 KB |
| Live tensors at the peak (computed) | 12,680 bytes | 12,680 bytes |
| Arena used, host measurement (seed 42) | 17,152 bytes | 16,752 bytes |

- The host measurement uses the `tflite-micro` Python package on 64-bit Linux. Pointers are 32-bit on the ESP32-S3, and the installed library is an older version, so the device number will differ.
- **Both exceed the sketch's 16,384 bytes on the host.** The Flatten model that carries forward may not fit the 16 KB arena. Measure `arena_used_bytes()` on the device during firmware work, and raise `kTensorArenaSize` if needed.

**Next: item 5,** the AF/flutter normal-beat false-positive recheck, on item1.

## Stage 2 item 5 design: AF/flutter false-positive recheck

Written before any item 5 code or false-positive number. Status: approved on 2026-12-30, before any code or run. The planning read only the annotations: beats per rhythm and class.

**Questions.**
1. Does the carried model (item1) flag normal beats more often in AF or flutter than in sinus rhythm?
2. If so, is it because of the R-R inputs? Stage 1, step 4 inferred that from the rhythm annotations. It was never tested.

**This is a measurement, not an experiment.** It trains nothing and can't change the carried configuration, the threshold or item 6. It uses item1's saved models and predictions, seeds 42–46.

**Change to the plan: select beats by annotated rhythm, not by record.** The plan names 222, 219 and 202 (DS2) and 203 (DS1). The rhythm annotations show that this list doesn't match the question:

| Record | Split | N beats in AF | N beats in flutter | N beats in sinus rhythm | N beats in other rhythms |
|---|---|---|---|---|---|
| 203 | DS1 (OOF fold 0) | 2,052 | 473 | 0 | 4 |
| 201 | DS1 (never held out) | 896 | 0 | 506 | 233 |
| 202 | DS2 | 933 | 104 | 1,024 | 0 |
| 219 | DS2 | 1,754 | 0 | 316 | 12 |
| 222 | DS2 | 188 | 742 | 1,092 | 252 |
| 210 (not in the plan) | DS2 | 2,403 | 0 | 0 | 20 |
| 221 (not in the plan) | DS2 | 1,995 | 0 | 0 | 36 |

(Annotation counts. A few beats at record edges aren't usable.)
- 210 and 221 hold 4,398 of DS2's 8,119 normal beats in AF or flutter (54%), and the plan leaves them out.
- 222 is mostly not in AF or flutter: 1,092 of its 2,274 N beats are in sinus rhythm. Stage 1 counted all of its false positives as AF/flutter.
- So item 5 covers every AF and flutter beat in the OOF pool and DS2. The four planned records are still reported one by one.

**Groups.** A beat's rhythm is the latest rhythm annotation at or before it. AF is `(AFIB`, flutter is `(AFL`, sinus is `(N`, and all others are reported together as "other". AF and flutter are never merged, because flutter can conduct regularly.

**Measurement 1: false-positive rate by rhythm.**
- The share of normal beats flagged abnormal (`abnormal_score` > threshold, INT8), per seed, record and rhythm. For each false positive, whether the model calls it S or V.
- OOF uses the saved predictions. DS2 uses each seed's final model, its `rr_norm.json` and its pooled-OOF threshold. Each threshold is also paired with the seed's threshold for 0.90 OOF abnormal recall, so the answer doesn't rest on one operating point.
- FN side: S and V recall in AF and flutter. Only 2 S beats in the OOF pool and 27 on DS2 are in AF, so S recall there is a count, not a rate.
- **Excess, defined now:** the rate in AF (or flutter) is above the sinus rate by more than the larger of the two seed stds. On DS2 the comparison is within the record for 202, 219 and 222. 203, 210 and 221 have no sinus beats, so they are compared with the pooled sinus beats of the other records, which also mixes in patient differences.

**Measurement 2: does the R-R input cause it?**
- Rescore the same beats with regular timing: `pre_rr` and `post_rr` set to the beat's own `local_mean_rr`, and both ratios set to 1. The spectrogram stays the same. Normalization uses the model's own statistics.
- Each held-out beat is rescored by the fold model that didn't train on its record.
- **Reading, fixed now:** if at least half of a group's false positives disappear (mean over seeds), the R-R input is the main cause there. If fewer do, it isn't.
- Controls: sinus normal beats that were not flagged (few should become flagged), and flagged S beats (many should be lost, since S detection relies on R-R).

**Measurement 3: change since Stage 1 (record level only).** DS2 false positives of 222, 219 and 202, and OOF false positives of 203, for the Stage 1 runs, step 1b and item1 at seeds 42–44, from saved files. Several settings changed between them, so this shows the total change and not its cause.

**What each result means.**

| Result | What gets recorded |
|---|---|
| No excess | AF/flutter stops being listed as a known limitation |
| Excess, mainly from R-R | Known limitation: timing alone can't separate normal AF beats from S. Any fix is a new idea for after Stage 2 |
| Excess, not mainly from R-R | Known limitation, and Stage 1's explanation is corrected |

**Limits.**
- OOF has one AF patient (203) and DS2 has five. Results are read per patient, and beat counts are not treated as independent evidence.
- DS2 is descriptive, as in every step. No DS2 number may shape item 6.
- The DS2 numbers inherit the open final-model problem. Item1's final models score 0.960–0.968 on their own training beats, so they don't have item 4's failure.
- Wide-QRS false positives and record 124's `J` beats stay known limitations and are not re-measured.

**Implementation.**
- One new script, `scripts/rhythm_fp.py`, writing to `artifacts/dechazal/stage2/item5/`. No change to `ecg/` or the training scripts.
- Checks inside the script, which stop it on failure:
  - its beat list matches `build_dataset` and the saved OOF rows in record, symbol and order
  - rescored OOF beats reproduce the saved INT8 scores exactly
  - DS2 false positives per record match each run's `per_record_metrics.csv`
- Tests on synthetic data: rhythm assignment at and between annotations, the regular-timing substitution, and the excess rule.

## Stage 2 item 5 results: AF/flutter false-positive recheck

`scripts/rhythm_fp.py` on item1's saved models, seeds 42–46, INT8. Full tables: `stage2/item5/rhythm_fp.md`. The consistency checks passed on every seed: rescored OOF beats equal the saved INT8 scores, and DS2 false positives match per record.

**Answers.**
1. **Yes in some patients, not in all.** Two of the six patients with scored AF or flutter (203 and 222) have a clear excess of false positives. 210, 219 and 221 don't.
2. **R-R timing is the main cause by the rule fixed in the design,** but a control shows that the test is less specific than the design assumed.

**AF/flutter stays a known limitation.** The carried configuration doesn't change.

**Measurement 1: false-positive rate on normal beats, at each seed's selected threshold.**

| Record | Rhythm | Normal beats | FP, seeds 42 / 43 / 44 / 45 / 46 | Rate | Sinus rate | Excess | Excess at the 0.90-recall threshold |
|---|---|---|---|---|---|---|---|
| 203 (OOF) | AF | 2,050 | 511 / 217 / 320 / 471 / 368 | 0.184 ± 0.058 | 0.003 (other records) | **yes** | yes |
| 203 (OOF) | flutter | 473 | 151 / 80 / 116 / 161 / 124 | 0.267 ± 0.067 | 0.003 (other records) | **yes** | yes |
| 222 (DS2) | AF | 188 | 106 / 105 / 34 / 68 / 108 | 0.448 ± 0.174 | 0.025 (same record) | **yes** | yes |
| 222 (DS2) | flutter | 741 | 396 / 428 / 205 / 315 / 378 | 0.465 ± 0.119 | 0.025 (same record) | **yes** | yes |
| 202 (DS2) | AF | 932 | 259 / 107 / 2 / 3 / 50 | 0.090 ± 0.115 | 0.000 (same record) | no | yes |
| 202 (DS2) | flutter | 104 | 80 / 72 / 0 / 0 / 26 | 0.342 ± 0.370 | 0.000 (same record) | no | yes |
| 210 (DS2) | AF | 2,401 | 173 / 37 / 2 / 3 / 25 | 0.020 ± 0.030 | 0.008 (other records) | no | no |
| 219 (DS2) | AF | 1,752 | 199 / 73 / 2 / 31 / 125 | 0.049 ± 0.045 | 0.117 (same record) | no | no |
| 221 (DS2) | AF | 1,993 | 117 / 15 / 0 / 5 / 67 | 0.020 ± 0.025 | 0.008 (other records) | no | no |

- 202 has no false positives in sinus rhythm at any seed, and 2–259 in AF. It fails the excess rule at the selected threshold only because its rate varies so much with the seed.
- 219 is flagged more often in sinus rhythm than in AF, so AF isn't what separates its false positives.
- 203 has no sinus beats, so its excess can't be separated from other differences between patients. 222's can, because it is measured within the record.
- **AF and flutter hold most of the false positives.** At the selected threshold they are 81% of the OOF false positives, from 5.7% of the normal beats, and all of them come from 203. On DS2 they are 72%, from 18%.
- **FN side:** V recall is not lower in AF: 0.972 in 203 (sinus, other records: 0.913) and 0.956 on DS2 (sinus 0.948). Of the S beats in AF, 1.4 of 2 are flagged in the OOF pool and 12.2 of 27 on DS2 (means over seeds), too few for a rate.

**Measurement 2: false positives that disappear with regular timing** (mean over seeds with false positives):

| Record, rhythm | Selected threshold | 0.90-recall threshold | Called S (selected) |
|---|---|---|---|
| 203 AF | 92% | 71% | 67% |
| 203 flutter | 82% | 55% | 59% |
| 222 AF | 92% | 81% | 84% |
| 222 flutter | 76% | 55% | 66% |
| 202 AF | 97% | 86% | 97% |
| 202 flutter | 47% | 16% | 99% |

- In every group with an excess at the selected threshold, at least half disappear. So R-R is the main cause there, as Stage 1 inferred.
- 202's flutter is the exception: most of its false positives stay at both thresholds. It has 104 beats.
- **Controls:**

| Beats | OOF, selected | OOF, 0.90 recall | DS2, selected | DS2, 0.90 recall |
|---|---|---|---|---|
| Unflagged sinus N, newly flagged | under 0.1% | 0.2–0.5% | 0.3% or less | 0.1–2.1% |
| Flagged S, lost (mean) | 80% | 76% | 98% | 95% |
| Flagged V, lost (mean) | 48% | 27% | 47% | 24% |
| Sinus false positives, gone (mean) | 65% | 42% | 71% | 47% |

- **The V row was added after seeing the first results,** to check whether regular timing lowers every score. It partly does: the model loses about half of its V detections at the selected threshold, so V also depends on timing, not only on shape. The 50% bar is therefore weak evidence by itself.
  - AF false positives in 203 and 222 (92%) go well beyond the V level and are close to the S level. For AF the conclusion is firm.
  - Flutter (76–82%, and 55% at the 0.90-recall threshold) is closer to the V level. Timing contributes, but shape may too.
- Timing also explains most sinus false positives, so this isn't specific to AF. AF and flutter produce more beats with that timing.

**Measurement 3: record-level false positives since Stage 1,** seeds 42 / 43 / 44, each run at its own threshold:

| Record | Stage 1 | Step 1b | item1 |
|---|---|---|---|
| 203 (OOF) | 225 / 152 / 65 | 487 / 170 / 330 | 663 / 297 / 436 |
| 222 (DS2) | 203 / 712 / 491 | 551 / 322 / 545 | 581 / 564 / 248 |
| 219 (DS2) | 0 / 190 / 4 | 25 / 4 / 193 | 275 / 105 / 2 |
| 202 (DS2) | 1 / 93 / 2 | 15 / 60 / 167 | 339 / 179 / 2 |

- 203's false positives rose from a mean of 147 to 465, and 222's stayed at about 465. Stage 2 has not reduced this problem. Features, loss, output classes and thresholds all changed between these runs, so the cause of the rise is not identified.

**What this means for the device.** For patients like 203 and 222, 18–47% of normal beats in AF or flutter would raise an alarm. One beat's timing can't tell a normal AF beat from an early S beat. A rhythm-level AF check that marks or holds back S calls is an idea for after Stage 2. It is not added to the list.

**Not answered:** why 210 and 221, which are in AF almost throughout, have few false positives. DS1 has only one scored AF patient, so OOF can't show how common the problem is.

**Next: item 6,** SVDB/INCART added to training only. It needs its own design first, and no DS2 number from this section may shape it.

## Stage 2 item 6 design: new patients from INCART, at a fixed class mix

Second version, written before any item 6 code, signal download or run. Status: approved on 2026-12-30, before any of them. The first version (SVDB and INCART together, all usable beats) was rejected before any run: patients, class mix, amount of training and equipment all changed at once.

**The question.** Does training on beats from new patients improve S detection on unseen MIT-BIH patients, when the class mix and the amount of training stay the same?

**Three arms.** Seeds 42–46 each, item1's configuration (nsv_matched, `--normalize-rr`, lookback 10).

| Arm | Training view of each fold model | Role |
|---|---|---|
| item1 (saved, not retrained) | DS1 | Reference |
| repeat (new) | DS1 + the same DS1 beats again, with new jitter | Control: twice the training, no new patients |
| incart (new) | DS1 + as many INCART beats of each class | Candidate |

**incart against repeat is the clean comparison.** What is held equal, for every fold and seed:
- **Number of training rows** and steps per epoch.
- **Class mix.** The added N, S and V counts equal the fold's own DS1 counts, for example 11,400 / 555 / 3,178 in fold 0. The fixed class weights then give the same loss balance as item1.
- **R-R normalization and INT8 calibration.** Both use only the DS1 part of the training view, so held-out beats get the same inputs in both arms.
- **Everything else:** architecture, loss, jitter, early stopping, held-out folds. The OOF pool (48,585 beats) and DS2 stay MIT-BIH only.

**What still can't be separated.** INCART patients come with INCART's equipment, lead placement and annotators. No outside database avoids this, and MIT-BIH has no unused patients. So a win means "adding INCART patients helps", not "any new patients would help".

**Why INCART only.** From the header files, and the beat labels read in memory. No signals were read.

| | INCART | SVDB, 41 calibrated records | SVDB, all 78 | European ST-T | Icentia11k |
|---|---|---|---|---|---|
| Lead close to MLII | **yes, II** | unnamed | unnamed | no (MLIII, MLI, V1–V5) | no (modified lead I) |
| Amplitude calibrated | **every channel** | yes | 37 are not | yes | not checked |
| Same patients as MIT-BIH | **not plausible** (St. Petersburg) | can't be ruled out | can't be ruled out | not plausible (European) | not plausible (Canada) |
| S beats | 1,960 | 2,351 | 12,198 | 1,095 | 19 million |
| Patients with S beats | 19 of 32 | not counted | 73 of 78 records | 65 of 90 records | not counted |

- MIT-BIH was recorded in Boston. "Not plausible" is a judgment from where the recordings were made. No file links patients across databases.
- INCART's patient numbers are in its headers, so its 75 records are grouped into 32 patients.
- SVDB has the most S beats of the first four, but its leads and patient overlap can't be settled from what PhysioNet publishes.

**How the INCART beats are drawn.**
- For each fold and class, the needed number is drawn at random, spread as evenly over patients as the data allows. The draw depends on the seed, so the seed spread includes it.
- For the final model that means at most 413 N, 259 S and 174 V beats per patient. S beats come from 19 patients, and one patient gives at most 27% of them. In DS1, record 209 gives 41%.
- **One dose only: DS1 doubled.** Tripling it would take 56% of the added S beats from one patient.
- S diversity is still limited. Only 6 INCART patients have 20 or more S beats, against 7 in DS1.

**Class percentages are not varied here.** Each extra percentage is another chance to win by luck on the same OOF pool. Step 2b already changed the class balance through the loss weights, and S didn't improve.

**Decision.** The metric is pooled-OOF INT8 S PR-AUC. "Beats" means a gain above the larger seed std of the pair, the rule used throughout Stage 2.

| incart beats item1 | incart beats repeat | Conclusion | Carried forward |
|---|---|---|---|
| yes | yes | New INCART patients help | incart, if the V guard holds |
| yes | no | The gain can't be told apart from longer training | item1 |
| no | either | No detectable gain | item1 |

- **V guard:** V PR-AUC must not fall below item1's or repeat's by more than the pair's larger seed std. If it does, item1 carries forward.
- **repeat is a control, not a candidate.** It is not adopted, even if it beats item1.
- Item1 is 0.284 ± 0.057, so incart needs at least 0.341.
- Stage 2 stops after this item in every case.

**What this experiment can detect.** Simulated with 5 seeds, normal scores and a seed std of 0.057 in every arm:

| True S PR-AUC gain | Chance that incart beats both |
|---|---|
| 0 | 1% (5% against item1 alone) |
| 0.06 | 26% |
| 0.08 | 50% |
| 0.10 | 70% |
| 0.12 | 86% |

A false win is unlikely. A real gain below about 0.10 can easily be missed, so "no detectable gain" must not be reported as "no effect". These chances cover seed variation only, not the choice of patients.

**Preprocessing.**
- Lead `II`, resampled to 360 Hz (`scipy.signal.resample_poly`), then the existing filter and feature code. Annotation positions are scaled and rounded.
- `SYMBOL_MAP` is unchanged. INCART's F, n, Q and B beats (258) are dropped but count as R-R neighbors, as in MIT-BIH.

**Measured on DS1 beforehand** (scratch scripts, no training):
- **Sampling rate is not a problem.** Resampling DS1 to 257 Hz and back changed no S or V PR-AUC of item1's fold models by more than 0.001, on all five seeds.
- **Amplitude matters.** Halving it lowers item1's mean S PR-AUC from 0.284 to 0.231. That is why uncalibrated records are excluded.
- **The alignment check works.** The distance from each annotation to the largest filtered peak within 150 ms has a median within 1 sample in all 22 records.

**Checks after the download, before any training.** The limits are judgment calls, fixed now. "Stop" means report to the user.

| # | Check | If it fails |
|---|---|---|
| 1 | All 75 records match PhysioNet's SHA-256 list | Stop |
| 2 | Alignment: a record's median distance is at most 8 samples, the range of the training jitter (INCART's positions are automatic) | Drop the record. Stop if more than 7 are dropped |
| 3 | Lead: item1's final models, which never saw INCART, separate its V from N with a mean ROC-AUC of at least 0.80 | Stop |
| 4 | Amplitude: the median over records of the QRS peak is within DS1's record range (0.66–3.04 mV) | Stop |
| 5 | After any drops, every fold's class counts can be met with at most 35% of S from one patient | Stop |

**Reported, never decisive:** S and V ROC-AUC, float rows, INT8 minus float, thresholds, operating points, +P for S and V, S ↔ V mix-ups, S AUC per record, S PR-AUC without 209, 203's false positives in AF and flutter, best epochs, and DS2.

**Implementation.**
- `ecg/data.py`: an INCART loader that reuses `extract_beats_from_record`. Ids look like `incartdb/I01`.
- `ecg/cv.py`: a function that draws a given number of beats per class, spread evenly over patients.
- `scripts/train_cv.py`: `--extra-train {none,repeat,incart}`, default `none`. It goes into `run_config` and `DEFAULT_CONFIG`, so one directory can't mix arms. DS1's own rows stay identical in all arms.
- `scripts/check_incart.py`: the five checks, written to `stage2/item6/`.
- Data goes to `data/incartdb`, which git ignores. The README gets the citation.

**Tests.**
- repeat and incart have equal class counts, in every fold and in the final model.
- Normalization statistics and calibration beats are the same in all three arms.
- No held-out record is in its fold's added beats, repeats included. INCART beats are never in the OOF pool or DS2.
- The draw is even over patients, repeatable for a seed, and raises an error if a class has too few beats.
- Resampling keeps beat positions and R-R intervals. A missing lead raises an error.
- Without `--extra-train`, the training view is unchanged.
- The fast and slow suites pass before any training.

**Run procedure, after approval.**
1. Write the code and tests, and run both suites.
2. Download INCART (564 MB zipped, 795 MB unpacked), run the five checks and report. Training starts only if none says stop.
3. Train both new arms, seeds 42–46, in `stage2/item6_repeat` and `stage2/item6_incart`.
4. Before reading any score, confirm each run's configuration, class counts, normalization statistics and OOF pool.
5. Run `compare_oof.py` twice with all five seeds, against item1 and against repeat.
6. Record and report the result. The final-model procedure doesn't start before that.

No databases, doses, percentages, caps or seeds are added after seeing a result.

## Stage 2 item 6 results: INCART patients in training

**Runs.** `stage2/item6_repeat` and `stage2/item6_incart`, seeds 42–46. The reference is `stage2/item1_207_fix`.
- All five checks passed before training (`stage2/item6/incart_checks.md`). Four records failed the alignment check and were dropped (I17, I69, I74, I75; limit 7). That leaves 31 patients with N beats, 19 with S and 30 with V.
- Patient 2's records (I03–I05) have a very low amplitude, about 0.18–0.22 mV. They stayed in, because the preset check tests the median over records.
- Checked before reading any score: every run has the intended configuration. Fold and final R-R statistics, and the 48,585 OOF beats and labels, are identical to item1's. The added N, S and V counts are equal between repeat and incart in every fold and final model.
- Training was stopped twice because the computer ran low on memory. Unfinished seeds were retrained from the start, each in its own process. Every fold resets its random state from the seed, and the code didn't change.

**Decision metrics: pooled OOF, INT8.** Tables: `stage2/item6/vs_item1/` and `stage2/item6/vs_repeat/`.

| Metric | item1 | repeat (control) | incart |
|---|---|---|---|
| **S PR-AUC (primary)** | 0.318 / 0.345 / 0.254 / 0.201 / 0.303 = 0.284 ± 0.057 | 0.217 / 0.425 / 0.199 / 0.235 / 0.378 = 0.291 ± 0.103 | 0.260 / 0.368 / 0.182 / 0.230 / 0.234 = 0.255 ± 0.069 |
| **V PR-AUC (guard)** | 0.931 ± 0.019 | 0.943 ± 0.010 | 0.946 ± 0.014 |
| S ROC-AUC | 0.890 ± 0.008 | 0.890 ± 0.048 | 0.911 ± 0.031 |
| V ROC-AUC | 0.984 ± 0.005 | 0.988 ± 0.002 | 0.991 ± 0.002 |

| incart against | S PR-AUC gain | Spread | Beats it? |
|---|---|---|---|
| item1 | −0.030 | 0.069 | no |
| repeat | −0.036 | 0.103 | no |

- **Decision: no detectable gain. item1 carries forward.** The V guard holds. The float rows give the same verdicts.
- **This doesn't show that INCART has no effect.** The design could miss a real gain below about 0.10. repeat's seed std (0.103) is also larger than the 0.057 assumed in the power simulation, so the comparison with repeat was weaker than planned.
- repeat doesn't beat item1 either (+0.006), so doubling the training on the same beats gave no detectable gain.
- INT8 − float: at most 0.008 for any seed and decision metric.

**Descriptive (planned, never decisive):**

| | item1 | repeat | incart |
|---|---|---|---|
| Threshold | 0.520 ± 0.120 | 0.610 ± 0.065 | 0.440 ± 0.042 |
| S recall (flagged abnormal) | 0.455 ± 0.038 | 0.388 ± 0.149 | 0.520 ± 0.053 |
| V recall (flagged abnormal) | 0.903 ± 0.023 | 0.891 ± 0.010 | 0.922 ± 0.005 |
| N false positives | 620 ± 139 | 562 ± 145 | 841 ± 138 |
| N false positives at recall 0.90 | 2,691 ± 362 | 3,072 ± 1,862 | 1,709 ± 355 |
| +P_S / +P_V at recall 0.90 | 0.160 / 0.698 | 0.216 / 0.629 | 0.309 / 0.727 |
| S called V / V called S | 154 / 291 | 126 / 235 | 156 / 311 |
| S PR-AUC without 209 | 0.342 ± 0.130 | 0.331 ± 0.055 | 0.259 ± 0.068 |
| 203: normal beats flagged in AF | 18.4% ± 5.8 | 18.2% ± 5.6 | 29.4% ± 5.1 |
| 203: normal beats flagged in flutter | 26.7% ± 6.7 | 24.7% ± 7.7 | 33.1% ± 6.6 |
| S PR-AUC on P(S) instead of 1 − P(N) | 0.333 ± 0.034 | 0.371 ± 0.119 | 0.434 ± 0.045 |

- **Per-record S vs. own-N ROC-AUC:** 124 is 0.467–0.673 with incart (item1 0.274–0.589, repeat 0.187–0.498). 209 is 0.939–0.976 (item1 0.815–0.972, repeat 0.882–0.996). 118, 207, 220 and 223 are at least 0.961 on every seed.
- Best epochs are 2–55, so no fold reached the 100-epoch cap.
- DS2, final models (INT8, never used for a choice): PR-AUC 0.884 ± 0.020 (item1), 0.866 ± 0.026 (repeat), 0.878 ± 0.016 (incart). Se_S 0.438 ± 0.225, 0.338 ± 0.190, 0.266 ± 0.102.

**Exploratory: record 203 (not planned, computed after the decision was known).** Without 203, S PR-AUC is 0.531 ± 0.022 (item1), 0.534 ± 0.143 (repeat) and 0.625 ± 0.047 (incart).
- So 203's AF and flutter beats probably explain why incart's pooled S PR-AUC isn't higher. This is the limitation measured in item 5.
- **It can't change the decision.** Dropping the one record that hurts a candidate, after seeing the result, is the choice the fixed rule exists to prevent. incart's lead over repeat there (0.091) is also within repeat's seed std (0.143).
- Why INCART makes 203 worse was not investigated.

**Stage 2 is finished.** The configuration carried forward is item1. Next is the final-model procedure ("Required before deployment"), then one DS2 evaluation, then firmware.

## Final-model procedure design

Written before any code or training. Status: approved on 2026-12-30, before either. In the code, the decay arm is called `cosine`.

**The question.** How do we train the one model that goes on the device, so that its held-out results and its threshold can be trusted?

**The problem.** Today the threshold is chosen on one kind of model and used on another:

| | Fold models (they set the threshold) | Final model (it gets deployed) |
|---|---|---|
| Training length | Stops at the best epoch on the held-out patients, the same patients it is scored on | Fixed: the median of the folds' best epochs |
| Model kept | The best epoch | Whatever the last epoch gives |

So no cross-validation number describes a model made the way the final model is made.

**Measured beforehand, on DS1 only and without training** (scratch scripts):
- **The last epoch is partly luck.** In the logs of item 6's repeat runs (25 folds), the held-out loss at a late epoch is typically 1.56× that of the best epoch. It varies between neighboring late epochs with a std of 0.36 in log loss. Item1's own logs weren't kept, and repeat trains on twice the rows, so item1's numbers may differ.
- **The known collapse is visible without DS2.** Training keeps only the first 600 normal beats per record. The table shows how often the final models flag the later, unused normal beats of the same patients (9,000 sampled, 201 left out; also 114 and 207 for step 1, whose features changed later):

| Final models | Unused DS1 normal beats flagged | DS2 false positives (already on record) |
|---|---|---|
| step 1, seed 44 | **30.8%** | 12,917 |
| step 1, seeds 42 / 43 | 0.2% / 0.4% | 96 / 300 |
| item1, seeds 42–46 | 0.4–1.1% | 328–1,724 |

- So seed 44 was a bad model, not only a threshold that didn't suit DS2's patients.
- **The threshold carries over poorly to some patients, and training can't fix that.** With item1, a threshold chosen on four folds flags 3.8–18.2% of the normal beats in the fold with 203, 209 and 215. In the other folds it is at most 0.5%. The F1 of such thresholds is 0.748–0.860 over the seeds, against 0.823–0.860 for the pooled threshold.

**Change 1: fold models are trained exactly like the final model.** Every model trains for the same fixed number of epochs, and the last epoch is kept. No held-out beat affects training. The pooled OOF scores then describe the deployed procedure, and the early-stopping bias is gone.
- **The length is 17 epochs, for every fold, seed and arm.** It is the median of item1's 25 best epochs (3–33). It isn't tuned further. Those best epochs were chosen on held-out beats, so a small bias remains in this one number.

**Change 2, tested: let the learning rate decay.** Two arms, seeds 42–46, item1's configuration:

| Arm | Learning rate | Role |
|---|---|---|
| constant | 0.001 throughout, as now | Reference |
| decay | 0.001 falling to 0 along a half cosine over the 17 epochs | Candidate |

- Everything else is equal, so a difference comes from the schedule.
- With decay the weights settle at the end, so the last epoch should depend less on luck. That is the expectation, not a measurement.

**Decision.**
- **Metric:** held-out data loss of the INT8 models: the training loss without L2, with probabilities clipped at half an INT8 step (1/512). Take the log per fold, then average the five folds, which gives one number per seed. The log keeps fold 0, whose loss is about ten times the others', from deciding alone.
- **decay wins** if its mean is lower by more than the larger seed std of the two arms. Otherwise constant is used, the simpler choice.
- **Floor for the chosen arm:** S and V PR-AUC must not fall below item1's by more than the pair's larger seed std (item1: S 0.284 ± 0.057, V 0.931 ± 0.019). If decay wins but fails the floor, constant is used if it passes. If neither passes, stop and report.
- **What it can detect** (rough simulation from repeat's logs, validation loss with L2): a loss 20% lower is found about 51% of the time, 30% lower about 93%, and a false win happens about 1% of the time.

**Checks on every final model, before DS2.** They use DS1 only. The limits are judgment calls, fixed now.

| Check | Limit | Known values |
|---|---|---|
| Unused DS1 normal beats flagged at the OOF threshold | at most 3% | item1 0.4–1.1%, the collapsed model 30.8% |
| Accuracy on its own training beats, inference mode | at least 0.90 | item1 0.960–0.970, item 4's failed models 0.208–0.775 |

- These catch a broken model. They can't show that a model works on new patients.
- If a final model of the chosen arm fails, stop and report. No reseeding and no retraining until one passes.

**Which model is deployed: seed 42, fixed now.** Picking the best of five seeds by any score would be a choice made by luck. The other four show how much the procedure varies.

**Threshold.** As now: the F1-optimal threshold on the pooled OOF INT8 scores of the same seed. The result also reports the F1 with thresholds chosen on the other four folds, the more honest estimate for new patients.

**DS2 is evaluated once,** after the arm is chosen and the checks pass, for all five seeds. Seed 42 is the result for the device.
- Until then the new runs don't score DS2 at all. The code needs an option for that, because `train_cv.py` always does it.
- DS2 isn't fully unseen: earlier steps reported it for many models. It was never used for a choice, but the numbers were visible.
- Whatever DS2 shows, nothing is retuned afterwards.

**Alternatives left out:**

| Alternative | Why not |
|---|---|
| Nested validation (inner patient split picks the epoch) | Removes the bias in the folds, but the final model would still end on a blind epoch, or give up patients for early stopping |
| Averaging several models on the device | Five times the flash and inference time |
| Averaging the weights of the last epochs | Needs BatchNorm statistics recomputed, the part that failed in item 4. More code than a schedule |

**Implementation.**
- `scripts/train_cv.py`: `--fixed-epochs N` (no validation data, no early stopping, fold and final models alike), `--lr-schedule {constant,cosine}` and `--no-ds2`. The first two go into `run_config` and `DEFAULT_CONFIG`. The defaults keep today's behavior.
- One new script for the decision table and the final-model checks, and one that runs the DS2 evaluation from saved models. Outputs go to `artifacts/dechazal/final/`.

**Tests.**
- With `--fixed-epochs`, changing the held-out beats doesn't change a fold model's weights.
- With `--no-ds2`, DS2 is never loaded. The DS2 script refuses to run without a recorded decision and passed checks.
- The cosine schedule starts at 0.001 and ends at 0.
- Without the new options, the training call is unchanged.
- The unused-normal check leaves out every beat used in training, and fails on a model that flags everything.
- The fast and slow suites pass before any training.

**Run procedure, after approval.**
1. Write the code and tests, and run both suites.
2. Train both arms, one model at a time, with one process per seed. Estimate: about 2 hours, from about 100 epochs per seed and arm.
3. Check every run's configuration, R-R statistics and OOF pool before reading a score.
4. Apply the decision and the final-model checks. Report before touching DS2.
5. After a go-ahead: the DS2 evaluation, then the report. Firmware is a separate step.

No arms, epoch counts, seeds or limits are added or changed after seeing a result.

## Final-model procedure results

**Outcome: stop. Neither arm passes the floor, so no model is chosen.** DS2 wasn't loaded or scored, and nothing is exported. `scripts/final_ds2.py` stays locked, because `decision.json` has no chosen arm.

**Runs.** `artifacts/dechazal/final/{constant,cosine}`, seeds 42–46, 17 epochs for every model. All ten finished. Before scoring, `scripts/final_checks.py` confirmed each run's configuration, R-R statistics and OOF beats. Full tables: `artifacts/dechazal/final/final_checks.md`. A separate script reproduced the log loss and both PR-AUCs.

**Decision** (pooled OOF, INT8, mean ± std over 5 seeds):

| Metric | item1 (early stopping) | constant | cosine |
|---|---|---|---|
| **Log loss (lower is better)** | −4.338 ± 0.116 | −3.814 ± 0.087 | −3.094 ± 0.074 |
| **S PR-AUC** | 0.284 ± 0.057 | 0.145 ± 0.052 | 0.151 ± 0.028 |
| **V PR-AUC** | 0.931 ± 0.019 | 0.879 ± 0.033 | 0.899 ± 0.011 |
| F1, pooled threshold | 0.836 ± 0.015 | 0.776 ± 0.026 | 0.794 ± 0.012 |
| F1, threshold from the other four folds | 0.811 ± 0.044 | 0.733 ± 0.076 | 0.765 ± 0.017 |
| S recall / V recall | 0.455 / 0.903 | 0.299 / 0.865 | 0.284 / 0.861 |
| Normal beats flagged | 1.4% | 2.0% | 1.4% |

| Check | Change | Allowed | Passed |
|---|---|---|---|
| cosine's log loss is lower than constant's | 0.721 higher | lower by more than 0.087 | no |
| constant, S floor | −0.139 | −0.057 | **no** |
| constant, V floor | −0.052 | −0.033 | **no** |
| cosine, S floor | −0.133 | −0.057 | **no** |
| cosine, V floor | −0.032 | −0.019 | **no** |

**The ten final models themselves pass both checks.** They flag 0.04–0.55% of the unused DS1 normal beats (limit 3%) and reach 0.951–0.986 accuracy on their own training beats (limit 0.90). None is broken like step 1's seed 44. These checks can't show that a model works on new patients.

**What it means:**
- **Item1's OOF numbers are optimistic, by more than the floor allowed for.** Its fold models stopped at the best epoch for the patients they were scored on. The constant arm removes that choice, and the held-out loss becomes 1.7 times as high. The 1.56 measured beforehand on item 6's logs pointed the same way.
- **Item1's final models were made almost like the constant arm:** no early stopping, constant learning rate, 9–18 epochs. So the constant arm's numbers probably describe them better than item1's own OOF numbers do. This is an inference.
- **The floor was partly a design mistake.** It asked models trained without held-out information to match a reference that used it. The design named the bias but didn't allow for its size. The floor isn't relaxed after the fact.
- **The two effects can't be separated here.** Stopping early on the scored patients gives an unfair advantage, but stopping early may also truly help. A run that early-stops on other patients would tell them apart.
- **cosine fits the training patients more closely** (final models 0.982–0.986 training accuracy, constant 0.951–0.968), but its held-out loss is 3.5 times item1's. Its PR-AUCs are close to constant's. More confident mistakes on new patients would explain that, but it wasn't tested.
- Stage 2 compared configurations that all had the same early stopping. Its choices aren't overturned, but its absolute OOF values are too high.

**By fold (descriptive):**

| Fold | S PR-AUC item1 / constant / cosine | V PR-AUC item1 / constant / cosine |
|---|---|---|
| 0 (209, 203, 215) | 0.087 / 0.069 / 0.069 | 0.726 / 0.724 / 0.775 |
| 1 (207, 106, 112, 122) | 0.796 / 0.808 / 0.805 | 0.986 / 0.955 / 0.973 |
| 2 (118, 119, 116, 205) | 0.964 / 0.965 / 0.869 | 0.998 / 0.994 / 0.976 |
| 3 (220, 208, 230, 115, 114) | 0.778 / 0.720 / 0.668 | 0.999 / 0.999 / 0.999 |
| 4 (223, 124, 109, 108, 101) | 0.353 / 0.099 / 0.034 | 0.833 / 0.754 / 0.714 |

- Fold 4 loses most S PR-AUC. It is also flagged more often: 1.6% (constant) and 1.3% (cosine) of its normal beats, against 0.2% with item1.
- Record 203 doesn't explain the drop: without it, S PR-AUC is 0.531 (item1), 0.311 (constant) and 0.301 (cosine).
- Quantization isn't the cause: INT8 minus float averages at most 0.003 on both PR-AUCs.

**Next.** Any new procedure needs its own design and approval before code or training. No arm, epoch count, seed or limit was changed here.

## Final-model procedure 2 design: early stopping on separate patients

Written before any code or training. Status: approved on 2026-12-30, before either, including dropping the floor against item1.

**The question.** Does early stopping help on new patients when the patients who decide the stopping point are never scored?

**Why it's open.** Item1's folds stopped on the patients they were scored on, and reached S PR-AUC 0.284. Without early stopping (`constant`), it is 0.145. The gap mixes an unfair advantage with any real benefit.

**The change.** Each model sets aside one group of DS1 patients, the stop group. They aren't trained on and aren't scored by that model. Everything else is item1's configuration, seeds 42–46.

| Model | Scored on | Stop group | Trained on |
|---|---|---|---|
| Fold 0 / 1 / 2 / 3 / 4 | fold 0 / 1 / 2 / 3 / 4 | fold 1 / 2 / 3 / 4 / 0 | the other three folds + 201 |
| Final model | nothing in DS1 | fold 4 | folds 0–3 + 201 |

- The existing folds are reused, so there are no new patient lists to choose. Each fold is the stop group once.
- Taking the next fold never removes both LBBB records (109, 207) or both RBBB records (118, 124) from training. Taking the fold after that would.
- The final model stops on fold 4, because of its beats: it has two patients with more than 20 S beats (223, 124; the other folds have one each) and V beats in four of five records. Fold 4 is also where `constant` lost the most S PR-AUC, which was known when this was written.
- Early stopping works as in item1: `val_loss`, patience 12, best epoch restored, at most 100 epochs.
- R-R statistics and INT8 calibration use only the patients trained on.

**Separating the causes.** The candidate differs from `constant` in two ways: it chooses its epoch, and it trains on fewer patients. To tell them apart, every fold run also saves its weights after epoch 17. A run that would stop earlier continues to epoch 17 for this, without changing which epoch early stopping picks.

| Name | Patients trained on | Epoch | Source |
|---|---|---|---|
| `constant` (reference) | all but the scored fold | 17 | already trained |
| `separate17` (explains, never chosen) | also without the stop group | 17 | same runs as the candidate |
| `separate` (candidate) | also without the stop group | chosen by the stop group | new |

- `separate` − `separate17` is the effect of choosing the epoch. Data and random state are the same.
- `separate17` − `constant` is the cost of fewer patients. It includes fewer training steps, because an epoch is shorter.

**Decision** (pooled OOF, INT8, the same 48,585 beats):
- **Win:** `separate`'s mean S PR-AUC is higher than `constant`'s by more than the larger seed std of the two. `constant` has 0.145 ± 0.052, so `separate` needs more than 0.197, or more if its own std is larger.
- **Guard:** its V PR-AUC isn't lower than `constant`'s (0.879 ± 0.033) by more than the larger seed std.
- This is Stage 2's rule. Log loss was the last design's metric. It is only reported here, because `constant` failed on S and V detection, and a lower loss alone wouldn't fix that.

| Outcome | What happens |
|---|---|
| Win, guard holds, final models pass their checks | `separate` is the procedure. Report, then ask for the DS2 go-ahead. |
| Anything else | Stop and report. `constant` isn't adopted automatically, because it failed its own approved floor. Whether it is good enough is the user's decision. |

- **The old floor against item1 is dropped.** This changes a rule after seeing a result, so it needs explicit approval. The reason: item1's numbers use information that no deployable procedure has. They are still reported next to the new ones.
- **A win means "better than `constant`", not "good enough".** An S PR-AUC of 0.2 would still be poor. The report gives recall and false alarms so that can be judged before DS2.
- **This is the last training procedure tested on DS1.** More attempts would make a lucky win more likely.

**What it can detect** (simulation, normal seed noise, `constant`'s measured values as the reference):

| True gain in S PR-AUC | Chance of a win, candidate std 0.05 | Candidate std 0.08 |
|---|---|---|
| 0 | 1% | 3% |
| 0.05 | 39% | 27% |
| 0.07 | 72% | 44% |
| 0.10 | 96% | 71% |
| 0.139 (all of item1's advantage) | 100% | 92% |

So no win means "no large gain", not "no gain". The simulation covers seed noise only, not the choice of patients.

**Measured beforehand, from item 6's logs, without training.** They show how much the best epoch depends on the patients. The value is the held-out loss relative to the fold's own best epoch:

| Epoch used | repeat (25 folds) | incart (25 folds) |
|---|---|---|
| Fold's own best (the unfair choice) | 1.00× | 1.00× |
| Epoch 8 (about as many steps as 17 epochs here) | 1.91× | 1.44× |
| The next fold's best epoch, same seed | 1.60× | 1.45× |

- Best epochs range from 2 to 55, and one group's best epoch suits another group only a little better than a fixed one, or not at all.
- This is only a hint. It moves an epoch number between two different models. The candidate picks the epoch of the same model that is scored, which could work better.
- **Expectation (a guess):** much of item1's advantage was unfair, and a win is uncertain. The run is still worth it: it is cheap and settles the open question.

**Main risks:**
- **S beats come from few patients.** Six DS1 patients in the folds have more than 20 S beats (209, 207, 118, 220, 223, 124), plus 201. Fold model 4 sets aside fold 0 and so trains without 209, which has 41% of DS1's S beats. Fold model 0 is scored on 209 and never trains on it either, as before.
- **The stop signal for S is close to one patient's** in folds 0–3, so the chosen epoch may be noisy.
- The final model never trains on fold 4's five patients.

**Checks on every final model,** with the same limits as before:
- At most 3% of the unused normal beats flagged at the OOF threshold, for the patients trained on, without 201. The rate for the stop group is reported separately, because those patients chose the epoch.
- At least 0.90 accuracy on its own training beats, in inference mode.
- If one fails, stop and report. No reseeding or retraining.

**Unchanged:** seed 42 is the deployed model. The threshold is F1-optimal on the same seed's pooled OOF INT8 scores, and the cross-fitted F1 is reported. DS2 is evaluated once, for all five seeds, only after a go-ahead. No firmware export.

**Also reported, never decisive:** log loss, S and V recall, false alarms, +P, per-fold PR-AUC, S PR-AUC without 203, chosen epochs, INT8 minus float, and item1's numbers.

**Implementation.**
- `scripts/train_cv.py`: `--stop-on {scored,separate}`, default `scored` (today's behavior), recorded in `run_config` and `DEFAULT_CONFIG`. `separate` can't be combined with `--fixed-epochs` or `--extra-train`, and is run with `--no-ds2`.
- `ecg/cv.py`: masks for training, stop group and scored fold. `scripts/train.py`: `fit_model` can save the weights after a given epoch.
- `scripts/final_checks2.py`: the new comparison and its rule, a separate script that reuses the checks of `final_checks.py`. The first procedure's `decision.json` and tables stay as they are. New runs and results go to `artifacts/dechazal/final2/`.

**Tests.**
- Training, stop and scored patients never overlap, 201 is always trained on, and every fold is scored once and is the stop group once.
- Changing the scored beats changes neither the weights nor the chosen epoch. Changing the stop group's beats can.
- The epoch-17 weights equal those of a run that trains exactly 17 epochs on the same beats. Saving them doesn't change the candidate.
- R-R statistics leave out the stop group and the scored fold.
- The rule covers a win, no win and a failed guard, and only a win unlocks the DS2 script.
- Without the new option, training is unchanged. Fast and slow suites pass before any training.

**Run procedure, after approval.**
1. Write the code and tests, and run both suites.
2. Train five seeds, one process at a time. Estimate: about 1 hour. The five `constant` runs took about 40 minutes, and these need more but shorter epochs.
3. Check every run's configuration, patients, R-R statistics and OOF beats before reading a score.
4. Apply the rule and the checks, record the result and open a PR.
5. Report. DS2 only after a go-ahead.

No arm, stop group, patience, seed or limit is added or changed after seeing a result.

## Final-model procedure 2 results

**Outcome: `separate` wins under the approved rule, narrowly, and all five final models pass their checks.** It is the chosen procedure. DS2 wasn't loaded or scored, and nothing is exported.

**Runs.** `artifacts/dechazal/final2/separate`, seeds 42–46. Before scoring, `scripts/final_checks2.py` confirmed each run's configuration, scored and stop patients, R-R statistics and OOF beats. Full tables: `artifacts/dechazal/final2/final_checks.md`. A separate script reproduced the PR-AUCs, recalls and false alarms.

**Decision** (pooled OOF, INT8):

| Check | constant | separate | Change | Spread | Passed |
|---|---|---|---|---|---|
| S PR-AUC gain above the spread | 0.145 ± 0.052 | 0.205 ± 0.055 | +0.060 | 0.055 | **yes** |
| V PR-AUC drop within the spread | 0.879 ± 0.033 | 0.900 ± 0.025 | +0.020 | 0.033 | **yes** |

**How solid is the win? Not very.** These checks were computed after the decision and don't change it:
- The margin is 0.005. `separate` is better on 3 of 5 seeds (44, 45, 46) and worse on 42 and 43.
- The seed-paired gain has a 95% interval of −0.05 to +0.17 (paired t-test, p = 0.21).
- Leaving out one seed at a time, the rule still passes in three of five cases. It fails without seed 44 or without seed 45.

**Does early stopping help on new patients?** Probably some, but these runs don't prove it. Seed-paired differences:

| Effect | S PR-AUC | V PR-AUC | Log loss |
|---|---|---|---|
| Choosing the epoch (`separate` − `separate17`) | +0.056 ± 0.128 | +0.005 ± 0.037 | −0.41 ± 0.44 |
| Fewer patients (`separate17` − `constant`) | +0.004 ± 0.078 | +0.016 ± 0.026 | +0.36 ± 0.25 |
| Both | +0.060 ± 0.090 | +0.020 ± 0.054 | −0.05 ± 0.25 |

- The whole average S gain comes with choosing the epoch, but it varies more between seeds than its own size.
- Fewer patients cost no measurable PR-AUC. They raised the log loss, and choosing the epoch made up for it.
- Item1's S PR-AUC (0.284) is 0.139 above `constant`. `separate` recovers 0.060 of that. The rest probably reflects item1's unfair choice, or signal lost with the stop group. These runs don't separate the two.

**Operating point** (pooled OOF at each seed's threshold; 44,181 N, 815 S and 3,589 V beats):

| | item1 | constant | separate, mean ± std | **separate, seed 42 (the device model)** |
|---|---|---|---|---|
| Threshold | 0.520 | 0.720 | 0.680 ± 0.076 | 0.70 |
| S beats flagged abnormal | 45.5% | 29.9% | 35.6% ± 5.5 | **36.2%** |
| V beats flagged abnormal | 90.3% | 86.5% | 85.5% ± 2.9 | **81.6%** |
| Normal beats flagged | 620 | 883 | 639 ± 197 | **965 (2.2%)** |
| Precision, abnormal | 0.854 | 0.792 | 0.841 ± 0.045 | **0.770** |
| +P_S / +P_V | 0.251 / 0.880 | 0.231 / 0.766 | 0.194 / 0.843 | **0.144 / 0.718** |
| F1 | 0.836 | 0.776 | 0.799 ± 0.036 | **0.750** |
| F1, threshold from the other four folds | 0.811 | 0.733 | 0.760 ± 0.076 | **0.630** |

- **Seed 42 is the weakest of the five on V PR-AUC, F1 and false alarms.** It is also below `constant`'s seed 42 on S and V PR-AUC. It stays the device model: it was fixed before any run, and picking another seed now would be a choice by luck. OOF scores describe the fold models, not the final model itself.
- **S detection is poor for every seed.** About two of three S beats from new patients are missed.
- item1's column is optimistic (see "Final-model procedure results").

**By fold** (mean over seeds, constant → separate):

| Fold | S PR-AUC | V PR-AUC |
|---|---|---|
| 0 (209, 203, 215) | 0.069 → 0.123 | 0.724 → 0.812 |
| 1 (207, 106, 112, 122) | 0.808 → 0.842 | 0.955 → 0.952 |
| 2 (118, 119, 116, 205) | 0.965 → 0.937 | 0.994 → 0.989 |
| 3 (220, 208, 230, 115, 114) | 0.720 → 0.689 | 0.999 → 0.997 |
| 4 (223, 124, 109, 108, 101) | 0.099 → 0.059 | 0.754 → 0.804 |

- The gain is mostly in fold 0. Fold 4 doesn't recover, so item1's 0.353 there wasn't reached without seeing its patients.
- S PR-AUC without 203: 0.311 (constant), 0.427 (separate). Without 209: 0.166 and 0.178.
- INT8 minus float averages at most 0.003 on both PR-AUCs.

**Final models:**

| Seed | Unused normal beats flagged (limit 3%) | Accuracy on training beats (limit 0.90) | Stop group's normal beats flagged | Epoch |
|---|---|---|---|---|
| **42** | 0.25% | 0.977 | 0.00% | 19 |
| 43 | 0.38% | 0.966 | 0.00% | 15 |
| 44 | 0.29% | 0.963 | 0.06% | 8 |
| 45 | 0.69% | 0.983 | 0.09% | 18 |
| 46 | 0.53% | 0.933 | 0.01% | 15 |

Fold models stopped at epochs 2–70, so none reached the 100-epoch cap.

**Next.** This was the last training procedure tested on DS1. With the user's go-ahead: one DS2 evaluation of all five seeds with `python scripts/final_ds2.py --final-dir artifacts/dechazal/final2`. Nothing is retuned afterwards. Firmware is a separate step.

## Final DS2 evaluation

**The one DS2 evaluation of the final models, run on 2026-12-31 after the user's go-ahead.** INT8 models of `final2/separate`, each at its own pooled-OOF threshold. Nothing is retuned on this result. Tables: `artifacts/dechazal/final2/ds2_results.md` and `ds2_records.csv`. The counts, rates and PR-AUCs were reproduced from the saved predictions.

DS2 has 44,218 N, 1,836 S and 3,219 V beats from 22 records.

| Metric | **Seed 42 (the device model)** | Five seeds, mean ± std |
|---|---|---|
| V beats flagged abnormal | **89.3%** | 87.8% ± 3.3 |
| S beats flagged abnormal | **25.3%** | 37.7% ± 23.5 |
| Normal beats flagged | **284 (0.64%)** | 411 ± 186 (0.93%) |
| Precision / recall, abnormal | **0.922 / 0.661** | 0.899 / 0.696 |
| F1, abnormal | **0.770** | 0.781 ± 0.048 |
| PR-AUC, abnormal | **0.890** | 0.890 ± 0.022 |
| V PR-AUC / S PR-AUC | **0.965 / 0.477** | 0.952 ± 0.014 / 0.521 ± 0.134 |
| Se_V / +P_V | **0.851 / 0.950** | 0.823 / 0.934 |
| Se_S / +P_S | **0.233 / 0.577** | 0.321 / 0.529 |

- "Flagged" counts a beat called abnormal, whatever its class. Se also needs the right class.
- **V detection carries over to new patients. S detection doesn't.** The device model misses about three of four S beats, and S results vary widely between seeds (17–72% flagged).
- **One patient dominates the S result.** Record 232 has 1,381 of the 1,836 S beats (75%). Seed 42 flags 18% of them, the five seeds 7–73%. In the other records seed 42 flags 47.5% of S beats (all seeds: 48–69%). 232 accounts for 1,132 of seed 42's 1,714 missed abnormal beats (66%).
- **One patient dominates the false alarms.** Record 222 has 213 of seed 42's 284 (75%). It is one of the two AF/flutter patients item 5 found to be flagged far more often.
- Leaving out 202 (same patient as 201 in DS1) changes the mean F1 from 0.781 to 0.780.

**Against the DS1 estimate for seed 42:** V beats flagged 81.6% → 89.3%, S 36.2% → 25.3%, normal beats flagged 2.2% → 0.64%. The estimate covers other patients and slightly different models, so gaps of this kind are expected.

**Against item1's final models, whose DS2 scores were already on record (descriptive, not a choice):**

| | item1 | final |
|---|---|---|
| F1 | 0.809 ± 0.023 | 0.781 ± 0.048 |
| PR-AUC | 0.884 ± 0.020 | 0.890 ± 0.022 |
| Precision / recall | 0.815 / 0.814 | 0.899 / 0.696 |
| False alarms / missed abnormal beats | 1,009 ± 594 / 940 ± 399 | 411 ± 186 / 1,535 ± 488 |

- The two rank beats about equally well. The final models' higher thresholds (0.680 against 0.520 on average) go with fewer false alarms and more missed beats.
- F1 is a little lower, within the larger seed std. The new procedure didn't produce a measurably better model on DS2. What it adds is that its DS1 estimate and its threshold come from models trained the same way.

**Limits:** DS2 isn't fully unseen, because earlier steps reported it for other models. No choice was made from it before this evaluation; the demo model was chosen afterwards (next section). F and Q beats are left out. R-peaks come from the expert annotations, while the device has to detect them itself, which will probably cost some accuracy (not measured).

**Next.** DS2 is used up for this model. Firmware is a separate decision.

## Demo model: item1, chosen after the DS2 results

**Decision (user, 2026-12-31).** The demo uses item1's final model: `stage2/item1_207_fix/cv/bn_folded_seed42`, INT8, threshold 0.45. The procedure 2 model (`final2/separate`) is kept as a tested alternative and isn't adopted.

**This breaks a rule set beforehand.** The design said that nothing is changed after seeing DS2. The choice was made after both models' DS2 results were known, and because of the missed beats seen there. So item1's DS2 scores below may be slightly optimistic, and they can't be quoted as those of a model chosen without the test set.

**Why.** For this use, a missed abnormal beat is worse than a false alarm. Every threshold so far maximizes F1, which doesn't express that. The question should have been settled before the threshold rule was fixed.

DS2, INT8, seed 42 of each (the seed fixed beforehand, not picked by score):

| | **item1 (demo)** | final2/separate |
|---|---|---|
| Threshold | 0.45 | 0.70 |
| V beats flagged abnormal | **96.8%** | 89.3% |
| S beats flagged abnormal | **72.7%** | 25.3% |
| Abnormal beats missed (of 5,055) | **606 (12.0%)** | 1,714 (33.9%) |
| Normal beats flagged (of 44,218) | 1,724 (3.9%) | **284 (0.64%)** |
| Precision, abnormal | 0.721 | **0.922** |
| F1, abnormal | 0.792 | 0.770 |
| PR-AUC, abnormal | 0.888 | 0.890 |
| Se_V / +P_V | 0.838 / 0.855 | 0.851 / 0.950 |
| Se_S / +P_S | 0.657 / 0.399 | 0.233 / 0.577 |

- The two rank beats about equally well, so the gap is probably mostly the threshold. They weren't compared at matching thresholds.
- item1 varies between seeds too: 606–1,585 missed beats and 328–1,724 false alarms. Seed 42 has the fewest misses and the most false alarms of the five.
- Records 222, 202 and 219 cause 69% of item1's false alarms (581, 339 and 275).

**Known weaknesses of the demo model:**
- Its DS1 OOF scores are inflated (see "Final-model procedure results"). Don't quote them as expected performance.
- Its threshold comes from those same fold models, which stopped on the patients they were scored on, so it is less trustworthy than procedure 2's.

**Parked: a recall-first redesign.** Before any training or scoring:
1. State the goal as a target, for example a minimum share of V beats caught, and the highest acceptable false-alarm rate.
2. Choose the threshold from that target on DS1, not from F1. Use fold models that don't stop on the patients they are scored on.
3. Test once on patients not used so far. DS2 is used up. SVDB is a candidate, because it was left out of training. Whether its recordings suit this model hasn't been checked.
4. Decide beforehand whether alerts are per beat or per pattern of beats, since that changes which false-alarm rate is acceptable.

## Demo model, revised: procedure 2 at a lower threshold

**Decision (user, 2026-12-31).** The demo uses `final2/separate/cv/bn_folded_seed42`, INT8, at threshold **0.25**. This replaces item1 (previous section). `scripts/demo_threshold.py` computes the threshold and every number for it below, and writes `artifacts/dechazal/demo/threshold.json`. The run itself and its 0.70 result are unchanged.

**Why.** Most of the gap between the two models was the threshold. When procedure 2's threshold is lowered until its DS2 false alarms match item1's (about 1,724), it misses about 605 abnormal beats, against item1's 606. Its DS1 estimate and threshold are more trustworthy, because its fold models never stopped on the patients they were scored on.

**How 0.25 was set.** It is the highest threshold that flags 95% of V beats on seed 42's pooled DS1 OOF scores, rounded down to 0.01. The matched DS2 threshold (about 0.20) isn't used, because it was read off the test set.

**What was chosen after seeing DS2:** the model, the switch away from F1, and the 95% target. So the DS2 column describes this model and isn't an untouched test.

| INT8, seed 42 | DS1 OOF, 0.25 | DS2, 0.25 (demo) | DS2, 0.70 | DS2, item1, 0.45 |
|---|---|---|---|---|
| V beats flagged abnormal | 95.0% | **97.3%** | 89.3% | 96.8% |
| S beats flagged abnormal | 60.7% | **65.0%** | 25.3% | 72.7% |
| Abnormal beats missed | 499 (11.3%) | **728 (14.4%)** | 1,714 (33.9%) | 606 (12.0%) |
| Normal beats flagged | 4,446 (10.1%) | **1,267 (2.9%)** | 284 (0.64%) | 1,724 (3.9%) |
| Precision, abnormal | 0.468 | **0.774** | 0.922 | 0.721 |
| F1, abnormal | 0.612 | **0.813** | 0.770 | 0.792 |

- **It misses 122 more abnormal beats than item1** and raises 457 fewer false alarms. Both changes come from where the threshold sits.
- **False alarms depend on the patient.** Records 203 and 118 cause 87% of the DS1 false alarms. On DS2, record 222 causes 42%.
- **The final-model checks pass again at 0.25:** 2.2% of unused normal beats flagged (limit 3%), 0.90% in the stop group, accuracy 0.977 on training beats.

**Still parked:** the recall-first redesign (previous section). A result that can be quoted as untouched needs patients not used so far. No firmware was exported, and the firmware doesn't yet apply the model's R-R normalization.

## Recall-first final model design

Written on 2026-12-31, before any training. The user chose the training patients, the 95% V target and the false-alarm limit beforehand.

**The question.** Does a model trained on twice as many patients catch at least 95% of V beats on patients nobody has tested on, while flagging at most 10% of normal beats?

**What changes from the demo model:** only the training patients. Everything else is procedure 2's configuration (`--stop-on separate`). Rerunning procedure 2 on DS1 with the same seed would give no new model.

**Training patients: all 44 MIT-BIH records.** DS2 is used up as a test set, so it becomes training data here.
- These models can never be tested on DS2, and their results can't be compared with papers that report DS2.
- `train.MITBIH_FOLDS` adds 4 or 5 DS2 records to each DS1 fold, from label counts only:

| Fold | DS2 records added | S beats | V beats |
|---|---|---|---|
| 0 | 233, 111, 231, 117 | 397 | 1,442 |
| 1 | 200, 212, 234, 103 | 190 | 1,557 |
| 2 | 232, 221, 214, 113 | 1,487 | 1,292 |
| 3 | 222, 213, 121, 123 | 346 | 1,260 |
| 4 | 228, 210, 100, 219, 105 | 176 | 1,238 |

- 201 and 202 are the same patient. Both always train and are never scored.
- As in procedure 2, the final model trains on folds 0-3 plus 201 and 202 (34 records). Fold 4's 10 records only choose when training stops.

**Threshold.** The highest that flags 95% of V beats in the seed's pooled OOF INT8 scores, rounded down to 0.01.

**Seeds.** 42 is the final model. 43 and 44 only show how much results vary, and can't replace it.

**Before the test, seed 42 must pass all three,** otherwise INCART stays unused:
- At most 15% of normal beats flagged in the pooled OOF scores. Above that, a pass at 10% is unlikely.
- At most 10% of the final model's unused normal beats flagged. The earlier limit of 3% was set for F1 thresholds.
- At least 0.90 accuracy on its own training beats.

**The one test: INCART.** 71 records of the St. Petersburg database, lead II, the records kept in item 6.
- **Pass:** at least 95% of all V beats flagged and at most 10% of all normal beats flagged, seed 42.
- If it fails, there is no final model from this run, and the demo model stays. Nothing is retuned on INCART.
- Reported, never decisive: S beats flagged, precision, F1, per-patient results, 95% intervals from resampling patients, seeds 43 and 44, and the demo model at 0.25.

**Limits known beforehand.**
- INCART has other equipment, automatic beat positions and other annotators, so this is a harder test than DS2.
- INCART isn't completely unseen. Item 6 trained other models on it, and checked that item1's models separate its V from its N beats. No model or threshold in this design was chosen from that.
- Its S beats come from 19 patients, and most of them have few. In training, record 232 has about half of all S beats.

## Recall-first final model results

**Outcome: the final model fails its INCART test, and the demo model stays.** Seed 42 flags 91.7% of V beats. The rule, fixed before training, needed 95%. INCART was scored once, on 2026-12-31. Nothing is retuned on it.

**Before the test,** seed 42 passed its three checks: 3.3% of normal beats flagged in the pooled OOF scores (limit 15%), 1.9% of the final model's unused normal beats (limit 10%), and accuracy 0.934 on training beats (minimum 0.90). Thresholds were committed before INCART was scored (`artifacts/dechazal/final_mitbih/thresholds.json`).

**The test** (INT8, 31 patients: 146,336 N, 1,957 S and 18,920 V beats). Brackets are 95% intervals from resampling patients. Files: `incart_results.json` and `incart_patients.csv` in the same folder.

| | **Seed 42 (final)** | Seed 43 | Seed 44 | Demo model |
|---|---|---|---|---|
| Threshold | 0.35 | 0.42 | 0.33 | 0.25 |
| V beats flagged (needs 95%) | **91.7%** [80.3, 97.9] | 95.8% | 96.3% | 95.8% [87.8, 99.6] |
| Normal beats flagged (limit 10%) | **3.8%** [1.5, 6.8] | 5.8% | 13.6% | 12.2% [5.6, 19.9] |
| S beats flagged | 85.2% | 88.0% | 97.1% | 97.2% |
| Abnormal beats missed (of 20,877) | 1,856 | 1,030 | 757 | 853 |
| Precision / F1, abnormal | 0.776 / 0.838 | 0.702 / 0.807 | 0.503 / 0.661 | 0.529 / 0.682 |
| **Meets both limits** | **no** | yes | no | no |

- **Seed 43 meets both limits but isn't adopted.** Seed 42 was fixed beforehand. Taking the seed that passed would be a choice made on the test set.
- **The demo model also misses the rule,** on false alarms. It was a reference and wasn't being tested for adoption. Its threshold was fixed before INCART was scored.
- **The patient intervals are wide.** For seed 42 the V interval includes 95%, so 31 patients can't settle whether its true rate is above or below the target.

**Explanations, computed after the decision (they don't change it):**
- One patient (27) has 53% of seed 42's missed V beats: 832 of that patient's 956. Without that patient it flags 95.9%. The demo model also misses 588 of them.
- The threshold isn't the only cause. At the highest false-alarm rate within the 10% limit, seed 42 would flag 94.3% of V beats, seeds 43 and 44 98.3% and 95.5%, and the demo model 95.1%.
- Training on twice as many patients shows no clear benefit. V PR-AUC is 0.927 / 0.908 / 0.839 for seeds 42 / 43 / 44, against 0.946 for the demo model. S PR-AUC is 0.289 / 0.150 / 0.182, against 0.536. This compares three seeds with one model, on another database.
- Results depend on the seed: normal beats flagged range from 3.8% to 13.6%.

**INCART is now used up as a test set** for these models and for the demo model.

## VitalDB label check design

Written on 2026-12-31, before the check was run on all recordings. It asks one question: can the VitalDB Arrhythmia Database (482 recordings, 473 surgical patients in Seoul, lead II) serve as the next final test? No model is loaded or scored.

**Seen before writing the limits:** the label counts, and the alignment of 14 recordings. AF beats are mostly labelled S there, while MIT-BIH counts them as N.

**Where the ECG is read from.** VitalDB offers each ECG as a CSV track and inside a `.vital` file. Against the CSV tracks, those 14 recordings' labels were off by about 30 ms to 1 s. The dataset authors' code reads the `.vital` files, and against those all 14 are off by 0 ms. So no correction is estimated: the `.vital` files are used.

**Limits** (`scripts/check_vitaldb.py`):
1. Every label file matches PhysioNet's SHA-256 list.
2. A recording is dropped if its labels are over 8 samples (22 ms) from the QRS energy in any of six equal parts, if the median distance to the largest peak within 150 ms is over 8 samples, or if over 1% of its ECG is missing. More than 48 dropped recordings (10%) fails the check.
3. The median QRS peak is within the range of DS1's records.
4. After the drops, at least 50 patients have 20 or more V beats, and no patient has over 10% of them. AF and poor-signal beats don't count.

If any limit fails, VitalDB isn't used. A pass doesn't start the test. The model, threshold, pass marks and AF rule are fixed first, in their own section.

## VitalDB label check results

Run on 2026-12-31 after the limits were committed (`1cdcd35`). No model was loaded or scored. **All four checks pass, so VitalDB can be used for one final test.** Files: `artifacts/dechazal/vitaldb/vitaldb_checks.md` and `vitaldb_records.csv`. A second run from the cached ECGs gave an identical CSV.

| Check | Result | Limit |
|---|---|---|
| Label files that differ from PhysioNet's list | 0 | 0 |
| Recordings dropped | 29 of 482 | at most 48 |
| Median QRS peak | 0.78 mV | 0.66 to 3.04 mV (DS1) |
| Patients with 20 or more V beats | 108 | at least 50 |
| Largest patient share of V beats | 4.7% | at most 10% |

- **Alignment:** in all 453 kept recordings, every part's best shift is within 2 samples (6 ms), and 0 in 373 of them. A whole-beat error is unlikely: no shift over 200 ms away reaches more than 85% of the best shift's QRS energy.
- **Drops:** 12 recordings fail on the best shift, 10 on the median peak distance and 12 on missing ECG. Some fail two.
- **What is left:** 444 patients, with 411,332 N, 25,939 S and 13,360 V beats outside AF and poor signal.
- **Low amplitude:** the median passes near the bottom of DS1's range, and 166 of the 453 kept recordings are below DS1's lowest record. This may make the test harder.

**To settle before the test,** in its own section and before any scoring:
- The model, its threshold and the pass marks. Seed 43 was picked after seeing INCART, so its INCART results can't be quoted as proof, and the rule against adopting it has to be amended openly.
- How AF beats are scored.
- R-R intervals across noise. Noise segments have no beat labels, so an interval across one isn't a real R-R interval, and the beats beside it must be left out.

## Final VitalDB test design

Written on 2026-12-31 and committed before any model scored a VitalDB beat. Code: `scripts/final_vitaldb.py`. The user approved this second attempt.

**The candidate.** Seed 43 of the recall-first runs (`final_mitbih/cv/bn_folded_seed43`), INT8, at threshold **0.30**. A pass makes it the final model.

**How it was chosen, and what was amended.** Seed 42 was the fixed final model, and it failed on INCART. That result stands. Two things then changed after INCART was seen:
- **The seed.** Seed 43 was the only one of three to meet both limits on INCART.
- **The threshold rule.** The first rule stopped at 95% of V beats, which left most of the allowed false alarms unused. The new rule takes the lowest threshold that flags at most 10% of the normal beats in the pooled OOF scores of MIT-BIH. That gives 0.30.

So seed 43's INCART results are part of how it was chosen and can't be quoted as evidence. The earlier rule against adopting it is amended to this: its INCART score can't make it final, but passing this test can.

**Checks before the test** (MIT-BIH only, at 0.30): 2.3% of the final model's unused normal beats are flagged (limit 10%), and accuracy on training beats is 0.960 (minimum 0.90). Both pass. OOF at 0.30: V 96.8%, S 52.0%, normal 9.8%.

**What is scored.** Every usable N, S and V beat outside AF in the 453 recordings that passed the label check: 405,582 N, 25,703 S and 13,063 V beats from 369 patients.
- **Poor-signal beats** are left out, as marked by the dataset's authors.
- **Breaks:** beats beside noise, beside a row without a beat label, or beside an interval under 0.2 s or over 3 s are left out, because their R-R features would be wrong.
- **AF** (147,191 beats) is reported apart and doesn't decide. VitalDB labels its beats S and MIT-BIH labels them N, so they have no agreed class. This leaves out a known cause of false alarms, so a pass holds only outside AF.

**Pass marks,** the same as on INCART and pooled over beats: at least 95% of V beats flagged and at most 10% of normal beats flagged. S beats, misses, precision, F1 and 95% intervals from resampling patients are reported and don't decide.

**Rules.**
- VitalDB is scored once. The script refuses a second run, uncommitted choices or changed model files.
- The demo model at 0.25 is scored as a reference. It can't become final here. Seeds 42 and 44 aren't scored.
- If the candidate fails, there is no final model, and no other seed or threshold is tried on VitalDB.

**What a pass wouldn't show:** performance on everyday recordings, because these are surgical patients in segments that software picked as suspicious, or performance on the ESP32, which has to find the beats itself.

## Final VitalDB test results

Run once on 2026-12-31, after the design was committed (`95559a3`). **The candidate fails: it flags 92.3% of V beats and needed 95%. There is no final model, and the demo model stays.** Files: `artifacts/dechazal/final_vitaldb/vitaldb_results.json` and `vitaldb_patients.csv`. A separate recount from the saved scores gives the same counts.

INT8, 369 patients, outside AF: 405,582 N, 25,703 S and 13,063 V beats. Brackets are 95% intervals from resampling patients.

| | Candidate (seed 43, 0.30) | Demo model (0.25, reference) |
|---|---|---|
| V beats flagged (needs 95%) | **92.3%** [89.4, 94.6] | 94.2% [91.6, 96.4] |
| Normal beats flagged (limit 10%) | 0.59% [0.30, 1.00] | 1.39% [0.73, 2.22] |
| S beats flagged | 48.9% [40.1, 57.4] | 54.0% [41.8, 66.5] |
| Abnormal beats missed (of 38,766) | 14,146 | 12,578 |
| Precision / F1, abnormal | 0.912 / 0.749 | 0.823 / 0.742 |
| In AF: V beats flagged / other beats flagged | 88.0% / 16.6% | 89.0% / 17.8% |

- **The failure isn't a close call from chance:** the candidate's whole V interval is below 95%.
- **The demo model misses more than 5% of V beats too.** It was a reference and wasn't being tested.

**Explanations, computed after the decision (they don't change it):**
- **The threshold didn't carry over.** Set for 10% false alarms on MIT-BIH, 0.30 gives 0.59% here. The candidate would reach 95% of V beats at about 0.23, with 0.8% false alarms. That value comes from VitalDB's own labels, so it isn't adopted.
- **One fixed threshold behaves differently in each database.** The demo model's 0.25 flags 12.2% of INCART's normal beats and 1.4% of VitalDB's.
- **Separation of V from N is good:** ROC-AUC 0.996 for both models, and PR-AUC 0.924 for the candidate against 0.945 for the demo model.
- **S beats are a problem of the model, not only of the threshold.** Even at 10% false alarms the candidate would flag 69.6% of them and the demo model 70.6%.
- **Weak signals are harder.** The candidate misses 10.9% of V beats in recordings below DS1's lowest QRS amplitude and 6.0% in the others.
- The misses aren't from one patient: the five worst have 37% of them.

**VitalDB is now used up as a test set** for these models and for the demo model.

## Combined-data model design

Written on 2026-12-31 and committed before any training. Code: `scripts/train_combined.py`. The user approved training on part of the new data and testing on the rest. Two independent reviewers then examined the plan, and the changes they led to are marked (R).

**Goal.** Miss as few abnormal beats as possible at an acceptable false-alarm rate, with one test that can be defended.

**What went wrong before.** Thresholds set on MIT-BIH didn't carry over to other databases. Results varied by seed. The loss counted an error on a normal beat three times as much as one on an abnormal beat. S labels weren't examined before the VitalDB test.

**Patients.** The 444 usable VitalDB patients are divided at random by patient, stratified by their V, S and AF beats (`combined/split.csv`, fixed seed):

| Part | VitalDB patients | MIT-BIH | Use |
|---|---|---|---|
| fit | 159 | folds 0 to 2, 201 and 202 | training |
| stop | 40 | fold 4 | choosing the epoch |
| select | 68 | none | threshold and choice of model |
| test | 177 | none | one test |

MIT-BIH fold 3 is held out and only reported. INCART isn't used at all, because CLAUDE.md rules out scoring it again (R).

**Labels.**
- **AF** is left out of training, selection and the decision, except that V beats in AF are trained on (R). Its other beats are irregular but would be called normal, which could teach the model that early beats are normal.
- **S beats in SND or AVB rhythm that aren't early** are left out in the same way (R). "Early" means an R-R interval under 0.9 of the median of the 3 to 10 before it. On the patients outside the test, SND's S beats come at the normal time (median ratio 1.00, 5% early, 3% late), in regular runs at about 61 bpm. A beat's timing hardly separates them from normal beats.
- **This exclusion raises the S result, and it was proposed after S had failed.** So the rate over all S beats is always printed beside it.
- S beats in SVTA stay in training and in the decision.

**Training.** The same bn_folded N/S/V network with normalized R-R features, and equal loss weights. At most 600 normal beats per recording, drawn at random. The stopping loss counts each class of each database equally (R). Seeds 42, 43 and 44, with no cross-validation.

**Selection,** on the select patients, INT8:
- Each model's threshold is the lowest INT8 level that flags at most 10% of normal beats (amended below). MIT-BIH doesn't constrain it (R): two or three of its records would raise it for everyone.
- The candidate is the model with the lowest mean of its V and S miss rates. **The earlier demo model takes part,** with a threshold set by the same rule (R). If retraining doesn't help, the selection can say so.
- With 68 patients this choice is close to a coin flip between similar models (R). It isn't evidence that one is better.

**Test, once,** on the 177 test patients, pooled over the deciding beats:

| | Required (user) | Strict (R) |
|---|---|---|
| V beats flagged | at least 90% | at least 95% |
| S beats flagged | at least 80% | at least 85% |
| Normal beats flagged | at most 15% | at most 15% |

- **Meeting "required" makes the candidate the final model.** Whether it also meets "strict" is reported just as prominently. Both reviewers advised 95% for V, because the old model with a new threshold would probably pass at 90%.
- **Fewer misses than the comparator** is claimed only if the 95% interval of the difference, from resampling patients, is below zero. The comparator is the demo model, or the best new model if the demo model is the candidate.
- Reported and never deciding: all S beats, early S, SVTA, the left-out S beats, AF, per-patient means and intervals.
- If the candidate fails, no other model or threshold is tried on these patients.

**What the result can support.** "Patients this model never trained on or was tuned on, from a database whose earlier pooled results influenced the design." It isn't external validation: training and test patients come from the same hospital, in segments that software picked as suspicious.

**Amendment, before any model had finished training and before any test patient was scored.** The code was rehearsed with a throwaway one-epoch model, with the stop patients in place of the test patients. A threshold set at 10% on the 68 select patients flagged 18% of the stop patients' normal beats, and 22% for the demo model. A few patients can move the rate that much. So the threshold is now set on the stop and select patients together (108 patients), at the same 10%. The choice between models still uses the select patients only, because the new models' epochs were chosen on the stop patients.

## Combined-data model results

Run on 2026-12-31. The design (`1ae7e6a`), its amendment (`314c182`) and the chosen model with its threshold (`62061ab`) were committed before the test. **Seed 43 at threshold 0.117 meets the required and the strict marks, so it is the final model.** Files: `artifacts/dechazal/combined/`. The model itself is in `final_model/`, in git. A separate recount from the saved scores gives the same counts, and no test patient is in another part.

**Selection** (68 select patients, all thresholds set at 10% false alarms on the 108 stop and select patients):

| | Best epoch | Threshold | V flagged | S flagged | Normal flagged | Missed |
|---|---|---|---|---|---|---|
| Seed 42 | 1 | 0.195 | 99.5% | 95.8% | 6.5% | 131 |
| **Seed 43** | 15 | 0.117 | 99.6% | 97.3% | 8.6% | **86** |
| Seed 44 | 7 | 0.203 | 98.9% | 91.7% | 6.8% | 261 |
| Demo model, new threshold | | 0.043 | 99.1% | 90.1% | 5.7% | 303 |

**The test** (INT8, 177 patients: 157,035 N, 6,909 S and 5,561 V deciding beats). Brackets are 95% intervals from resampling patients.

| | Required | Strict | **Final model** | Demo model, new threshold |
|---|---|---|---|---|
| V beats flagged | 90% | 95% | **99.9%** [99.7, 100.0] | 99.6% [99.3, 99.8] |
| S beats flagged | 80% | 85% | **94.9%** [90.5, 98.0] | 90.4% [84.3, 95.1] |
| Normal beats flagged | at most 15% | at most 15% | **12.1%** [8.6, 16.2] | 12.6% [9.1, 16.9] |
| Abnormal beats missed (of 12,470) | | | **357** | 688 |
| Precision | | | 0.388 | 0.373 |
| Accuracy | | | 88.5% | 87.9% |

- **It misses fewer beats than the demo model at the same threshold rule.** The difference in the share missed is 1.2 to 4.4 percentage points (95% interval).
- **Most of the gain over the earlier VitalDB test comes from the threshold, not the training.** The demo model, not retrained, also meets both sets of marks at its new threshold.

**Reported apart (not part of the decision):**

| Flagged | Final model | Demo model, new threshold |
|---|---|---|
| All S beats outside AF, with the left-out ones (8,903) | 75.5% | 71.2% |
| The left-out S beats: SND or AVB, not early (1,994) | 8.2% | 4.7% |
| Early S beats | 99.7% | 99.0% |
| S beats in SVTA | 97.1% | 91.0% |
| V beats in AF | 100.0% | 96.8% |
| Other beats in AF | 78.4% | 51.8% |

**Weaknesses.**
- **Slow, regular S rhythms are missed.** Counting them, the final model misses 2,188 of 14,464 abnormal beats outside AF.
- **In AF it flags most beats,** more than the demo model does.
- **About 6 in 10 alerts are false,** outside AF. False alarms are uneven: the median patient has 3.5%, 35 of 141 patients have over 15%, and five patients cause 34% of them. The upper end of the interval is above the 15% limit.
- **On MIT-BIH fold 3** (held out, nine records) it flags 99.9% of V, 99.4% of S and 14.1% of normal beats.
- Seeds still vary, and the stopping loss was noisy.
- What the result supports is limited to what the design says: new patients from the same hospital, and not external validation. It was measured with labelled beat positions, not with the device's own beat detection.

**These 177 patients are now used up as a test set.**

**PR-AUC,** computed after the test from the saved scores, on the same 177 patients and outside AF. It played no part in the decision.

| | Final model | Demo model | Second attempt |
|---|---|---|---|
| All abnormal beats | **0.916** | 0.868 | 0.867 |
| V against N | **0.963** | 0.950 | 0.925 |
| S against N | **0.773** | 0.676 | 0.693 |
| All abnormal, with the left-out S beats | **0.822** | 0.781 | 0.762 |

Final model minus demo model, 95% intervals from 300 resamplings of patients, deciding beats: all abnormal 0.011 to 0.094, V -0.009 to 0.051, S 0.010 to 0.193. So the V gain isn't established.

## Parked: atrial fibrillation

AF is outside the final model's scope (user, 2026-12-31). It was left out of training from VitalDB, and it isn't part of the headline results.

**What is known,** from the same saved scores, with AF beats counted as normal unless they are V: PR-AUC over all abnormal beats is 0.634 for the final model and 0.656 for the demo model, and the final model flags 30.5% of normal beats. So its advantage over the demo model holds only outside AF.

**One idea for later:** a separate check that runs first and reports "possible AF" instead of flagging single beats. It needs its own design and new test patients.
