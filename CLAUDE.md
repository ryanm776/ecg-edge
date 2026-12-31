# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An ECG heartbeat classifier (Normal vs. Abnormal) trained on the MIT-BIH Arrhythmia Database, quantized to INT8, and deployed for on-device inference on an ESP32-S3 via TensorFlow Lite Micro. The project has three stages that live in three different places:

1. **Training** — the `ecg/` package + `scripts/train.py`, runs locally. (`train_pipeline.ipynb` is the original Colab notebook this was extracted from; it's superseded and kept only as a Colab-runnable reference — see the note at the top of the notebook.)
2. **Generated artifacts** — `artifacts/ecg_multiscale_model.keras`, `artifacts/model_int8.tflite`, `artifacts/threshold.json`, `artifacts/metrics.json`, `artifacts/per_record_metrics.csv`, `artifacts/val_per_record_metrics.csv`, `deployment_model/model_data.h`, `deployment_model/threshold.h` — all produced by `scripts/train.py`. Not sources of truth; regenerate rather than hand-edit.
3. **Firmware** — `deployment_model/deployment_model.ino`, an Arduino sketch for the ESP32-S3 that loads `model_data.h` + `threshold.h` and runs inference.

## Commands

```bash
python scripts/train.py           # train + evaluate + export everything (see README.md for flags). Defaults write to artifacts/ (the old-split record) and deployment_model/*.h: pass --artifacts-dir <dir> --no-firmware-export
python scripts/compare_variants.py  # float vs. INT8, bn_folded by default (--variants baseline bn_folded qat to name others) -> artifacts/dechazal/variant_comparison.*
python scripts/train_cv.py --seeds 42 43 44 --artifacts-dir artifacts/dechazal/stage2/<step>  # grouped CV over DS1 for bn_folded, final model on DS2 -> <artifacts-dir>/cv_comparison.*
python scripts/train_cv.py --seeds 42 43 44 45 46 --classes nsv --normalize-rr --artifacts-dir artifacts/dechazal/stage2/<step>  # the configuration carried forward (Stage 2 workflow below)
python scripts/analyze_splits.py    # read-only val/test split diagnosis with the saved models -> artifacts/split_analysis/
python scripts/analyze_splits.py --counts-only  # beat composition per split only, no models (use after a split change)
python scripts/compare_oof.py --runs <ref>=<ref-cv-dir> <new>=<new-cv-dir> --out-dir artifacts/dechazal/stage2/<step>  # Stage 2 decision table: pooled OOF per-class AUC + gain vs. seed spread
python scripts/diagnose_s_beats.py  # read-only Stage 1 diagnosis on the CV runs, steps 0 1 2 4 (--steps 3 = slow shuffle test) -> artifacts/dechazal/stage1/
python scripts/rhythm_fp.py       # read-only: normal-beat false positives by annotated rhythm (AF, flutter, sinus), with a regular-timing test, ~2 min -> artifacts/dechazal/stage2/item5/
python scripts/check_incart.py    # read-only: the five INCART checks that must pass before training on it, ~1.5 min -> artifacts/dechazal/stage2/item6/
python scripts/train_cv.py --seeds 42 --classes nsv --normalize-rr --fixed-epochs 17 --lr-schedule constant --no-ds2 --artifacts-dir artifacts/dechazal/final/constant  # final-model procedure: no early stopping, DS2 never loaded (other arm: cosine)
python scripts/final_checks.py    # read-only, DS1 only: decision, floor and final-model checks on the ten final runs, ~1 min -> artifacts/dechazal/final/ (exits 1 if nothing passes, as now)
python scripts/train_cv.py --seeds 42 --classes nsv --normalize-rr --stop-on separate --no-ds2 --artifacts-dir artifacts/dechazal/final2/separate  # final-model procedure 2, whose seed 42 is the demo model: early stopping on a fold that is neither trained on nor scored
python scripts/final_checks2.py   # read-only, DS1 only: procedure 2's decision and final-model checks, ~1 min -> artifacts/dechazal/final2/
python scripts/demo_threshold.py  # read-only on the runs: the demo model's 0.25 threshold from DS1 OOF, with its checks, ~1 min -> artifacts/dechazal/demo/threshold.json
python scripts/check_vitaldb.py   # read-only, no model: are VitalDB's labels and ECGs fit for a final test? ~10 min and ~10 GB of downloads the first time (keeps ~0.8 GB in data/vitaldb), ~1 min after -> artifacts/dechazal/vitaldb/
python scripts/train_combined.py --stage split|build|train|select|test  # MIT-BIH + VitalDB model, stages in this order (train once per --seed 42 43 44; test only once) -> artifacts/dechazal/combined/
python scripts/final_vitaldb.py   # MIT-BIH threshold and checks of the final candidate, no model on VitalDB, ~2 min -> artifacts/dechazal/final_vitaldb/candidate.json (--test scored VitalDB once and now refuses)
pytest                            # fast tests, ~30 s, no network/data needed (pytest.ini deselects the `slow` marker)
pytest -m slow                    # the 12 tests that train real models (train_cv end to end, QAT), ~4 min; run before committing a change to ecg/ or scripts/
pytest -m ""                      # all tests
```

## Where the detail lives

These load only when files in those folders are read. Read the matching one before editing or running code there:

- `ecg/CLAUDE.md`: the data split, feature extraction, model variants, export and evaluation.
- `scripts/CLAUDE.md`: `compare_variants.py` and the grouped CV in `train_cv.py`.
- `deployment_model/CLAUDE.md`: the ESP32-S3 firmware.

**Rules that apply everywhere:**
- Change the train/val/test record lists only together with `tests/test_splits.py`. Record 201 must never move to val or be held out in CV (same patient as 202 in test).
- Never fit R-R normalization statistics on held-out or DS2 beats, on all of DS1 for a fold model, or per recording.
- Don't write to `artifacts/variants/` or the committed files directly under `artifacts/`: they are the old-split record.
- Don't train the baseline variant in new experiments. bn_folded is the architecture going forward; keep the baseline code working for reproducibility.
- In the firmware, never bind input tensors by index or hardcode the alert threshold.

## Stage 2 workflow (finished)

Stage 2 worked on S-beat detection. The full plan and every result are in `artifacts/diagnosis.md` ("Stage 2 plan", "Remaining Stage 2 plan"). Read the relevant section before designing a run.

- **Carried configuration:** nsv_matched (N 0.75 / S 0.25 / V 0.25) + `--normalize-rr`, R-R lookback 10, seeds 42–46. Its runs in `stage2/item1_207_fix` are the reference for later items.
- **Done:** steps 1–3b, item 1, and item 4 (global average pooling: no gain, Flatten stays), and item 5 (AF/flutter false positives: a known limitation in some patients, mainly from R-R timing). Items 2 and 3 were dropped before any run.
- **Item 6 (done):** INCART patients in training only, against a repeated-DS1 control (`--extra-train incart` / `repeat`): no detectable gain, so item1 stays. SVDB was left out.
- **Stage 2 is finished.** No more tuning on DS1 OOF. The final-model procedures and the one DS2 evaluation are done, and the demo model is chosen (see below). Next is firmware, a separate decision by the user.
- The threshold stays on `abnormal_score` (1 − P(N)). Report +P for S and V for every multiclass run.
- Multiclass is N/S/V only (F and Q are dropped); say so in the README wherever results are compared with the literature.

**Rules for every step:**
- One change at a time.
- Retrain under grouped CV with seeds 42, 43, 44 (42–46 from step 3 on).
- Decide only on OOF per-class (S vs N, V vs N) ROC-AUC and PR-AUC. Never use DS2 for a choice.
- A change counts only if its gain exceeds the measured seed-to-seed spread.
- Make the decision table with `scripts/compare_oof.py`, using the previous step's runs as the reference. The INT8 rows decide. For 2a, run it once per weighting row, with that row's binary run as the reference. Its P(S)/P(V) AUCs and S<->V counts are descriptive only, and its INT8-minus-float table is the quantization check.
- Report each step's results to the user before starting the next one.

**Demo model (user's decision, 2026-12-31, replaces item1):** procedure 2's seed 42 model, `artifacts/dechazal/final2/separate/cv/bn_folded_seed42` (INT8, needs its `rr_norm.json`), at threshold **0.25** from `artifacts/dechazal/demo/threshold.json`, not the run's own 0.70. 0.25 catches 95% of V beats on DS1 OOF. The model and the target were chosen after seeing DS2, so say that wherever its DS2 scores are quoted: V beats flagged 97.3%, S 65.0%, normal 2.9%, F1 0.813. It misses more abnormal beats than item1 (728 against 606). Both run dirs are gitignored and exist only on this computer: don't delete or overwrite them. Details: diagnosis.md, "Demo model, revised".

**Recall-first final model: failed, not used.** Procedure 2 on all 44 MIT-BIH records (`train_cv.py --train-set mitbih`, `artifacts/dechazal/final_mitbih`), tested once on INCART with `scripts/final_mitbih.py --test` on 2026-12-31. Seed 42 flags 91.7% of V beats (needed 95%) and 3.8% of normal beats. Seed 43 meets both limits, but its INCART score can't make it final. It then failed the VitalDB test.
- The demo model on INCART, threshold fixed beforehand: V 95.8%, S 97.2%, normal 12.2%.
- INCART is used up: don't score it again, delete `incart_results.json` (the lock), or tune anything on it. Descriptive questions can use `final_mitbih/cv/incart_*.npz`.
- **Second attempt: also failed.** Seed 43 at 0.30 was tested once on VitalDB (surgical patients, lead II, outside AF) on 2026-12-31: V 92.3% (needed 95%), normal 0.59%, S 48.9%. The demo model there: V 94.2%, S 54.0%, normal 1.4% (diagnosis.md, "Final VitalDB test results").
- VitalDB is used up: don't score it again, delete `final_vitaldb/vitaldb_results.json` (the lock), or tune anything on it. Descriptive questions can use `data/vitaldb/final_scores.pkl`. Read its ECG from the `.vital` files: the web API's CSV tracks are up to 1 s off the labels.
- `--train-set mitbih` models train on DS2, so never score them on DS2. This is the only exception to the DS2 rules above.

**Final model (third attempt, passed on 2026-12-31):** `artifacts/dechazal/combined/final_model` (INT8, needs its `rr_norm.json`, threshold 0.117), seed 43 of `scripts/train_combined.py`, trained on MIT-BIH and part of VitalDB. On 177 held-out VitalDB patients: V 99.9%, S 94.9%, normal 12.1% (diagnosis.md, "Combined-data model results").
- Wherever these are quoted, say that AF and the slow-rhythm S beats are left out (all S: 75.5%), and that the test patients come from the same hospital as part of the training data.
- The test patients are used up: don't score them again, delete `combined/test_results.json` (the lock), or tune anything on them. INCART and DS2 stay closed too, and MIT-BIH fold 4 and most of DS2 are in this model's training parts.

**Parked:** AF handling (diagnosis.md, "Parked: atrial fibrillation"), Pan-Tompkins, DS2 sensitivity analysis, pruning, firmware header regeneration, calibration sweep, and fair QAT.

**Final-model procedure, first attempt: stopped.** 17 fixed epochs for fold and final models, constant or cosine learning rate (`artifacts/dechazal/final`). Neither arm passes the S and V floor, so no model is chosen. item1's OOF numbers are optimistic because its folds early-stop on the patients they are scored on: don't quote them as expected performance on new patients, and don't use them as the floor for a procedure without that advantage.

**Final-model procedure 2: won on DS1, and its seed 42 is the demo model at a lower threshold.** `--stop-on separate` (`artifacts/dechazal/final2/separate`): each fold model stops on the next fold, and the final model stops on fold 4. It beats the constant arm narrowly (INT8 OOF S PR-AUC 0.205 vs. 0.145, spread 0.055), and all final models pass. Quote these OOF numbers, not item1's, as the DS1 estimate for new patients.
- Seed 42 is its reported model, fixed before any run. Keep its runs and its 0.70 results unchanged: they are the pre-fixed evaluation.
- No more training procedures are tested on DS1.
- DS2 was evaluated once, on 2026-12-31 (diagnosis.md, "Final DS2 evaluation"). Seed 42: F1 0.770, V beats flagged 89.3%, S 25.3%, normal 0.64%. Don't score DS2 again, delete `ds2_seeds.csv` (the lock), or tune anything on this result. Descriptive questions can use each run's `ds2_predictions.npz`.

**The problem these procedures address:** the old epoch count (median of the folds' best epochs) and the transfer of the pooled-OOF threshold to the final model. In step 1, seed 44's final model gave 12,917 DS2 FPs at its OOF threshold; seeds 42 and 43 gave 96 and 300. OOF decisions are unaffected. Don't export a model to firmware before the user's approval.

## Deployment constraints

- The deployed firmware will detect R-peaks itself using Pan-Tompkins, not ground-truth annotations. Feature extraction should accept R-peak locations from any source (annotation-derived or detector-derived), so the model can later be evaluated using Pan-Tompkins detections on MIT-BIH instead of the expert annotations — not yet implemented.
