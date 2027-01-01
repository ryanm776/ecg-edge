"""Repeat the final model's training run and keep the weights after every epoch, for the page's replay.

  python record_learning.py --project <repo root> --run <run dir> --out-dir <folder for snaps.npz and hist.json>

Same recipe as `scripts/train_combined.py --stage train`, stopped at the epoch the run kept. Needs that script's
data/combined/beats.npz (`--stage build`). Prints how far the last weights are from the saved model.
"""
import argparse, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
sys.path[:0] = [a.project, os.path.join(a.project, "scripts")]
import tensorflow as tf, train, train_combined as C
from ecg import features as F, model as M

meta = json.load(open(os.path.join(a.run, "metrics.json"))); norm = json.load(open(os.path.join(a.run, "rr_norm.json")))
tf.config.threading.set_intra_op_parallelism_threads(5)
with np.load(os.path.join(a.project, "data", "combined", "beats.npz")) as z: d = {k: z[k] for k in z.files}
mean, std = F.fit_rr_normalizer(d["fit_rr"]); fit_rr, stop_rr = (F.apply_rr_normalizer(d[p + "_rr"], mean, std) for p in ("fit", "stop"))
for p in ("fit", "stop"): print(p, len(d[p + "_labels"]), "MIT-BIH N/S/V", np.bincount(d[p + "_labels"][~d[p + "_vital"]]), "VitalDB N/S/V", np.bincount(d[p + "_labels"][d[p + "_vital"]]))
print("R-R statistics match the run:", np.allclose(mean, norm["mean"]) and np.allclose(std, norm["std"]), flush=True)
w = C.balanced_beat_weights(d["stop_labels"], d["stop_vital"])
def stop_loss(labels, probs):
    p = np.clip(np.asarray(probs)[np.arange(len(labels)), labels], 1e-7, 1 - 1e-7); return float(np.sum(w * (1 - p) ** C.GAMMA * -np.log(p)))

tf.keras.utils.set_random_seed(meta["seed"])
m = train.build_model("bn_folded", d["fit_spec"].shape[1:], tf, M, n_classes=3); snaps, loss, fit = [[x.copy() for x in m.get_weights()]], [], m.fit
def keep(e, logs): snaps.append([x.copy() for x in m.get_weights()]); loss.append(float(logs["loss"])); print("epoch", e + 1, round(loss[-1], 5), flush=True)
m.fit = lambda *x, **k: fit(*x, **{**k, "verbose": 0, "callbacks": [tf.keras.callbacks.LambdaCallback(on_epoch_end=keep), *(k.get("callbacks") or [])]})
best = train.fit_model(m, tf, M, [d["fit_spec"], fit_rr], d["fit_labels"], ([d["stop_spec"], stop_rr], d["stop_labels"]), C.LEARNING_RATE, meta["best_epoch"], C.BATCH_SIZE,
                       loss=M.categorical_focal_loss(gamma=C.GAMMA, class_weights=None), monitor_loss=stop_loss)
np.savez(os.path.join(a.out_dir, "snaps.npz"), **{f"{i}_{j}": x for i, s in enumerate(snaps) for j, x in enumerate(s)})
json.dump({"loss": loss}, open(os.path.join(a.out_dir, "hist.json"), "w"))
saved = tf.keras.models.load_model(os.path.join(a.run, "ecg_multiscale_model.keras"), compile=False).get_weights()
print("best epoch", best, "| largest weight difference from the saved model:", max(float(np.abs(x - z).max()) for x, z in zip(snaps[-1], saved)))
