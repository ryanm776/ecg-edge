"""Pack the trained model, real ECG strips and the learning replay into data.js for the brain site.

  python export_site_data.py --project <Personal_Project> --run <run dir with .keras, rr_norm.json, threshold.json>
                             [--threshold <threshold.json>] [--snaps snaps.npz --hist hist.json] [--brain-from data.js] --out data.js

Works for the Flatten model and for the global-average-pooling one (it reads the Dense(64) kernel size).
--threshold replaces the run's own cutoff. --brain-from reuses the brain and neuron positions of an earlier data.js.
snaps.npz / hist.json come from record_learning.py. Needs tensorflow, wfdb, scipy, and nilearn without --brain-from.
"""
import argparse, base64, csv, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True); ap.add_argument("--run", required=True)
ap.add_argument("--snaps"); ap.add_argument("--hist"); ap.add_argument("--out", default="data.js")
ap.add_argument("--stage2"); ap.add_argument("--threshold"); ap.add_argument("--brain-from"); a = ap.parse_args()
sys.path[:0] = [a.project]
import tensorflow as tf
from ecg import data, features as F, model as M

b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
f16 = lambda x: b64(np.asarray(x, "<f2"))
u8 = lambda x: b64(np.clip(np.round(np.asarray(x) * 255), 0, 255).astype("u1"))
FS, HALF, LEN = 360, 125, 7200
# From MIT-BIH fold 3, which the final model never saw. Chosen by their labels, before running the network on them.
STRIPS = [("121", 360000, "Steady, with one early and one ventricular beat"), ("208", 180000, "Many ventricular beats"),
          ("220", 145800, "Short runs of early beats"), ("222", 428400, "Every other beat comes early")]

# ---------- model: fold each BatchNorm into its conv, so the page only needs conv + bias + ReLU6 ----------
def split(w):
    """Keras get_weights() order for the N/S/V bn_folded model, matched by shape."""
    ker = {s: next(i for i, x in enumerate(w) if x.shape == s) for s in [(1, 5, 1, 8), (5, 1, 1, 8), (3, 3, 16, 32), (5, 8), (64, 3)]}
    d64 = next(i for i, x in enumerate(w) if x.ndim == 2 and x.shape[1] == 64)
    return ker, d64

def pack(m, weights=None):
    if weights is not None: m.set_weights(weights)
    L = m.layers; convs = [l for l in L if isinstance(l, tf.keras.layers.Conv2D)]
    out = {}
    for c in convs:
        bn = next(l for l in L if isinstance(l, tf.keras.layers.BatchNormalization) and l.input is c.output)
        k, b = c.get_weights(); g, be, mu, var = bn.get_weights(); s = g / np.sqrt(var + bn.epsilon)
        name = {(1, 5): "t", (5, 1): "f", (3, 3): "c"}[c.kernel_size]
        out[name] = (k * s, (b - mu) * s + be)
    for l in L:
        if isinstance(l, tf.keras.layers.Dense):
            k, b = l.get_weights(); out["r" if k.shape[0] == 5 else "o" if k.shape[1] == 3 else "d"] = (k, b)
    return out

model = tf.keras.models.load_model(os.path.join(a.run, "ecg_multiscale_model.keras"), compile=False)
P = pack(model); nd = P["d"][0].shape[0]; pooled = nd == 40
norm = json.load(open(os.path.join(a.run, "rr_norm.json"))); thr = json.load(open(a.threshold or os.path.join(a.run, "threshold.json")))["threshold"]

def edges(P):
    """Connection strength between units: |weight|, or the norm over positions where one unit is a whole map."""
    d = P["d"][0]; conv = d[:nd - 8]
    cd = np.abs(conv) if pooled else np.linalg.norm(conv.reshape(-1, 32, 64), axis=0)
    return [np.linalg.norm(P["c"][0], axis=(0, 1)), cd, np.abs(d[nd - 8:]), np.abs(P["o"][0])]

# ---------- ECG strips ----------
strips, S_all, R_all = [], [], []
for rec, start, title in STRIPS:
    r, an = data.load_record(rec, os.path.join(a.project, "data"))
    sig = F.bandpass_filter(r.p_signal[:, data.lead_index(r.sig_name, data.LEAD)], r.fs)
    pos = np.flatnonzero(F.beat_annotation_mask(an.symbol)); smp = an.sample[pos]; sy = np.array(an.symbol)[pos]
    rr = np.diff(smp) / FS; beats = []
    for j in range(1, len(pos) - 1):
        if not (start + HALF <= smp[j] < start + LEN - HALF) or sy[j] not in F.SYMBOL_MAP: continue
        S_all.append(F.compute_spectrogram(sig[smp[j] - HALF:smp[j] + HALF], FS)); R_all.append(F.compute_rr_timing_features(rr, j))
        beats.append({"at": int(smp[j] - start), "label": F.aami_class([sy[j]])[0], "rr": [round(float(x), 5) for x in rr[max(0, j - 10):j + 1]]})
    seg = sig[start:start + LEN]
    strips.append({"record": rec, "title": title, "signal": b64(np.round(seg * 2000).astype("<i2")), "beats": beats})
S_all = np.array(S_all, "f4")[..., None]; R_all = np.array(R_all, "f4"); Z = F.apply_rr_normalizer(R_all, norm["mean"], norm["std"])
truth = np.array([b["label"] for s in strips for b in s["beats"]])

def probe(m):
    relu = [l.output for l in m.layers if isinstance(l, tf.keras.layers.ReLU)]
    byn = {}
    for o in relu: byn[(len(o.shape), o.shape[-1])] = byn.get((len(o.shape), o.shape[-1]), []) + [o]
    cv = {c.kernel_size: c for c in m.layers if isinstance(c, tf.keras.layers.Conv2D)}
    # the two 8-filter maps, in the order (1,5) then (5,1)
    order = byn[(4, 8)]
    pm = tf.keras.Model(m.inputs, order + byn[(4, 32)] + byn[(2, 8)] + byn[(2, 64)] + [m.outputs[0]])
    v = pm.predict([S_all, Z], verbose=0)
    return np.concatenate([x.mean((1, 2)) if x.ndim == 4 else x for x in v], 1)
act = probe(model); scale = np.maximum(np.percentile(act[:, :120], 97, axis=0), 1e-3)

# ---------- learning replay ----------
replay = None
if a.snaps:
    z = np.load(a.snaps); n_ep = 1 + max(int(k.split("_")[0]) for k in z.files); n_w = len(model.get_weights())
    E, A, prune = [], [], []
    keep = model.get_weights()
    for e in range(n_ep):
        d = z[f"{e}_{split([z[f'{e}_{j}'] for j in range(n_w)])[1]}"]; cd = edges(pack(model, [z[f"{e}_{j}"] for j in range(n_w)]))[1]
        prune.append([int((cd > .1 * cd.max()).sum()), round(float((np.abs(d) < 1e-3).mean()), 3), int((np.linalg.norm(d, axis=0) > .05 * np.linalg.norm(d, axis=0).max()).sum())])
        E.append(np.concatenate([x.ravel() for x in edges(pack(model, [z[f"{e}_{j}"] for j in range(n_w)]))])); A.append(probe(model))
    model.set_weights(keep)
    A = np.array(A); rs = np.maximum(np.percentile(A[-1][:, :120], 97, axis=0), 1e-3)
    E = np.array(E); sizes = np.cumsum([0, 512, 2048, 40, 192])
    for i in range(4): E[:, sizes[i]:sizes[i + 1]] /= np.percentile(E[:, sizes[i]:sizes[i + 1]], 99.5)
    pr = A[..., 120:]; call = np.where(1 - pr[..., 0] <= thr, "N", np.where(pr[..., 1] >= pr[..., 2], "S", "V"))
    hits = [{c: int((k[truth == c] == c).sum()) for c in "NSV"} for k in call]
    print("replay hits", hits, "\nsaved vs replay final, mean |dP|", np.abs(A[-1][:, 120:] - act[:, 120:]).mean())
    replay = {"epochs": n_ep - 1, "edges": u8(E), "act": u8(A[..., :120] / rs), "probs": f16(pr), "hits": hits, "prune": prune, "loss": json.load(open(a.hist))["loss"]}

# ---------- brain surface (fsaverage5 pial) and where each neuron sits ----------
if a.brain_from:
    old = json.loads(open(a.brain_from).read().removeprefix("window.DATA=").rstrip().rstrip(";")); brain, neurons = old["brain"], old["neurons"]
else:
    import nilearn.datasets as nd_, nilearn.surface as ns
    fs5 = nd_.fetch_surf_fsaverage("fsaverage5"); V, T, U = [], [], []
    for h in ("left", "right"):
        mesh = ns.load_surf_mesh(fs5[f"pial_{h}"]); c, f = np.asarray(mesh[0]), np.asarray(mesh[1])
        T.append(f + sum(map(len, V))); V.append(c); U.append(ns.load_surf_data(fs5[f"sulc_{h}"]))
    V, T, U = np.concatenate(V), np.concatenate(T), np.concatenate(U)
    rng = np.random.default_rng(1)
    def place(center, n, radius, depth):
        d = np.linalg.norm(V - center, axis=1); side = np.sign(center[0]) or 1
        cand = V[(d < radius) & (V[:, 0] * side > 2)]; core = np.array([side * 28, -18, 12.])
        cand = cand + (core - cand) * (depth + .22 * rng.random((len(cand), 1)))
        got = [cand[np.argmin(np.linalg.norm(cand - center, axis=1))]]
        while len(got) < n: got.append(cand[np.argmax(np.min([np.linalg.norm(cand - g, axis=1) for g in got], axis=0))])
        return np.array(got)
    X = np.concatenate([place(np.array([-12, -94, 2.]), 8, 24, .06), place(np.array([12, -94, 2.]), 8, 24, .06)] +
        [x for x in [np.stack([place(np.array([-42, -62, -8.]), 16, 30, .08), place(np.array([42, -62, -8.]), 16, 30, .08)], 1).reshape(-1, 3)]] +
        [np.stack([place(np.array([-58, -20, 6.]), 4, 17, .06), place(np.array([58, -20, 6.]), 4, 17, .06)], 1).reshape(-1, 3)] +
        [np.stack([place(np.array([-38, -30, 48.]), 32, 40, .08), place(np.array([38, -30, 48.]), 32, 40, .08)], 1).reshape(-1, 3)] +
        [np.array([[-26, 50, 8], [3, 54, 24], [28, 50, 8.]])])
    brain = {"v": b64(np.round(V * 200).astype("<i2")), "t": b64(T.astype("<u2")), "s": u8((U - np.percentile(U, 2)) / np.ptp(np.percentile(U, [2, 98])))}
    neurons = [[round(float(c), 1) for c in x] for x in X]

# ---------- experiment log: S PR-AUC, pooled out-of-fold, INT8 ----------
WIN = "rr_norm"                                                    # the change whose early-beat gain beat the seed spread; app.js draws it in red
log = []
base = a.stage2 or os.path.join(a.project, "artifacts/dechazal/stage2")
for d, run, text in [("step1_beat_rr", None, "Starting point"), ("step1_beat_rr", "step1", "Measure only true R-R intervals"), ("step1b_mlii", "step1b", "Use the same ECG lead for everyone"),
    ("step2a_matched", "nsv_matched", "Predict three beat types, not two"), ("step2b", "nsv_balanced", "Weight rare beat types more"), ("step3a", "nsv_rr30", "Average 30 R-R intervals, not 10"),
    ("step3b", "rr_norm", "Standardize the timing inputs"), ("item1", "item1", "Exclude intervals that span flutter"), ("item4", "item4", "Shrink it with average pooling"), ("item6/vs_item1", "incart", "Add patients from another database")]:
    rows = [r for r in csv.DictReader(open(os.path.join(base, d, "oof_comparison_seeds.csv"))) if r["model"] == "int8"]
    name = run or rows[0]["run"]
    log.append({"text": text, **({"win": True} if run == WIN else {}), "v": [round(float(r["S_pr_auc"]), 4) for r in rows if r["run"] == name]})
    print(name, log[-1])

out = {"model": {k: [list(w.shape), f16(w), f16(b)] for k, (w, b) in P.items()}, "pooled": pooled, "threshold": thr, "norm": norm,
       "params": int(model.count_params()), "scale": [round(float(x), 5) for x in scale], "edges": [f16(e / np.percentile(e, 99.5)) for e in edges(P)],
       "meanSpec": f16(S_all[truth == "N"].mean(0)), "strips": strips, "replay": replay, "log": log,
       "check": f16(act[:, 120:]), "neurons": neurons, "brain": brain}
open(a.out, "w").write("window.DATA=" + json.dumps(out, separators=(",", ":")) + ";\n")
cd = edges(P)[1]; print("saved model: conv->dense connections above a tenth of the strongest:", int((cd > .1 * cd.max()).sum()), "of", cd.size, "| near-zero", round(float((np.abs(P["d"][0]) < 1e-3).mean()), 3))
print("beats", len(truth), {c: int((truth == c).sum()) for c in "NSV"}, "MB", os.path.getsize(a.out) / 1e6)
