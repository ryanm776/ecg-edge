// The real network, from raw ECG to N / S / V. Same steps as ecg/features.py and ecg/model.py.
// Works for the Flatten model and the global-average-pooling one (DATA.pooled).
var NET = (() => {
  const D = (typeof window !== "undefined" ? window : globalThis).DATA;
  const bytes = s => { const t = atob(s), o = new Uint8Array(t.length); for (let i = 0; i < o.length; i++) o[i] = t.charCodeAt(i); return o; };   // a plain loop: Uint8Array.from is many times slower
  const f16 = s => {
    const u = new Uint16Array(bytes(s).buffer), o = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) {
      const h = u[i], e = h >> 10 & 31, m = h & 1023, g = h >> 15 ? -1 : 1;
      o[i] = g * (e ? 2 ** (e - 15) * (1 + m / 1024) : m * 2 ** -24);
    }
    return o;
  };
  const layer = {};
  for (const k in D.model) layer[k] = { s: D.model[k][0], w: f16(D.model[k][1]), b: f16(D.model[k][2]) };
  const meanSpec = f16(D.meanSpec), relu6 = x => x < 0 ? 0 : x > 6 ? 6 : x;

  // scipy.signal.spectrogram(fs=360, nperseg=64, noverlap=48): Tukey(0.25) window, mean removed, density scaling
  const N = 64, win = Float64Array.from({ length: N }, (_, n) => {
    const a = .25 * N / 2;
    return n < a ? .5 * (1 + Math.cos(Math.PI * (n / a - 1))) : n > N - a ? .5 * (1 + Math.cos(Math.PI * (n / a - 2 / .25 + 1))) : 1;
  });
  const wss = win.reduce((a, w) => a + w * w, 0);
  const COS = Float64Array.from({ length: N }, (_, i) => Math.cos(2 * Math.PI * i / N)), SIN = Float64Array.from({ length: N }, (_, i) => Math.sin(2 * Math.PI * i / N));
  function spectrogram(x) {
    const T = 12, out = new Float32Array(33 * T); let lo = Infinity, hi = -Infinity;
    for (let t = 0; t < T; t++) {
      let mean = 0; for (let n = 0; n < N; n++) mean += x[t * 16 + n] / N;
      for (let f = 0; f <= 32; f++) {
        let re = 0, im = 0;
        for (let n = 0; n < N; n++) { const v = (x[t * 16 + n] - mean) * win[n], a = f * n % N; re += v * COS[a]; im -= v * SIN[a]; }
        const p = (re * re + im * im) / (360 * wss) * (f % 32 ? 2 : 1), l = Math.log1p(p * 1000);
        out[f * T + t] = l; if (l < lo) lo = l; if (l > hi) hi = l;
      }
    }
    if (hi > lo) for (let i = 0; i < out.length; i++) out[i] = (out[i] - lo) / (hi - lo);
    return out;
  }
  // rr: up to 11 intervals, the last one follows the beat
  function rhythm(rr, shift = 0) {
    const n = rr.length, pre = rr[n - 2] + shift, post = Math.max(.15, rr[n - 1] - shift);
    let sum = shift; for (let i = 0; i < n - 1; i++) sum += rr[i];
    const mean = sum / (n - 1);
    return [pre, post, mean, pre / mean, pre / post];
  }
  const norm = r => r.map((v, i) => (v - D.norm.mean[i]) / D.norm.std[i]);

  function conv(x, H, W, { s: [kh, kw, ci, co], w, b }) {
    const o = new Float32Array(H * W * co), ph = kh >> 1, pw = kw >> 1;
    for (let y = 0; y < H; y++) for (let q = 0; q < W; q++) {
      const at = (y * W + q) * co; for (let c = 0; c < co; c++) o[at + c] = b[c];
      for (let i = 0; i < kh; i++) for (let j = 0; j < kw; j++) {
        const yy = y + i - ph, xx = q + j - pw; if (yy < 0 || xx < 0 || yy >= H || xx >= W) continue;
        for (let c = 0; c < ci; c++) { const v = x[(yy * W + xx) * ci + c]; if (v) { const k = ((i * kw + j) * ci + c) * co; for (let d = 0; d < co; d++) o[at + d] += v * w[k + d]; } }
      }
      for (let c = 0; c < co; c++) o[at + c] = relu6(o[at + c]);
    }
    return o;
  }
  function dense(x, { s: [n, m], w, b }) {
    const o = Float32Array.from(b);
    for (let i = 0; i < n; i++) if (x[i]) for (let j = 0; j < m; j++) o[j] += x[i] * w[i * m + j];
    return o;
  }
  const unitMean = (x, c) => { const o = new Float32Array(c); for (let i = 0; i < x.length; i++) o[i % c] += x[i] * c / x.length; return o; };

  /** Run one beat. Returns probabilities, the call, all 123 activations (0 to ~1) and the 16 first-layer maps. */
  function run(spec, rr, cut = {}) {
    if (cut.shape) spec = meanSpec;
    const z = cut.rhythm ? [0, 0, 0, 0, 0] : norm(rr);
    const a = conv(spec, 33, 12, layer.t), f = conv(spec, 33, 12, layer.f), p = new Float32Array(16 * 6 * 16);
    for (let y = 0; y < 16; y++) for (let x = 0; x < 6; x++) for (let c = 0; c < 8; c++) {
      let m = 0, n = 0;
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) { const k = ((2 * y + i) * 12 + 2 * x + j) * 8 + c; m = Math.max(m, a[k]); n = Math.max(n, f[k]); }
      p[(y * 6 + x) * 16 + c] = m; p[(y * 6 + x) * 16 + 8 + c] = n;
    }
    const c = conv(p, 16, 6, layer.c), r = dense(z, layer.r).map(relu6), flat = D.pooled ? unitMean(c, 32) : c, joined = new Float32Array(flat.length + 8);
    joined.set(flat); joined.set(r, flat.length);
    const d = dense(joined, layer.d).map(relu6), o = dense(d, layer.o), top = Math.max(...o), e = o.map(v => Math.exp(v - top)), sum = e[0] + e[1] + e[2], P = [...e].map(v => v / sum);
    const act = new Float32Array(123); let k = 0;
    for (const part of [unitMean(a, 8), unitMean(f, 8), unitMean(c, 32), r, d]) for (const v of part) { act[k] = Math.min(1.2, v / D.scale[k]); k++; }
    act.set(P, 120);
    return { P, call: call(P), act, a, f, z, spec };
  }
  // Round every weight to a given number of bits, one scale per output channel (weights only; the real export also rounds activations)
  const full = {}; for (const k in layer) full[k] = layer[k].w;
  function quantize(bits) {
    for (const k in layer) {
      const w = full[k]; if (bits >= 32) { layer[k].w = w; continue; }
      const co = layer[k].s.at(-1), top = new Float32Array(co), q = 2 ** (bits - 1) - 1, o = new Float32Array(w.length);
      for (let i = 0; i < w.length; i++) top[i % co] = Math.max(top[i % co], Math.abs(w[i]));
      for (let i = 0; i < w.length; i++) { const s = top[i % co] / q; o[i] = s ? Math.round(w[i] / s) * s : 0; } layer[k].w = o;
    }
  }
  const call = P => 1 - P[0] <= D.threshold ? "N" : P[1] >= P[2] ? "S" : "V";
  const strips = D.strips.map(s => {
    const x = Float32Array.from(new Int16Array(bytes(s.signal).buffer), v => v / 2000);
    return { ...s, x, beats: s.beats.map(b => ({ ...b, spec: spectrogram(x.subarray(b.at - 125, b.at + 125)), t: rhythm(b.rr) })) };
  });
  return { D, bytes, f16, layer, run, call, rhythm, strips, spectrogram, quantize };
})();
if (typeof module !== "undefined") module.exports = NET;
