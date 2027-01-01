"""Sculpt a stylised anatomical heart (front view: x = viewer's right, y up, z towards the viewer) -> heart.js"""
import base64, sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes
h = 1.5; lo = np.array([-62, -66, -52.]); n = (np.array([126, 156, 96]) / h).astype(int)
G = np.stack(np.meshgrid(*[lo[i] + h * np.arange(n[i]) for i in range(3)], indexing="ij"), -1).astype("f4")
def cone(a, b, r1, r2):
    a, b = np.array(a, "f4"), np.array(b, "f4"); d = b - a; t = np.clip(((G - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(G - a - t[..., None] * d, axis=-1) - (r1 + (r2 - r1) * t)
def curve(p, k=14):
    p = np.array(p, float); P = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    for i in range(1, len(P) - 2):
        for t in np.linspace(0, 1, k, endpoint=False):
            a, b, c, d = P[i - 1:i + 3]; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [p[-1]])
def smin(a, b, k): m = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * m - k * m * (1 - m)
def tube(p, r, r2=None, k=5):
    c = curve(p, k); r2 = r2 or r; f = np.full(G.shape[:3], 1e3, "f4"); m = len(c) - 1
    for i in range(m): f = np.minimum(f, cone(c[i], c[i + 1], r + (r2 - r) * i / m, r + (r2 - r) * (i + 1) / m))
    return f
def ends(p, r):  # hollow the open end of a vessel
    a, b = np.array(p[-2], float), np.array(p[-1], float); d = (b - a) / np.linalg.norm(b - a); return cone(b - d * 5, b + d * 14, r, r), (G - (b - d * .5)) @ d
vent = smin(smin(cone([6, 6, -8], [20, -20, 2], 29, 26), cone([20, -20, 2], [37, -48, 12], 26, 12), 9), smin(cone([-13, 4, 9], [2, -16, 14], 25, 21), cone([2, -16, 14], [26, -42, 18], 21, 9), 9), 4)
atria = smin(smin(cone([-31, 24, -4], [-29, 10, -4], 18, 17), cone([-18, 32, 10], [-8, 30, 17], 9, 5), 6), smin(cone([4, 29, -25], [22, 27, -23], 17, 16), cone([30, 28, -10], [31, 20, 4], 9, 5), 6), 5)
V = [([(-2, 14, 0), (-7, 40, 6), (-4, 58, 2), (10, 68, -8), (24, 60, -20), (27, 38, -31), (26, 14, -36)], 9.5, 7), ([(2, 14, 20), (10, 32, 18), (18, 46, 6), (24, 50, -8)], 9.5, 8), ([(22, 49, -6), (40, 50, -14), (54, 46, -20)], 6.5, 5.5),
     ([(20, 48, -6), (0, 46, -14), (-26, 44, -16), (-48, 42, -20)], 6.5, 5.5), ([(-30, 26, -6), (-29, 50, -4), (-27, 76, -4)], 7.5, 7), ([(-30, 12, -8), (-28, -10, -18), (-27, -28, -22)], 7.5, 7.5),
     ([(-3, 62, 1), (-9, 74, 3), (-14, 86, 3)], 4.2, 3.8), ([(6, 67, -5), (5, 78, -5), (4, 88, -5)], 3.6, 3.4), ([(15, 67, -12), (20, 78, -13), (26, 87, -14)], 3.8, 3.4),
     ([(20, 32, -34), (40, 34, -40), (52, 36, -44)], 4.4, 4), ([(20, 22, -34), (40, 20, -40), (50, 18, -44)], 4.4, 4)]
vess = np.full(G.shape[:3], 1e3, "f4")
for p, a, b in V: vess = smin(vess, tube(p, a, b), 2)
body = smin(vent, atria, 3.5); F = smin(body, vess, 3)
smooth = gaussian_filter(smin(vent, atria, 3.5), 1.2); grad = np.stack(np.gradient(smooth, h), -1)
def lay(p):  # drop a path onto the muscle surface
    c = curve(p, 9)
    for _ in range(12):
        ix = ((c - lo) / h).T; d = map_coordinates(smooth, ix, order=1); g = np.stack([map_coordinates(grad[..., i], ix, order=1) for i in range(3)], -1); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-6; c = c - .7 * (d[:, None] - .5) * g
    return c
tubes = []
for p, a, b in [([(12, 20, 24), (22, 4, 32), (30, -16, 32), (36, -38, 28), (38, -54, 18)], 2.7, 1.5), ([(24, -2, 32), (38, -12, 22), (44, -28, 14)], 2., 1.2), ([(28, -14, 32), (40, -26, 24), (45, -40, 14)], 2., 1.2),
                ([(-6, 18, 26), (-26, 6, 26), (-36, -8, 12), (-28, -22, 0), (-10, -30, -4)], 2.8, 1.5), ([(-28, 0, 24), (-14, -14, 32), (2, -28, 32)], 2., 1.2), ([(20, 16, 20), (38, 6, 6), (42, -8, -14), (34, -24, -22)], 2.4, 1.4), ([(18, 0, 34), (4, -10, 36), (-4, -16, 34)], 1.8, 1.1)]:
    tubes.append((lay(p), a * .62, b * .5))  # coronary arteries: their own fine tubes, half sunk into the muscle
lumen = np.zeros(G.shape[:3], "f4")
for p, a, b in V:  # cut each open vessel flat and mark the hole inside it
    if p[-1][1] > 40 or p[-1][1] < -20 or abs(p[-1][0]) > 48:
        _, past = ends(p, b); near = tube([p[-2], p[-1]], b + 1.5) < 2.5; F = np.where(near & (past > -1.5), np.maximum(F, past), F)
        lumen = np.maximum(lumen, np.clip(1 - np.maximum((np.linalg.norm(G - np.array(p[-1], 'f4'), axis=-1) - b * .72) / 1.2, 0), 0, 1))
F = gaussian_filter(F, .55); v, t, nr, _ = marching_cubes(F, 0, spacing=(h, h, h)); v += lo
at = lambda f: map_coordinates(f, ((v - lo) / h).T, order=1)
dv, da, ds = at(vent), at(atria), at(vess); s = lambda x: 1 / (1 + np.exp(np.clip(x / 1.6, -30, 30)))
wv, wa, ws = s(dv - np.minimum(da, ds)), s(da - np.minimum(dv, ds)), s(ds - np.minimum(dv, da)); tot = wv + wa + ws
W = np.stack([wv / tot, wa / tot, ws / tot, at(lumen)], 1); t = t[:, ::-1]
VV, TT, WW, base = [v], [t], [W], len(v); SIDES = 8
for c, r1, r2 in tubes:
    c = gaussian_filter(c, (1.2, 0)); c = c[np.concatenate([[True], np.linalg.norm(np.diff(c, axis=0), axis=1) > .05])]; m = len(c); T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    g = np.stack([map_coordinates(grad[..., i], ((c - lo) / h).T, order=1) for i in range(3)], -1); g -= (g * T).sum(1, keepdims=True) * T; g /= np.linalg.norm(g, axis=1, keepdims=True); B = np.cross(T, g)
    r = (r1 + (r2 - r1) * np.linspace(0, 1, m))[:, None]; r[-1] *= .15; q = np.arange(SIDES) / SIDES * 2 * np.pi
    ring = np.concatenate([c + r * .35 * g + r * (np.cos(k) * g + np.sin(k) * B) for k in q]).reshape(SIDES, m, 3).transpose(1, 0, 2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(SIDES), indexing="ij"); a0 = i * SIDES + j; a1 = i * SIDES + (j + 1) % SIDES
    VV.append(ring); TT.append(np.concatenate([np.stack([a0, a1, a0 + SIDES], -1).reshape(-1, 3), np.stack([a1, a1 + SIDES, a0 + SIDES], -1).reshape(-1, 3)]) + base)
    WW.append(np.tile([1., 0, 0, 1], (len(ring), 1))); base += len(ring)
v, t, W = np.concatenate(VV), np.concatenate(TT), np.concatenate(WW)
b = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
open(sys.argv[1], "w").write('window.HEART={v:"%s",t:"%s",w:"%s"};\n' % (b(np.round(v * 200).astype("<i2")), b(t.astype("<u4")), b(np.round(W * 255).astype("u1"))))
print(len(v), "vertices", len(t), "triangles", v.min(0), v.max(0))
