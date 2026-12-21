"""cc-007: does ONE motion code per object explain independent real motion, or does it collapse into a
dense MV field? (deferred follow-up of ndarray .claude/plans/x265-sprite-replay-probe-v1.md)

Bands fixed before the run. Per P-frame (previous anchor -> current), object = the face. Models:
zero, translation, similarity (4 params), affine (6), and 16 translations (4x4 grid over the face box).
Robust fit (IRLS, Huber 1 px). Only frames with median displacement >= 1 px. Share within 1 px:
  PASS >= 90 %, KILL < 50 %, otherwise NEUTRAL.
Two motion sources: MediaPipe landmarks (independent of any codec) and H.264 P-frame MVs in the face
box (area weighted). Encoder vectors are rate-distortion choices, so the landmark row decides.
usage: python -I objectmotion.py CLIP.mp4 LANDMARKS_MEDIAPIPE.f32   (aggregates only)"""
import sys
import av
import numpy as np

clip, lmp = sys.argv[1:3]
lm = np.fromfile(lmp, dtype="<f4").reshape(-1, 478, 2).astype(float)
MVT = av.sidedata.sidedata.Type.MOTION_VECTORS


def design(p, kind):
    x, y, o, z = p[:, 0], p[:, 1], np.ones(len(p)), np.zeros(len(p))
    if kind == "translation":
        c = [(o, z), (z, o)]
    elif kind == "similarity":
        c = [(o, z), (z, o), (x, y), (-y, x)]
    else:
        c = [(o, z), (z, o), (x, z), (y, z), (z, x), (z, y)]
    return np.stack([np.stack(a, 1) for a in c], 2)  # n x 2 x params


def fit(p, d, w, kind):
    c = p.mean(0)
    s = max(np.abs(p - c).max(), 1.0)
    A = design((p - c) / s, kind)
    r = np.zeros(A.shape[2])
    k = np.ones(len(p))
    for _ in range(12):
        q = np.sqrt(w * k)[:, None]
        r = np.linalg.lstsq((A * q[:, :, None]).reshape(-1, A.shape[2]), (d * q).ravel(), rcond=None)[0]
        e = np.hypot(*(d - A @ r).T)
        k = 1 / np.maximum(e, 1.0)
    return e


def grid(p, d, w):
    lo, hi = p.min(0), p.max(0) + 1e-6
    g = ((p - lo) / (hi - lo) * 4).astype(int)
    e = np.zeros(len(p))
    for c in np.unique(g[:, 0] * 4 + g[:, 1]):
        m = g[:, 0] * 4 + g[:, 1] == c
        e[m] = fit(p[m], d[m], w[m], "translation")
    return e


KINDS = ["zero", "translation", "similarity", "affine", "16 translations"]
res = {s: {k: ([], []) for k in KINDS} for s in ("landmarks", "mv")}
used = {"landmarks": 0, "mv": 0}


present = np.isfinite(lm).all((1, 2)) & (np.abs(lm).sum((1, 2)) > 0)  # frames with a face


def run(src, p, d, w):
    if len(p) < 12 or np.median(np.hypot(*d.T)) < 1.0:
        return
    used[src] += 1
    for k in KINDS:
        e = np.hypot(*d.T) if k == "zero" else grid(p, d, w) if k.startswith("16") else fit(p, d, w, k)
        res[src][k][0].append(e)
        res[src][k][1].append(w)


c = av.open(clip)
s = c.streams.video[0]
s.codec_context.options = {"flags2": "+export_mvs"}
prev = 0
for i, fr in enumerate(c.decode(s)):
    if i >= len(lm):
        break
    t = int(fr.pict_type)
    if t == 2 and present[i] and present[prev]:
        run("landmarks", lm[prev], lm[i] - lm[prev], np.ones(478))
        sd = fr.side_data.get(MVT)
        if sd is not None:
            m = sd.to_ndarray()
            dst = np.stack([m["dst_x"], m["dst_y"]], 1).astype(float)
            lo, hi = lm[i].min(0), lm[i].max(0)
            ok = ((dst >= lo) & (dst <= hi)).all(1) & (m["source"] < 0)
            d = -np.stack([m["motion_x"], m["motion_y"]], 1) / m["motion_scale"][:, None]
            run("mv", dst[ok], d[ok], (m["w"].astype(float) * m["h"])[ok])
    if t in (1, 2):
        prev = i
print(f"== {clip.split('/')[-1][:8]}")
for src in res:
    print(f"  {src}: {used[src]} moving P-frames")
    if used[src]:
        for k in KINDS:
            e, w = (np.concatenate(x) for x in res[src][k])
            o = np.argsort(e)
            cw = np.cumsum(w[o]) / w.sum()
            q = lambda f: e[o][np.searchsorted(cw, f)]
            print(f"    {k:16} within 1 px {w[e <= 1].sum() / w.sum() * 100:5.1f}% | residual median {q(.5):6.2f} p90 {q(.9):7.2f} px")
