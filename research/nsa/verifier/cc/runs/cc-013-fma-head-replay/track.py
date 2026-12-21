"""cc-013: one clip as a replay track. "sparse" = cc-012 pipeline: inference after 8 frames or on model misfit;
head pose carried by the vector list, expression held from the last inference. "full" = every frame inferred.
Blendshapes are rescaled so the clip's own 20 % quantile is rest. Face-derived output: keep it local.
usage: python -I track.py MODEL.npy CLIP.mp4 DUMP_DIR OUT.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", d) for d in ("cc-005-mv-gate-hybrid", "cc-011-carried-crosshair", "cc-012-fast-turn-trigger")]
model, clip, dump, out = sys.argv[1:5]
sys.argv = [sys.argv[0], clip, dump]
import mvgate as g  # noqa: E402
from rotation import pose  # noqa: E402
from trigger import NP, blocks, rot, step  # noqa: E402

np.seterr(all="ignore")
P = np.load(model)
BL, _ = blocks(g)
E = g.nd_my / 255.0
q = np.quantile(E, 0.2, 0)
E = np.clip((E - q) / np.maximum(1 - q, 0.05), 0, 1)
A, REF = [], []
for i in range(g.N):
    m = g.myth[i]
    yaw, pitch, c, z = pose(P, m[:NP])
    e = m[263] - m[33]
    A.append([yaw, pitch, np.degrees(np.arctan2(e[1], e[0]))])
    REF.append((np.c_[m[:NP] - c, z], c, np.hypot(*e)))
A = np.array(A)
rest = np.median(A, 0)
sp, fired, held = [], [], []
for i in range(g.N):
    fire = i == 0
    if i:
        t, s = step(X, c, BL[i], iod)
        if t is not None:
            c, X, W = c + t[:2], (1 + t[2]) * X @ rot(t).T, W + np.degrees([t[4], -t[5], t[3]])
        fire = i - ref >= 8 or s["resid"] > 0.015
    if fire:
        ref, W, (X, c, iod) = i, A[i].copy(), REF[i]
    sp.append(W - rest)
    fired.append(int(fire))
    held.append(ref)
print(os.path.basename(clip)[:8], "inferences", sum(fired), "of", g.N, "| pose error against per-frame, deg mean",
      np.abs(np.array(sp) - (A - rest)).mean(0).round(2), "| range", np.ptp(A, axis=0).round(0))
json.dump(dict(full=(A - rest).round(2).tolist(), sparse=np.array(sp).round(2).tolist(), fired=fired, held=held,
               bs=np.round(E * 255).astype(int).tolist()), open(out, "w"), separators=(",", ":"))
