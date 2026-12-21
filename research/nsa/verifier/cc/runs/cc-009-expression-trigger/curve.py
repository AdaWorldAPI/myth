"""Curve since the last inference (stride 8, offsets 0,2,4,6): local group displacement, 3 pairs x 2 sides x
(up, outward), face units, from decoder MVs, from true landmarks and from codec + LK. The output holds
per-frame features and blendshapes of a face: keep it local.
usage: python -I curve.py CLIP.mp4 DUMP_DIR OUT.npz"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from localmotion import g, lk_groups, x  # noqa: E402

rows = []
for o in (0, 2, 4, 6):
    pos = None
    for i in range(g.N):
        if pos is None or i % 8 == o:
            ref, pos, acc, alk = i, g.myth[i].copy(), np.zeros((3, 2, 2)), np.zeros((3, 2, 2))
            nbr = np.argsort(((pos[:, None] - pos[None]) ** 2).sum(-1), 1)[:, :g.KNN]
        else:
            vx, vy, ok = g.sample(g.maps[i], pos)
            v = np.stack([vx, vy], 1); v[~ok] = np.nan
            fit = x.head_velocity(pos[x.RIGID], v[x.RIGID])
            if fit:
                fr, iod = x.face_frame(pos)
                w = lk_groups(i, pos, fit[0]) @ fr / iod * np.array([[1, -1], [1, 1]])
                alk += np.where(np.isfinite(w), w, 0)
                for k, sides in enumerate(x.PAIR.values()):
                    for m, idx in enumerate(sides):
                        if np.isfinite(v[idx]).all(1).sum() >= 3:
                            acc[k, m] += (np.nanmedian(v[idx], 0) - fit[0](pos[idx].mean(0))) @ fr / iod * [1, 1 if m else -1]
            med = np.nanmedian(v[nbr], 1); pos = pos + np.where(np.isnan(med), 0, med)
        lm = np.zeros((3, 2, 2))
        if i != ref:
            p, q = g.mp[ref], g.mp[i]; h, _ = x.head_velocity(p[x.RIGID], (q - p)[x.RIGID]); fr, iod = x.face_frame(p)
            for k, sides in enumerate(x.PAIR.values()):
                for m, idx in enumerate(sides): lm[k, m] = (np.median((q - p)[idx], 0) - h(p[idx].mean(0))) @ fr / iod * [1, 1 if m else -1]
        rows.append(np.r_[o, ref, i, acc.ravel(), lm.ravel(), alk.ravel()])
np.savez(sys.argv[3], f=np.array(rows), my=g.nd_my / 255, mp=g.nd_mp / 255)
