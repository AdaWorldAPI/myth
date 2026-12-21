"""Expression trigger with codec global and LK local motion.
usage: python -I trigger_lk.py CLIP.mp4 DUMP_DIR"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from localmotion import g, lk_groups, x  # noqa: E402

def trig(theta):
    src, ref, n, pos = np.zeros(g.N, dtype=int), 0, 0, None
    for i in range(g.N):
        fire = i == 0
        if not fire:
            vx, vy, ok = g.sample(g.maps[i], pos)
            v = np.stack([vx, vy], 1); v[~ok] = np.nan
            fit = x.head_velocity(pos[x.RIGID], v[x.RIGID])
            if fit:
                fr, iod = x.face_frame(pos)
                w = lk_groups(i, pos, fit[0]) @ fr / iod * np.array([[1, -1], [1, 1]])
                acc += np.where(np.isfinite(w), w, 0)
            sig = max(np.hypot(*(acc[:, 1] - acc[:, 0]).T).max(), np.hypot(*(acc[:, 1] + acc[:, 0]).T).max() / 2)
            fire = i - ref >= g.RMAX or sig > theta
            med = np.nanmedian(v[nbr], 1); pos = pos + np.where(np.isnan(med), 0, med)
        if fire:
            ref, pos, acc, n = i, g.myth[i].copy(), np.zeros((3, 2, 2)), n + 1
            nbr = np.argsort(((pos[:, None] - pos[None]) ** 2).sum(-1), 1)[:, :g.KNN]
        src[i] = ref
    return n, *x.score(src)


for t in (0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05):
    r = trig(t)
    print("\t".join(map(str, ("codec+LK6", t, r[0], g.N, f"{r[1]}/{len(g.events)}", r[2], *(f"{q:.4f}" for q in r[3:])))), flush=True)
