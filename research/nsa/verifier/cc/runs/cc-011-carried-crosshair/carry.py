"""cc-011: carry the iris crosshair and the nose offset between inferences.

At each inference (stride 8, offsets 0,2,4,6) the points start from Myth's landmarks; afterwards only the
decoder vectors and the previous / reference gray frame are used. Variants:
  mv       every point moves with the 16-neighbour median of the decoder vectors
  lk       every point by an LK patch started at the codec's global head motion
  rigid    eye corners move with the global head motion; nose and iris by LK
  search   like rigid, but the iris is found by a zero-mean SAD search (+-24 x +-8 px) of its 21x21
           reference patch around the head-predicted position; a poor match (closed lid) holds the crosshair
Output npz (per-frame signals of a face): keep it local.
usage: python -I carry.py CLIP.mp4 DUMP_DIR OUT.npz"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cc-009-expression-trigger"))
from localmotion import G, g, x  # noqa: E402

CORNERS, NOSE, IRIS = [33, 133, 362, 263], [4, 1, 5, 45, 275], [468, 473]
ALL = CORNERS + NOSE + IRIS
VARIANTS = ("mv", "lk", "rigid", "search")
Q, SX, SY = 10, 24, 8


def signals(p):
    """(crosshair -1..1, nose offset) from {index: point}."""
    e = p[263] - p[33]
    w = np.hypot(*e)
    ax = e / w
    t = [2 * (p[i] - (p[a] + p[b]) / 2) @ ax / max(abs((p[b] - p[a]) @ ax), 1) for i, a, b in ((468, 33, 133), (473, 362, 263))]
    return np.mean(t), (np.mean([p[k] for k in NOSE], 0) - (p[263] + p[33]) / 2) @ ax / w


def patch(im, c, rx=Q, ry=Q):
    cx, cy = int(round(c[0])), int(round(c[1]))
    if cx - rx < 0 or cy - ry < 0 or cx + rx >= g.W or cy + ry >= g.H:
        return None
    return im[cy - ry:cy + ry + 1, cx - rx:cx + rx + 1]


def search(ref, im, c):
    """Best zero-mean SAD match of ref around c: (position, SAD per pixel over patch contrast) or None."""
    win = patch(im, c, Q + SX, Q + SY)
    if win is None or ref is None:
        return None
    v = np.lib.stride_tricks.sliding_window_view(win, ref.shape)
    d = np.abs((v - v.mean((2, 3), keepdims=True)) - (ref - ref.mean())).mean((2, 3))
    iy, ix = np.unravel_index(d.argmin(), d.shape)
    return np.round(c) + [ix - SX, iy - SY], d.min() / max(np.abs(ref - ref.mean()).mean(), 1.0)


np.seterr(all="ignore")
rows = []
for o in (0, 2, 4, 6):
    P = None
    for i in range(g.N):
        if P is None or i % 8 == o:
            ref, pos = i, g.myth[i].copy()
            nbr = np.argsort(((pos[:, None] - pos[None]) ** 2).sum(-1), 1)[:, :g.KNN]
            P = {k: {j: pos[j].copy() for j in ALL} for k in VARIANTS}
            tmpl = {j: patch(G[i], pos[j]) for j in IRIS}
            tmpl = {j: None if z is None else z.copy() for j, z in tmpl.items()}
            off = {j: np.zeros(2) for j in IRIS}  # iris relative to its head-carried position
            base = {j: pos[j].copy() for j in IRIS}
        else:
            vx, vy, ok = g.sample(g.maps[i], pos)
            v = np.stack([vx, vy], 1)
            v[~ok] = np.nan
            fit = x.head_velocity(pos[x.RIGID], v[x.RIGID])
            med = np.nanmedian(v[nbr], 1)
            med = np.where(np.isnan(med), 0.0, med)
            head = fit[0] if fit else (lambda q: np.zeros(2))
            for j in ALL:
                P["mv"][j] = P["mv"][j] + med[j]
                for k in ("lk", "rigid", "search"):
                    q = P[k][j]
                    if j in CORNERS and k != "lk" or j in IRIS and k == "search":
                        P[k][j] = q + head(q)
                    else:
                        u = g.lk_patch(G[i - 1], G[i], *q, head(q))
                        P[k][j] = q + (u if u is not None and np.hypot(*(u - head(q))) < 25 else head(q))
            for j in IRIS:
                base[j] = base[j] + head(base[j])
                hit = search(tmpl[j], G[i], base[j] + off[j])
                if hit is not None and hit[1] < 0.6:
                    off[j] = hit[0] - base[j]
                P["search"][j] = base[j] + off[j]
            pos = pos + med
        rows.append(np.r_[o, ref, i, signals(g.myth[ref]), signals(g.mp[i]), *(signals(P[k]) for k in VARIANTS)])
np.savez(sys.argv[3], rows=np.array(rows), mp=g.nd_mp / 255.0)
