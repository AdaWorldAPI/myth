"""Local group motion for cc-009: global motion from the codec, local motion from LK patches (cc-005's
lk_patch) started at that global motion. Shared by curve.py and trigger_lk.py."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exprgate as x  # noqa: E402

g = x.g
np.seterr(all="ignore")
G = list(g.gray_frames())  # research harness; a live path needs only the previous frame


def lk_groups(i, pos, head):
    """Local group velocity by LK6-style patches, started at the codec's global head motion."""
    out = np.full((3, 2, 2), np.nan)
    for k, sides in enumerate(x.PAIR.values()):
        for m, idx in enumerate(sides):
            u = [g.lk_patch(G[i - 1], G[i], *pos[j], head(pos[j])) for j in idx]
            u = [(a - head(pos[j])) for a, j in zip(u, idx) if a is not None and np.hypot(*(a - head(pos[j]))) < 12]
            if len(u) >= 2:
                out[k, m] = np.median(u, 0)
    return out


