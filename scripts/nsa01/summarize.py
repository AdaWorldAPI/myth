"""Scratch: the tracked measures of one P3 arm, against its own f64 oracle (same rows).
usage: python -I summarize.py DUMP_DIR LABEL
support / L1 / net direction, jawOpen net, eyeBlink threshold crossings that the oracle
does not have (|L−R| < 13 in the oracle, ≥ 13 coded), eyeSquint sign reversals, and the
bilateral totals (erased / flipped / spurious over all 20 pairs)."""
import os
import sys

import numpy as np

D, label = sys.argv[1:3]
rows = np.load(os.path.join(D, "p3_rows.npy"))
n = len(rows)
c = np.fromfile(os.path.join(D, f"p3_coded_{n}x52.i16"), "<i2").reshape(n, 52).astype(np.int64)
r = np.fromfile(os.path.join(D, f"p3_ref_{n}x52.i16"), "<i2").reshape(n, 52).astype(np.int64)
sub = os.environ.get("ROWS", "all")  # all | odd | even, by position among the coded faces
keep = np.ones(n, bool) if sub == "all" else np.arange(n) % 2 == (1 if sub == "odd" else 0)
ref_path = os.path.join(D, "p3_refused.npy")  # frames the DIV guard refused: absent, never values
refused = np.zeros(n, bool)
if os.path.exists(ref_path):
    refused[np.load(ref_path)] = True
label = f"{label} [{sub} faces: {int(keep.sum())}, refused {int((keep & refused).sum())}]"
keep &= ~refused
c, r = c[keep], r[keep]
c = np.clip(c, 0, 255)  # the output ruler: ordinals 0..255 (no row was wide in any arm so far)
d = c - r
PAIRS = [(1, 2), (4, 5), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (24, 26),
         (28, 29), (30, 31), (33, 39), (34, 35), (36, 37), (44, 45), (46, 47), (48, 49), (50, 51)]
T = 13


def pair_stats(l, rr):
    a, b = r[:, l] - r[:, rr], c[:, l] - c[:, rr]
    asym = np.abs(a) >= T
    erased = int((asym & (np.abs(b) < T)).sum())
    flipped = int((asym & (np.abs(b) >= T) & (np.sign(a) != np.sign(b))).sum())
    spurious = int((~asym & (np.abs(b) >= T)).sum())
    return erased, flipped, spurious


tot = np.array([pair_stats(l, rr) for l, rr in PAIRS]).sum(axis=0)
_, sq_flip, _ = pair_stats(19, 20)
_, _, blink_spur = pair_stats(9, 10)
print(f"{label}: support {int((d != 0).sum())}/{d.size}  L1 {int(np.abs(d).sum())}  up {int(d.clip(0).sum())} down {int((-d).clip(0).sum())} net {int(d.sum()):+}"
      f"  jawOpen net {int(d[:, 25].sum()):+}  eyeBlink spurious {blink_spur}  eyeSquint flips {sq_flip}"
      f"  bilateral erased/flipped/spurious {tot[0]}/{tot[1]}/{tot[2]}")
