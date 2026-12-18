"""Scratch: weak unilateral cue on strong bilateral movement, and the eyeBlink extra-crossing case list.
usage: python -I weakcue.py DUMP_DIR LABEL   (cases from the oracle: min(L,R) >= 64, 3 <= |L-R| < 13)"""
import os, sys
import numpy as np
D, label = sys.argv[1:3]
rows = np.load(os.path.join(D, "p3_rows.npy")); n = len(rows)
c = np.clip(np.fromfile(os.path.join(D, f"p3_coded_{n}x52.i16"), "<i2").reshape(n, 52).astype(np.int64), 0, 255)
r = np.fromfile(os.path.join(D, f"p3_ref_{n}x52.i16"), "<i2").reshape(n, 52).astype(np.int64)
PAIRS = [(1, 2), (4, 5), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (24, 26),
         (28, 29), (30, 31), (33, 39), (34, 35), (36, 37), (44, 45), (46, 47), (48, 49), (50, 51)]
kept = flip = erased = 0; dev = []; faces = set()
for l, rr in PAIRS:
    a, b = r[:, l] - r[:, rr], c[:, l] - c[:, rr]
    sel = (np.minimum(r[:, l], r[:, rr]) >= 64) & (np.abs(a) >= 3) & (np.abs(a) < 13)
    for i in np.nonzero(sel)[0]:
        faces.add(i); dev.append(abs(int(b[i] - a[i])))
        if b[i] == 0: erased += 1
        elif np.sign(b[i]) == np.sign(a[i]): kept += 1
        else: flip += 1
names = open(os.path.join(D, "..", "..", "p13_img", "names.txt")).read().split() if os.path.exists(os.path.join(D, "..", "..", "p13_img", "names.txt")) else None
a, b = r[:, 9] - r[:, 10], c[:, 9] - c[:, 10]
blink = np.nonzero((np.abs(a) < 13) & (np.abs(b) >= 13))[0]
print(f"{label}: cases {len(dev)} on {len(faces)} faces  kept/flipped/erased {kept}/{flip}/{erased}  mean/max |dasym| {np.mean(dev):.1f}/{max(dev)}  blink extra {len(blink)}: {' '.join(str(int(rows[i])) for i in blink)}")
