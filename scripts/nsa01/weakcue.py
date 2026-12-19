"""Weak unilateral cue on strong bilateral movement, and the eyeBlink extra-crossing cases with their margins.
usage: python -I weakcue.py DUMP_DIR LABEL [NAMES]
Cases come from the oracle: min(L, R) >= 64 and 3 <= |L - R| < 13. An extra blink crossing is oracle |L - R| < 13
with coded |L - R| >= 13; its margin is 13 - |oracle L - R| (the admission gate admits it only if margin <= M,
env M, default 5). Rows the DIV guard refused (p3_refused.npy) are excluded and counted, never read as values.
NAMES: optional names.txt (one line per dump row), to print face ids instead of row numbers."""
import os
import sys

import numpy as np

D, label = sys.argv[1:3]
names = open(sys.argv[3]).read().split("\n") if len(sys.argv) > 3 else None
M = int(os.environ.get("M", "5"))
T = 13
rows = np.load(os.path.join(D, "p3_rows.npy"))
n = len(rows)
c = np.clip(np.fromfile(os.path.join(D, f"p3_coded_{n}x52.i16"), "<i2").reshape(n, 52).astype(np.int64), 0, 255)
r = np.fromfile(os.path.join(D, f"p3_ref_{n}x52.i16"), "<i2").reshape(n, 52).astype(np.int64)
ref_path = os.path.join(D, "p3_refused.npy")
refused = set(np.load(ref_path).tolist()) if os.path.exists(ref_path) else set()
keep = np.array([j not in refused for j in range(n)], bool)
c, r, rows = c[keep], r[keep], rows[keep]
PAIRS = [(1, 2), (4, 5), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (24, 26),
         (28, 29), (30, 31), (33, 39), (34, 35), (36, 37), (44, 45), (46, 47), (48, 49), (50, 51)]
kept = flip = erased = 0
dev = []
faces = set()
for l, rr in PAIRS:
    a, b = r[:, l] - r[:, rr], c[:, l] - c[:, rr]
    sel = (np.minimum(r[:, l], r[:, rr]) >= 64) & (np.abs(a) >= 3) & (np.abs(a) < T)
    for i in np.nonzero(sel)[0]:
        faces.add(i)
        dev.append(abs(int(b[i] - a[i])))
        if b[i] == 0:
            erased += 1
        elif np.sign(b[i]) == np.sign(a[i]):
            kept += 1
        else:
            flip += 1
a, b = r[:, 9] - r[:, 10], c[:, 9] - c[:, 10]
blink = np.nonzero((np.abs(a) < T) & (np.abs(b) >= T))[0]
ident = lambda i: names[int(rows[i])].split(".")[0] if names else str(int(rows[i]))
cases = [f"{ident(i)}(oracle {int(a[i]):+d}, coded {int(b[i]):+d}, margin {T - abs(int(a[i]))})" for i in blink]
outside = [ident(i) for i in blink if T - abs(int(a[i])) > M]
print(f"{label}: refused {len(refused)}; weak cues {len(dev)} on {len(faces)} faces  kept/flipped/erased "
      f"{kept}/{flip}/{erased}  mean/max |dasym| {np.mean(dev):.1f}/{max(dev)}")
print(f"  blink extra {len(blink)}: {'; '.join(cases)}")
print(f"  gate margin <= {M}: {'PASS' if not outside else 'FAIL'}{' (outside: ' + ' '.join(outside) + ')' if outside else ''}")
