"""Score cc-012. Fast frame = true yaw or pitch change > 5 degrees in one frame (only clip old6 has any).
usage: python -I score.py NPZ_DIR   (aggregates only)"""
import sys

import numpy as np

TE = ["56", "58", "59", "60", "61", "64"]
TR = [f"old{k}" for k in range(8)] + ["52", "53", "54", "55"]
D = {c: dict(np.load(f"{sys.argv[1]}/{c}.npz")) for c in TR + TE}
SIG = ["turn", "acc", "shift", "miss", "resid"]
FAST = {c: np.r_[0, np.abs(np.diff(D[c]["truth"], axis=0)).max(1)] > 5 for c in D}
print("fast frames per clip:", {c: int(f.sum()) for c, f in FAST.items() if f.any()})
print(f"cost in this Python harness: cell table {np.median([D[c]['table_ns'] for c in D]):.0f} ns + step {np.median([D[c]['ns'] for c in D]):.0f} ns per frame; vectors per frame {np.mean([D[c]['blocks'] for c in D]):.0f}")

print("== signal per frame, inferred every frame before (stride 1): fast frames of old6 vs all frames of the other clips")
s = D["old6"]["stride,1"][0][:, 4:]
rest = np.concatenate([D[c]["stride,1"][0][1:, 4:] for c in D if c != "old6"])
for k, n in enumerate(SIG):
    a, b = s[FAST["old6"], k], rest[:, k]
    auc = (a[:, None] > b).mean() + (a[:, None] == b).mean() / 2
    print(f"  {n:6} fast median {np.median(a):.3f} min {a.min():.3f} | others p99 {np.quantile(b, .99):.3f} max {b.max():.3f} | AUC {auc:.3f}")

print("== policies: old6 (development), other training clips, held-out")
print(f"  {'policy':12} | old6 rate, yaw err all / fast frames, landmark p95 px | other training rate, yaw err | held-out rate, yaw err, pitch err, landmark p95 px")
for k in [k for k in D["old6"] if "," in k]:
    o = D["old6"][k]
    f = o[:, FAST["old6"]]
    A = np.concatenate([D[c][k].reshape(-1, 9) for c in TR if c != "old6"])
    B = np.concatenate([D[c][k].reshape(-1, 9) for c in TE])
    print(f"  {k:12} | {o[..., 0].mean() * 100:5.1f} % {o[..., 1].mean():5.2f} / {f[..., 1].mean():5.2f}  {o[..., 3].mean():6.2f}"
          f" | {A[:, 0].mean() * 100:5.1f} % {A[:, 1].mean():.2f}"
          f" | {B[:, 0].mean() * 100:5.1f} % {B[:, 1].mean():.2f} {B[:, 2].mean():.2f} {B[:, 3].mean():.2f}")
