"""Score cc-011: gaze and head yaw carried since the last inference. Constants (yaw per nose offset, gaze per
crosshair) and the variant come from the 12 training clips only.
"arrows+lk" takes the head from rotation.py's vector fit and the crosshair from lk. Spans that contain a
frame with more than 5 degrees of yaw (a real head shake, one training clip) are left out here;
rotation.py score reports them separately.
usage: python -I score.py NPZ_DIR POSE_DIR ROTATION_NPZ_DIR   (aggregates only)"""
import sys

import numpy as np

TE = ["56", "58", "59", "60", "61", "64"]
TR = [f"old{k}" for k in range(8)] + ["52", "53", "54", "55"]
V = ("hold", "mv", "lk", "rigid", "search", "arrows+lk", "true landmarks")


def load(c):
    z = np.load(f"{sys.argv[1]}/{c}.npz")
    r, b = z["rows"], z["mp"]
    f = np.load(f"{sys.argv[2]}/{c}.npy")[:, :3, 2]
    yaw = np.degrees(np.arctan2(f[:, 0], f[:, 2]))
    H = ((b[:, 15] + b[:, 14]) - (b[:, 13] + b[:, 16])) / 2
    ref, i = r[:, 1].astype(int), r[:, 2].astype(int)
    jump = np.r_[0, np.abs(np.diff(yaw)) > 5].cumsum()
    k = (i > ref) & (jump[i] == jump[ref])
    q = np.load(f"{sys.argv[3]}/{c}.npz")["rows"]
    assert (q[:, 0] == ref).all() and (q[:, 1] == i).all()
    s = {"hold": r[:, 3:5], "true landmarks": r[:, 5:7], **{v: r[:, 7 + 2 * n:9 + 2 * n] for n, v in enumerate(V[1:5])}}
    blink = np.maximum(b[:, 9], b[:, 10])
    return dict(age=(i - ref)[k], yaw=yaw[i[k]], yaw0=yaw[ref[k]], H=H[i[k]], H0=H[ref[k]],
                turn=q[k, 8], open=np.maximum(blink[i[k]], blink[ref[k]]) < .4, s0=r[k, 3:5], s={v: q[k] for v, q in s.items()} | {"arrows+lk": s["lk"][k]})


D = {c: load(c) for c in TR + TE}


def cat(cs, f):
    return np.concatenate([f(D[c]) for c in cs])


n, y = cat(TR, lambda d: d["s"]["true landmarks"][:, 1]), cat(TR, lambda d: d["yaw"])
sg = np.sign(np.corrcoef(n, y)[0, 1])
for d in D.values():
    d["yaw"], d["yaw0"] = sg * d["yaw"], sg * d["yaw0"]
    d["turn"] = sg * d["turn"]
y = sg * y
n0, k = np.linalg.lstsq(np.c_[np.ones(len(y)), np.tan(np.radians(y))], n, rcond=None)[0]
op = cat(TR, lambda d: d["open"])
dt = cat(TR, lambda d: d["s"]["true landmarks"][:, 0] - d["s0"][:, 0])[op]
slope = (dt @ cat(TR, lambda d: d["H"] - d["H0"])[op]) / (dt @ dt)
print(f"constants from training: yaw = atan((nose - {n0:.3f}) / {k:.3f}); gaze change = {slope:.2f} * crosshair change")


def yaw_of(q):
    return np.degrees(np.arctan((q - n0) / k))


def est(d, v):
    if v == "arrows+lk":
        return d["yaw0"] + d["turn"], d["H0"] + slope * (d["s"][v][:, 0] - d["s0"][:, 0])
    return d["yaw0"] + yaw_of(d["s"][v][:, 1]) - yaw_of(d["s0"][:, 1]), d["H0"] + slope * (d["s"][v][:, 0] - d["s0"][:, 0])


for name, cs in (("training", TR), ("held-out", TE)):
    turned = cat(cs, lambda d: np.abs(d["yaw"] - d["yaw0"]) > 5)
    looked = cat(cs, lambda d: (np.abs(d["H"] - d["H0"]) > .2) & d["open"])
    ok = cat(cs, lambda d: d["open"])
    print(f"== {name}: 1-7 frames after an inference (n={len(turned)}, head turned > 5 deg {turned.sum()}, gaze moved > 0.2 {looked.sum()})")
    for v in V:
        a = np.abs(cat(cs, lambda d: est(d, v)[0] - d["yaw"]))
        h = np.abs(cat(cs, lambda d: est(d, v)[1] - d["H"]))
        print(f"  {v:15} yaw deg mean {a.mean():5.2f} p95 {np.quantile(a, .95):5.2f} turned {a[turned].mean():5.2f}"
              f" | gaze mean {h[ok].mean():.3f} p95 {np.quantile(h[ok], .95):.3f} moved {h[looked].mean():.3f}")
print("== clear cases since the last inference, eyes open, all 18 clips: share named correctly")
print("   (eyes: |gaze change| > 0.3 / < 0.1; head: |yaw change| > 8 / < 3 deg; decision at 0.15 gaze and 5 deg)")
for v in V[1:]:
    out = []
    for lab, e, h in (("eyes only", 1, 0), ("head only", 0, 1), ("both", 1, 1), ("neither", 0, 0)):
        def f(d):
            dh, dy = np.abs(d["H"] - d["H0"]), np.abs(d["yaw"] - d["yaw0"])
            m = d["open"] & ((dh > .3) if e else (dh < .1)) & ((dy > 8) if h else (dy < 3))
            q = est(d, v)
            return np.c_[(np.abs(q[1] - d["H0"]) > .15) == bool(e), (np.abs(q[0] - d["yaw0"]) > 5) == bool(h)].all(1)[m]
        r = cat(TR + TE, f)
        out.append(f"{lab} {r.mean() * 100:3.0f} % (n={len(r)})")
    print(f"  {v:15} " + " | ".join(out))
