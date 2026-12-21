"""cc-010: head turn from grid distances, eye turn from the iris crosshair (landmark geometry only).

Grids: "corners" = outer eye corners over nose-bridge length; "thirds" = the four rule-of-thirds
intersections of the face box at the reference frame, attached to the surface (mean displacement of the 8
nearest landmarks). Horizontal over vertical distance removes zoom.
Crosshair: iris centre between the eye corners, -1..1, both eyes averaged.
References (not independent of each other, all MediaPipe): pose matrix, eyeLook blendshapes.
usage: python -I crosshair.py CLIP_LIST POSE_DIR   (list lines: name clip dump_dir). Aggregates only."""
import sys

import numpy as np

clips = {x.split()[0]: x.split()[2] for x in open(sys.argv[1])}
TE = ["56", "58", "59", "60", "61", "64"]
TR = [c for c in clips if c not in TE]


def load(c):
    d = clips[c]
    p = np.fromfile(d + "/landmarks_mediapipe.f32", "<f4").reshape(-1, 478, 2).astype(float)
    b = np.fromfile(d + "/needles_mediapipe.u8", np.uint8).reshape(-1, 52) / 255
    f = np.load(f"{sys.argv[2]}/{c}.npy")[:, :3, 2]
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    e = p[:, 263] - p[:, 33]
    w = np.hypot(*e.T)
    x = e / w[:, None]
    up = np.stack([x[:, 1], -x[:, 0]], 1)
    mid = (p[:, 263] + p[:, 33]) / 2

    def iris(ic, a, z):
        half = np.abs(((p[:, z] - p[:, a]) * x).sum(1)) / 2
        return ((p[:, ic] - (p[:, a] + p[:, z]) / 2) * x).sum(1) / half

    return dict(p=p, x=x, up=up, w=w, yaw=np.degrees(np.arctan2(f[:, 0], f[:, 2])),
                pitch=np.degrees(np.arcsin(np.clip(f[:, 1], -1, 1))),
                ratio=w / np.abs(((p[:, 2] - p[:, 168]) * up).sum(1)),
                nose=((p[:, 4] - mid) * x).sum(1) / w,
                t=(iris(468, 33, 133) + iris(473, 362, 263)) / 2,
                H=((b[:, 15] + b[:, 14]) - (b[:, 13] + b[:, 16])) / 2,  # out-left + in-right - in-left - out-right
                blink=np.maximum(b[:, 9], b[:, 10]))


D = {c: load(c) for c in clips}


def cat(cs, k):
    return np.concatenate([D[c][k] for c in cs])


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


sg = np.sign(corr(cat(TR, "yaw"), cat(TR, "nose")))
for c in D:
    D[c]["yaw"] = sg * D[c]["yaw"]
    D[c]["cos"] = np.cos(np.radians(D[c]["yaw"]))


def thirds(c, j, i):
    """Horizontal / vertical spacing of the thirds points at frame i relative to frame j."""
    d = D[c]
    ax = np.stack([d["x"][j], -d["up"][j]], 1)
    q = d["p"][j, :468] @ ax
    lo, hi = q.min(0), q.max(0)
    g = [lo + (hi - lo) * [a, b] for b in (1 / 3, 2 / 3) for a in (1 / 3, 2 / 3)]
    near = [np.argsort(((q - s) ** 2).sum(1))[:8] for s in g]
    now = [s + ((d["p"][i, n] - d["p"][j, n]) @ ax).mean(0) for s, n in zip(g, near)]

    def span(z):
        return (np.hypot(*(z[1] - z[0])) + np.hypot(*(z[3] - z[2])),
                np.hypot(*(z[2] - z[0])) + np.hypot(*(z[3] - z[1])))
    (w0, h0), (w1, h1) = span(g), span(now)
    return w1 / w0, h1 / h0


print("yaw range per held-out clip (deg):", {c: (int(D[c]["yaw"].min()), int(D[c]["yaw"].max())) for c in TE})
A = np.c_[np.ones(len(cat(TR, "yaw"))), np.tan(np.radians(cat(TR, "yaw")))]
n0, k = np.linalg.lstsq(A, cat(TR, "nose"), rcond=None)[0]
print(f"nose offset = {n0:.3f} + {k:.3f} tan(yaw), fitted on {len(TR)} training clips")


def within(a, b):
    return np.mean([corr(D[c][a], D[c][b]) for c in TE])


print("held-out, mean within-clip correlation:")
print(f"  corner distance vs cos(yaw) {within('w', 'cos'):+.2f} | zoom-free ratio vs cos(yaw) {within('ratio', 'cos'):+.2f}"
      f" | nose offset vs yaw {within('nose', 'yaw'):+.2f}")
print(f"  crosshair vs gaze {within('t', 'H'):+.2f} | crosshair vs head yaw {within('t', 'yaw'):+.2f}"
      f" | gaze vs head yaw {within('H', 'yaw'):+.2f}")


def nose_yaw(n):
    return np.degrees(np.arctan((n - n0) / k))


for name, cs in (("training", TR), ("held-out", TE)):
    E = {a: [] for a in ("hold", "corner distance", "thirds distance", "nose offset")}
    turned = []
    for c in cs:
        d = D[c]
        for lag in (2, 4, 7):
            for i in range(lag, len(d["yaw"])):
                j = i - lag
                y0, y = d["yaw"][j], d["yaw"][i]
                sign = np.sign(y0) if abs(y0) > 1 else np.sign(d["nose"][i] - n0)
                tw, th = thirds(c, j, i)
                for a, rho in (("corner distance", d["ratio"][i] / d["ratio"][j]), ("thirds distance", tw / th)):
                    E[a].append(sign * np.degrees(np.arccos(np.clip(np.cos(np.radians(y0)) * rho, -1, 1))) - y)
                E["hold"].append(y0 - y)
                E["nose offset"].append(y0 + nose_yaw(d["nose"][i]) - nose_yaw(d["nose"][j]) - y)
                turned.append(abs(y - y0) > 5)
    turned = np.array(turned)
    print(f"{name}: yaw error (deg) 2, 4, 7 frames after a known pose | all | turned > 5 deg (n={turned.sum()})")
    for a, e in E.items():
        e = np.abs(e)
        print(f"  {a:16} mean {e.mean():5.2f} p95 {np.quantile(e, .95):5.2f} | mean {e[turned].mean():5.2f} p95 {np.quantile(e[turned], .95):5.2f}")


def change(cs, f):
    return np.concatenate([f(D[c])[6:] - f(D[c])[:-6] for c in cs])


def open_eyes(cs):
    return np.concatenate([np.maximum(D[c]["blink"][6:], D[c]["blink"][:-6]) < .4 for c in cs])


def pr(p, t):
    return f"precision {(p & t).sum() / max(p.sum(), 1) * 100:3.0f} % recall {(p & t).sum() / max(t.sum(), 1) * 100:3.0f} % (n={t.sum()})"


m = open_eyes(TR)
T, q = np.abs(change(TR, lambda d: d["H"]))[m] > .2, np.abs(change(TR, lambda d: d["t"]))[m]
best = max(np.linspace(.02, .4, 39), key=lambda z: 2 * ((q > z) & T).sum() / ((q > z).sum() + T.sum()))
m = open_eyes(TE)
eye, turn = (np.abs(change(TE, lambda d: d["H"])) > .2)[m], (np.abs(change(TE, lambda d: d["yaw"])) > 5)[m]
pe, ph = (np.abs(change(TE, lambda d: d["t"])) > best)[m], (np.abs(change(TE, lambda d: nose_yaw(d["nose"]))) > 5)[m]
print(f"separation on held-out clips, change over 6 frames, eyes open, crosshair threshold {best:.2f} from training")
print("  eyes moved ", pr(pe, eye))
print("  head turned", pr(ph, turn))
print("  only eyes  ", pr(pe & ~ph, eye & ~turn))
print("  only head  ", pr(ph & ~pe, turn & ~eye))

# ---- supplement: all 18 clips, constants fitted without the clip under test ----
E, Y0, SEP = {a: [] for a in ("hold", "corner distance", "nose offset")}, [], []
for c in clips:
    o = [z for z in clips if z != c]
    B = np.c_[np.ones(len(cat(o, "yaw"))), np.tan(np.radians(cat(o, "yaw")))]
    n0, k = np.linalg.lstsq(B, cat(o, "nose"), rcond=None)[0]
    d, i = D[c], np.arange(4, len(D[c]["yaw"]))
    j, y0, y = i - 4, d["yaw"][i - 4], d["yaw"][i]
    E["hold"].append(y0 - y)
    E["corner distance"].append(np.sign(y0) * np.degrees(np.arccos(np.clip(np.cos(np.radians(y0)) * d["ratio"][i] / d["ratio"][j], -1, 1))) - y)
    E["nose offset"].append(y0 + nose_yaw(d["nose"][i]) - nose_yaw(d["nose"][j]) - y)
    Y0.append(np.abs(y0))
    f = lambda q: q[6:] - q[:-6]
    SEP.append(np.c_[np.abs(f(d["H"])), np.abs(f(d["yaw"])), np.abs(f(d["t"])), np.abs(f(nose_yaw(d["nose"]))),
                     np.maximum(d["blink"][6:], d["blink"][:-6]), np.arccos(np.clip(1 - np.abs(f(d["ratio"])) / d["ratio"][:-6], -1, 1)) * 57.3])
Y0 = np.concatenate(Y0)
print("supplement, 18 clips, leave-one-clip-out: yaw error (deg) after 4 frames by starting yaw")
for a, b in ((0, 5), (5, 15), (15, 30), (30, 90)):
    s = (Y0 >= a) & (Y0 < b)
    print(f"  |yaw| {a:2}-{b:2} (n={s.sum():4}): " + " | ".join(f"{q} mean {np.abs(np.concatenate(e))[s].mean():5.2f}" for q, e in E.items()))
Z = np.concatenate(SEP)
Z = Z[Z[:, 4] < .4]
cl = {"eyes only": (Z[:, 0] > .3) & (Z[:, 1] < 3), "head only": (Z[:, 0] < .1) & (Z[:, 1] > 8),
      "both": (Z[:, 0] > .3) & (Z[:, 1] > 8), "neither": (Z[:, 0] < .1) & (Z[:, 1] < 3)}
print(f"clear cases over 6 frames; crosshair > {best:.2f} means eyes, nose-offset yaw > 5 deg means head")
for a, s in cl.items():
    e, h = Z[s, 2] > best, Z[s, 3] > 5
    print(f"  {a:10} n={s.sum():4} -> eyes only {(e & ~h).mean() * 100:3.0f} % | head only {(h & ~e).mean() * 100:3.0f} % | both {(e & h).mean() * 100:3.0f} % | neither {(~e & ~h).mean() * 100:3.0f} %")
