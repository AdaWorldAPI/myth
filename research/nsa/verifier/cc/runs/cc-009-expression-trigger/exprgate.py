"""cc-009: expression trigger from decoder motion vectors, no extra inference.

Per group (brow, upper lid, mouth corner; left and right) the median MV velocity minus the head motion
(robust affine fitted on rigid landmarks) is accumulated since the last inference, in the face frame
(up, outward), in units of the outer-eye distance.
  one-sided signal  D = max over pairs |r_left - r_right|
  symmetric signal  M = max over pairs |r_left + r_right| / 2
  normalized signal ("norm") max(D, M) / (0.01 + G), G = accumulated median residual of the head fit on the
  rigid landmarks (same units): where the global model explains the rigid points badly, the local signal
  counts less. "norm" also re-derives scale and roll from the transported eye corners every frame.
Policies: re-infer after RMAX = 8 frames, or when D > theta ("one"), or max(D, M) > theta ("both"),
optionally also when the cc-005 gate fires ("+gate", k = 2).
theta is chosen on the development clips by inference rate only (closest to 25 %), never by recall.
Scores: blinks and one-sided events (cc-005/cc-008 definitions), p95 landmark error, and p95 error of the
reused expression values against MediaPipe over the 52 blendshapes' per-frame maximum.
usage: python -I exprgate.py CLIP.mp4 DUMP_DIR [policy,...|diag]   -> one TSV row per policy"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cc-005-mv-gate-hybrid"))
import mvgate as g  # noqa: E402

PAIR = {  # subject's right, subject's left
    "brow": ([70, 63, 105, 66, 107, 46, 53, 52, 65, 55], [300, 293, 334, 296, 336, 276, 283, 282, 295, 285]),
    "lid": ([161, 160, 159, 158, 157], [388, 387, 386, 385, 384]),
    "mouth": ([61, 146, 185, 40, 91], [291, 375, 409, 270, 321]),
}
RIGID = [6, 168, 197, 195, 5, 4, 10, 151, 9, 8, 21, 54, 103, 67, 109, 338, 297, 332, 284, 251,
         127, 234, 93, 356, 454, 323, 50, 101, 118, 280, 330, 347]
THETA = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12]
THETA_NORM = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2]


def head_velocity(p, v):
    ok = np.isfinite(v).all(1)
    if ok.sum() < 8:
        return None
    p, v = p[ok], v[ok]
    c, s = p.mean(0), max(np.ptp(p, 0).max(), 1.0)
    A = np.c_[np.ones(len(p)), (p - c) / s]
    w = np.ones(len(p))
    for _ in range(6):
        X = np.linalg.lstsq(A * w[:, None], v * w[:, None], rcond=None)[0]
        e = np.hypot(*(v - A @ X).T)
        w = np.sqrt(1 / np.maximum(e / 0.25, 1.0))
    return lambda q: np.r_[1.0, (q - c) / s] @ X, float(np.median(np.hypot(*(v - A @ X).T)))


def face_frame(pos):
    e = pos[263] - pos[33]
    iod = np.hypot(*e)
    x = e / iod
    return np.stack([[x[1], -x[0]], x], 1), iod  # columns: up, towards subject's left


def run(policy, theta=None, R=None):
    gate, mode = policy.endswith("+gate"), policy.replace("+gate", "")
    src, errs, n = np.zeros(g.N, dtype=int), [], 0
    wa, wb = g.Welford(), g.Welford()
    acc, pos, nbr, ref = None, None, None, 0
    for i in range(g.N):
        fire = i == 0
        if not fire:
            vx, vy, ok = g.sample(g.maps[i], pos)
            v = np.stack([vx, vy], 1)
            v[~ok] = np.nan
            nv = v[nbr]
            med = np.nanmedian(nv, 1)
            if mode == "stride":
                fire = i % R == 0
            else:
                fire = i - ref >= g.RMAX
                if gate:
                    miss = float((~ok).mean())
                    mad = np.nanmedian(np.abs(nv - med[:, None]).sum(-1), 1)
                    disp = float(np.nanmedian(mad)) if np.isfinite(mad).any() else 0.0
                    fire |= bool(wa.exceeds(miss, 2) or wb.exceeds(disp, 2))
                    wa.add(miss)
                    wb.add(disp)
                if mode != "none":
                    fit = head_velocity(pos[RIGID], v[RIGID])
                    if fit is not None:
                        head, noise = fit
                        if mode == "norm":
                            frame, iod = face_frame(pos)
                            rigid += noise / iod
                        for k, sides in enumerate(PAIR.values()):
                            for m, idx in enumerate(sides):
                                u = v[idx]
                                if np.isfinite(u).all(1).sum() >= 3:
                                    r = (np.nanmedian(u, 0) - head(pos[idx].mean(0))) @ frame / iod
                                    acc[k, m] += r * np.array([1, 1 if m else -1])  # up, outward
                    d = np.hypot(*(acc[:, 1] - acc[:, 0]).T).max()
                    s = np.hypot(*(acc[:, 1] + acc[:, 0]).T).max() / 2
                    sig = d if mode == "one" else max(d, s)
                    if mode == "norm":
                        sig /= 0.01 + rigid
                    fire |= bool(sig > theta)
            if not fire:
                pos = pos + np.where(np.isnan(med), 0.0, med)
        if fire:
            n, ref, pos = n + 1, i, g.myth[i].copy()
            nbr = np.argsort(((pos[:, None] - pos[None]) ** 2).sum(-1), 1)[:, :g.KNN]
            frame, iod = face_frame(pos)
            acc, rigid = np.zeros((3, 2, 2)), 0.0
        src[i] = ref
        errs.append(np.hypot(*(pos - g.mp[i]).T))
    blinks = sum(any(g.blink_my[src[f]] for f in range(a, b + 1)) for a, b in g.events)
    xe = np.abs(g.nd_my[src].astype(int) - g.nd_mp).max(1) / 255
    return n, blinks, g.one_sided(src), np.quantile(np.concatenate(errs), .95), np.quantile(xe, .95), xe.mean()


def score(src):
    blinks = sum(any(g.blink_my[src[f]] for f in range(a, b + 1)) for a, b in g.events)
    xe = np.abs(g.nd_my[src].astype(int) - g.nd_mp).max(1) / 255
    return blinks, g.one_sided(src), float("nan"), np.quantile(xe, .95), xe.mean()


def local_shape(p, q):
    """Local (head motion removed) displacement of the groups from reference p to q, face units."""
    fit = head_velocity(p[RIGID], (q - p)[RIGID])
    frame, iod = face_frame(p)
    r = np.zeros((3, 2, 2))
    for k, sides in enumerate(PAIR.values()):
        for m, idx in enumerate(sides):
            r[k, m] = (np.median((q - p)[idx], 0) - fit[0](p[idx].mean(0))) @ frame / iod * [1, 1 if m else -1]
    return max(np.hypot(*(r[:, 1] - r[:, 0]).T).max(), np.hypot(*(r[:, 1] + r[:, 0]).T).max() / 2)


def bound(kind, theta):
    """Upper bounds. lm: the same signal from MediaPipe's true landmarks. expr: true expression change."""
    src, ref, n = np.zeros(g.N, dtype=int), 0, 1
    for i in range(1, g.N):
        sig = local_shape(g.mp[ref], g.mp[i]) if kind == "lm" else \
            np.abs(g.nd_mp[i].astype(int) - g.nd_mp[ref]).max() / 255
        if i - ref >= g.RMAX or sig > theta:
            ref, n = i, n + 1
        src[i] = ref
    return (n, *score(src))


def diag():
    out = lambda p, t, n, r: print("\t".join(map(str, (p, t, n, g.N, f"{r[0]}/{len(g.events)}", r[1], *(f"{x:.4f}" for x in r[2:])))), flush=True)
    for R in (2, 3, 4, 5, 6, 7, 8):
        for o in range(R):
            src = np.array([0 if i < o else i - (i - o) % R for i in range(g.N)])
            out("stride-all", R, len(set(src)), score(src))
    for k, ts in (("lm", [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.07]), ("expr", [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])):
        for t in ts:
            r = bound(k, t)
            out(k, t, r[0], r[1:])


if __name__ == "__main__":
    if sys.argv[3:] == ["diag"]:
        np.seterr(all="ignore")
        diag()
        sys.exit()
    np.seterr(all="ignore")
    todo = [("stride", None, R) for R in (2, 3, 4, 5, 6, 8)] + [("none+gate", None, None)]
    todo += [(p, t, None) for p in ("one", "both", "both+gate") for t in THETA]
    todo += [(p, t, None) for p in ("norm", "norm+gate") for t in THETA_NORM]
    if len(sys.argv) > 3:  # optional comma list of policies
        todo = [x for x in todo if x[0] in sys.argv[3].split(",")]
    for p, t, R in todo:
        n, b, o, p95, xq, xm = run(p, t, R)
        print("\t".join(map(str, (p, t if t is not None else R or "-", n, g.N, f"{b}/{len(g.events)}", o,
                                  f"{p95:.2f}", f"{xq:.3f}", f"{xm:.4f}"))), flush=True)
