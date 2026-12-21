"""cc-011: head rotation speed from the decoder's motion vectors (the arrows a codec debug view draws).

Weak perspective: a rigidly moving face has, at image point (x, y) with depth z towards the camera,
  dx = tx + s x - r y + wy z        dy = ty + s y + r x + wx z
so shift, scale, roll r and the two out-of-plane speeds wy (yaw), wx (pitch) come from one robust
least-squares fit per frame. Depth: a mean 3-D shape learned from the 12 training clips (known pose), posed
onto Myth's landmarks at each inference. No tuned constants. Between inferences no landmark is computed.
  arrows   fit on the decoder vectors at 468 landmarks
  lk32     the same fit on 32 LK patches (rigid landmarks) started at the codec's head motion
  true     the same model posed onto MediaPipe's true landmarks each frame (ceiling)
usage: rotation.py model OUT.npy POSE_DIR NAME=DUMP_DIR ...   (training clips)
       rotation.py run MODEL.npy CLIP.mp4 DUMP_DIR OUT.npz
       rotation.py score NPZ_DIR POSE_DIR                      (aggregates only)
Model and npz are face-derived: keep them local."""
import os
import sys

import numpy as np

TE = ["56", "58", "59", "60", "61", "64"]
TR = [f"old{k}" for k in range(8)] + ["52", "53", "54", "55"]
NP = 468


def learn(out, poses, pairs):
    pts, rot = [], []
    for a in pairs:
        n, d = a.split("=")
        p = np.fromfile(f"{d}/landmarks_mediapipe.f32", dtype="<f4").reshape(-1, 478, 2)[::4, :NP].astype(float)
        R = np.load(f"{poses}/{n}.npy")[::4, :3, :3]
        R = R / np.linalg.norm(R, axis=1, keepdims=True)
        ok = np.isfinite(R).all((1, 2)) & np.isfinite(p).all((1, 2))
        pts.append(p[ok])
        rot.append(R[ok])
    p, R = np.concatenate(pts), np.concatenate(rot)
    p = p - p.mean(1, keepdims=True)
    M = np.stack([R[:, 0], -R[:, 1]], 1)  # image x right, y down
    s = p.std((1, 2))
    A = M.reshape(-1, 3)
    for _ in range(20):
        q = (p / s[:, None, None]).transpose(0, 2, 1).reshape(-1, NP)
        P = np.linalg.lstsq(A, q, rcond=None)[0].T
        P -= P.mean(0)
        f = np.einsum("nij,kj->nki", M, P)
        s = (p * f).sum((1, 2)) / (f * f).sum((1, 2))
    print(f"frames {len(p)}, residual rms / face std {np.sqrt(((p - s[:, None, None] * f) ** 2).mean()) / p.std():.4f}")
    np.save(out, P)


def pose(P, q):
    """Model posed onto 2-D landmarks: (yaw deg, pitch deg, centre, depth per landmark in pixels)."""
    c = q.mean(0)
    m = np.linalg.lstsq(P, q - c, rcond=None)[0].T  # 2x3
    s = np.linalg.norm(m, axis=1).mean()
    U, _, Vt = np.linalg.svd(m, full_matrices=False)
    r = U @ Vt
    fwd = -np.cross(r[0], r[1])
    return np.degrees(np.arctan2(r[0, 2], fwd[2])), np.degrees(np.arcsin(np.clip(-r[1, 2], -1, 1))), c, s * (P @ fwd)


def fit(d, z, v):
    """Robust [tx ty s r wy wx] from points d (centred), depth z, velocity v."""
    ok = np.isfinite(v).all(1)
    if ok.sum() < 12:
        return None
    d, z, v = d[ok], z[ok], v[ok]
    o, e = np.zeros(len(d)), np.ones(len(d))
    A = np.r_[np.c_[e, o, d[:, 0], -d[:, 1], z, o], np.c_[o, e, d[:, 1], d[:, 0], o, z]]
    b, w = np.r_[v[:, 0], v[:, 1]], np.ones(2 * len(d))
    for _ in range(6):
        t = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
        r = (b - A @ t).reshape(2, -1)
        w = np.tile(np.sqrt(1 / np.maximum(np.hypot(*r) / 0.25, 1.0)), 2)
    return t


def run(model, out):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cc-009-expression-trigger"))
    from localmotion import G, g, x
    P = np.load(model)
    true = [pose(P, g.mp[i, :NP])[:2] for i in range(g.N)]
    rows = []
    for o in (0, 2, 4, 6):
        S = None
        for i in range(g.N):
            if S is None or i % 8 == o:
                ref = i
                yaw, pitch, _, z = pose(P, g.myth[i, :NP])
                S = {k: [g.myth[i, :NP].copy(), z.copy(), np.zeros(2)] for k in ("arrows", "lk32")}
            for k, st in S.items():
                w = np.zeros(2)
                if i > ref:
                    p, z, a = st
                    vx, vy, ok = g.sample(g.maps[i], p)
                    v = np.stack([vx, vy], 1)
                    v[~ok] = np.nan
                    if k == "lk32":
                        h = x.head_velocity(p[x.RIGID], v[x.RIGID])
                        h = h[0] if h else (lambda q: np.zeros(2))
                        v = np.full_like(v, np.nan)
                        for j in x.RIGID:
                            u = g.lk_patch(G[i - 1], G[i], *p[j], h(p[j]))
                            if u is not None and np.hypot(*(u - h(p[j]))) < 25:
                                v[j] = u
                    c = p.mean(0)
                    d = p - c
                    t = fit(d, z, v)
                    if t is not None:
                        w = np.array([t[4], -t[5]])  # yaw and pitch speed, rad per frame
                        st[0] = p + np.c_[t[0] + t[2] * d[:, 0] - t[3] * d[:, 1] + t[4] * z,
                                          t[1] + t[2] * d[:, 1] + t[3] * d[:, 0] + t[5] * z]
                        st[1] = z * (1 + t[2]) - t[4] * d[:, 0] - t[5] * d[:, 1]
                        st[2] = a + w
                S[k] = [*st[:3], w]
            rows.append(np.r_[ref, i, yaw, pitch, true[ref], true[i], *(np.degrees(np.r_[S[k][2], S[k][3]]) for k in S)])
            S = {k: st[:3] for k, st in S.items()}
    np.savez(out, rows=np.array(rows))


def score(npz, poses):
    def load(c):
        r = np.load(f"{npz}/{c}.npz")["rows"]
        f = np.load(f"{poses}/{c}.npy")[:, :3, 2]
        f = f / np.linalg.norm(f, axis=1, keepdims=True)
        T = np.degrees(np.c_[np.arctan2(f[:, 0], f[:, 2]), np.arcsin(f[:, 1])])
        ref, i = r[:, 0].astype(int), r[:, 1].astype(int)
        fast = np.r_[0, np.abs(np.diff(T, axis=0)).max(1) > 5].cumsum()  # real head shake, > 120 deg/s
        k = i > ref
        cut = (fast[i] != fast[ref])[k]
        prev = np.maximum(i - 1, 0)
        return dict(cut=cut, d=(T[i] - T[ref])[k], v=(T[i] - T[prev])[k],
                    est={"hold": 0 * r[k, 0:2], "arrows": r[k, 8:10], "lk32": r[k, 12:14], "true": (r[:, 6:8] - r[:, 4:6])[k]},
                    spd={"arrows": r[k, 10:12], "lk32": r[k, 14:16]})
    D = {c: load(c) for c in TR + TE}
    for name, cs in (("training", TR), ("held-out", TE)):
        cat = lambda f: np.concatenate([f(D[c])[~D[c]["cut"]] for c in cs])
        d, v = cat(lambda q: q["d"]), cat(lambda q: q["v"])
        print(f"== {name}: change since the last inference, 1-7 frames (n={len(d)}; {sum(D[c]['cut'].sum() for c in cs)} spans with > 5 deg in one frame reported below)")
        for ax, lab in ((0, "yaw"), (1, "pitch")):
            m = np.abs(d[:, ax]) > 3
            for k in ("hold", "arrows", "lk32", "true"):
                e = np.abs(cat(lambda q: q["est"][k])[:, ax] - d[:, ax])
                s = f" | speed r {np.corrcoef(cat(lambda q: q['spd'][k])[:, ax], v[:, ax])[0, 1]:.2f}" if k in ("arrows", "lk32") else ""
                print(f"  {lab:5} {k:7} error deg mean {e.mean():.2f} p95 {np.quantile(e, .95):.2f} | moved > 3 deg (n={m.sum()}) {e[m].mean():.2f}{s}")

    q = D["old6"]
    c = q["cut"]
    print(f"== fast head shake, > 5 deg in one frame (n={c.sum()}, all from {[n for n in D if D[n]['cut'].any()]})")
    for ax, lab in ((0, "yaw"), (1, "pitch")):
        print(f"  {lab:5} error deg mean: " + " | ".join(f"{k} {np.abs(q['est'][k][c, ax] - q['d'][c, ax]).mean():.1f}" for k in q["est"]))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "model":
        learn(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif mode == "score":
        score(*sys.argv[2:4])
    else:
        model, out = sys.argv[2], sys.argv[5]
        sys.argv = [sys.argv[0], *sys.argv[3:5]]  # the shared reader takes CLIP and DUMP_DIR
        np.seterr(all="ignore")
        run(model, out)
