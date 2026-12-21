"""cc-012: re-infer on fast head motion, reading the decoder's vector list as metadata.

No motion map, no pixels, no transported landmarks. Each face point looks up its vector block by address
(8-px cell -> row in the decoder's list, one table per list L0/L1) and gives one equation of the cc-011 model
(shift, scale, roll, yaw, pitch); depth comes from the posed mean shape.
State between inferences: one 3-D similarity (R, s, t). Landmarks are computed from it only when read.
Signals per frame, all from the list:
  turn   head turn in this frame, degrees        acc    head turn since the last inference, degrees
  shift  face shift in this frame, eye distances  miss   share of face points covered by no vector block
  resid  median misfit of the blocks, eye distances
Policy: re-infer after 8 frames, or when the signal exceeds theta.
usage: trigger.py run MODEL.npy POSE.npy CLIP.mp4 DUMP_DIR OUT.npz   (model from cc-011 rotation.py)"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NP, RMAX, CELL = 468, 8, 8
GRID = {"turn": [1, 1.5, 2, 3, 4, 5], "acc": [2, 3, 4, 5, 6, 8], "shift": [.05, .075, .1, .15, .2, .3],
        "miss": [.1, .2, .3, .4, .5, .7], "resid": [.005, .01, .015, .02, .03, .05]}


def blocks(g):
    """Per frame: (cell table [2, h, w] of rows, velocity per row towards this frame), straight from the list."""
    c = g.av.open(g.clip)
    s = c.streams.video[0]
    s.codec_context.options = {"flags2": "+export_mvs"}
    gh, gw = g.H // CELL + 2, g.W // CELL + 2
    out, ns = [], []
    for i, fr in enumerate(c.decode(s)):
        if i >= g.N:
            break
        sd, (rf, rb) = fr.side_data.get(g.MVT), g.refs(i)
        if sd is None or (rf is None and rb is None):
            out.append(None)
            continue
        m = sd.to_ndarray()
        t0 = time.perf_counter_ns()
        past = m["source"] < 0
        # signed frame distance to the reference: past > 0, future < 0, unknown = 0
        dist = np.where(past, i - rf if rf is not None else 0, i - rb if rb is not None else 0)
        k = -1.0 / (np.maximum(m["motion_scale"], 1) * np.where(dist == 0, 1, dist))
        v = np.c_[m["motion_x"] * k, m["motion_y"] * k]
        w, h = m["w"].astype(int), m["h"].astype(int)
        x0, y0 = (m["dst_x"] - w // 2) // CELL, (m["dst_y"] - h // 2) // CELL
        tab = np.full((2, gh, gw), -1, np.int32)
        for a in (0, 1):
            for b in (0, 1):
                z = (dist != 0) & (w > a * CELL) & (h > b * CELL)
                tab[past[z].astype(int), np.clip(y0[z] + b, 0, gh - 1), np.clip(x0[z] + a, 0, gw - 1)] = np.flatnonzero(z)
        ns.append(time.perf_counter_ns() - t0)
        out.append((tab, v))
    c.close()
    return out, float(np.mean(ns))


def solve(d, z, v):
    """Robust [tx ty s r wy wx], by 6x6 normal equations."""
    o, e = np.zeros(len(d)), np.ones(len(d))
    A = np.r_[np.c_[e, o, d[:, 0], -d[:, 1], z, o], np.c_[o, e, d[:, 1], d[:, 0], o, z]]
    b, w = np.r_[v[:, 0], v[:, 1]], np.ones(2 * len(d))
    for _ in range(6):
        AtW = A.T * w
        t = np.linalg.solve(AtW @ A + 1e-6 * np.eye(6), AtW @ b)
        r = np.hypot(*(b - A @ t).reshape(2, -1))
        w = np.tile(1 / np.maximum(r / 0.25, 1.0), 2)
    return t, float(np.median(r))


def step(X, c, bl, iod):
    """X: posed points (x, y, depth) around c. -> motion parameters and signals of this frame."""
    if bl is None:
        return None, dict(turn=0.0, shift=0.0, miss=1.0, resid=0.0)
    tab, v = bl
    p = ((X[:, :2] + c) // CELL).astype(int)
    row = tab[:, np.clip(p[:, 1], 0, tab.shape[1] - 1), np.clip(p[:, 0], 0, tab.shape[2] - 1)]
    miss = float((row < 0).all(0).mean())
    _, j = np.nonzero(row >= 0)
    if len(j) < 24:
        return None, dict(turn=0.0, shift=0.0, miss=miss, resid=0.0)
    t, res = solve(X[j, :2], X[j, 2], v[row[row >= 0]])
    return t, dict(turn=float(np.degrees(np.hypot(t[4], t[5]))), shift=float(np.hypot(t[0], t[1]) / iod), miss=miss, resid=res / iod)


def rot(t):
    """Small rotation (roll, yaw, pitch in image axes) made orthonormal."""
    B = np.array([[1, -t[3], t[4]], [t[3], 1, t[5]], [-t[4], -t[5], 1]])
    U, _, Vt = np.linalg.svd(B)
    return U @ Vt


def main(model, posef, out):
    sys.path[:0] = [os.path.join(HERE, "..", "cc-005-mv-gate-hybrid"), os.path.join(HERE, "..", "cc-011-carried-crosshair")]
    import mvgate as g
    from rotation import pose
    P = np.load(model)
    f = np.load(posef)[:, :3, 2]
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    T = np.degrees(np.c_[np.arctan2(f[:, 0], f[:, 2]), np.arcsin(f[:, 1])])
    BL, table_ns = blocks(g)
    REF = []
    for i in range(g.N):
        c, z = pose(P, g.myth[i, :NP])[2:]
        REF.append((np.c_[g.myth[i, :NP] - c, z], c, np.hypot(*(g.myth[i, 263] - g.myth[i, 33]))))
    clock = [0, 0]

    def go(sig, th, o, R=RMAX):
        """-> per frame: inferred, yaw error, pitch error, p95 landmark error, five signals"""
        rec = np.zeros((g.N, 9))
        for i in range(g.N):
            s = dict(turn=0.0, shift=0.0, miss=0.0, resid=0.0, acc=0.0)
            fire = i == 0 or (i >= o and (i - o) % R == 0 if sig is None else i == o or i - ref >= R)
            if i:
                t0 = time.perf_counter_ns()
                t, q = step(X, c, BL[i], iod)
                if t is not None:
                    c, X, W = c + t[:2], (1 + t[2]) * X @ rot(t).T, W + [np.degrees(t[4]), -np.degrees(t[5])]
                clock[0] += time.perf_counter_ns() - t0
                clock[1] += 1
                s = {**q, "acc": float(np.hypot(*W))}
                fire |= sig is not None and s[sig] > th
            if fire:
                ref, W, (X, c, iod) = i, np.zeros(2), REF[i]
                est = g.myth[i, :NP]
            else:
                est = X[:, :2] + c
            rec[i] = [fire, *np.abs(W - (T[i] - T[ref])), np.quantile(np.hypot(*(est - g.mp[i, :NP]).T), .95),
                      *(s[k] for k in GRID)]
        return rec

    np.seterr(all="ignore")
    res = {f"stride,{R}": np.array([go(None, None, o, R) for o in range(0, R, max(R // 4, 1))]) for R in (1, 2, 3, 4, 5, 6, 8)}
    for k, ts in GRID.items():
        for t in ts:
            res[f"{k},{t}"] = np.array([go(k, t, o) for o in (0, 2, 4, 6)])
    np.savez(out, truth=T, ns=clock[0] / clock[1], table_ns=table_ns, blocks=np.mean([0 if b is None else len(b[1]) for b in BL]), **res)


if __name__ == "__main__":
    model, posef, clip, dump, out = sys.argv[2:7]
    sys.argv = [sys.argv[0], clip, dump]
    main(model, posef, out)
