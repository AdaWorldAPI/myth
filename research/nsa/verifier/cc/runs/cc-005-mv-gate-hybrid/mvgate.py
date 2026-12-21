"""NSA-01 scratch (EXO-631), falsifier of 9e3ee8d5: decoder-MV transport (neighbour median) with an
escalation gate, against stride + transport at matched inference rate.

Spec (fixed before the run):
  transport: per landmark, median velocity of its 16 screen-space nearest neighbours with MV evidence
  re-infer when: forced refresh after RMAX = 8 frames; or
    (a) miss = share of landmarks with no MV evidence  > running mean + k*sigma
    (b) disp = median over landmarks of the MAD of their neighbours' velocities > running mean + k*sigma
  running statistics: Welford mean/variance over all frames seen so far, active after 8 observations;
  k in {2, 3}.
Scoring: landmark p95 / max vs MediaPipe; blink events (MediaPipe needles 9/10 >= 128) caught when any
frame in the event reuses an inferred frame where Myth's needles show a blink; inference count.

usage: python -I mvgate.py CLIP.mp4 DUMP_DIR"""
import sys

import av
import numpy as np

clip, dump = sys.argv[1:3]
with av.open(clip) as _c:
    W, H = _c.streams.video[0].width, _c.streams.video[0].height
UW, UH = W // 4, (H + 3) // 4
myth = np.fromfile(f"{dump}/landmarks_myth.f32", dtype="<f4").reshape(-1, 478, 2).astype(np.float64)
mp = np.fromfile(f"{dump}/landmarks_mediapipe.f32", dtype="<f4").reshape(-1, 478, 2).astype(np.float64)
nd_my = np.fromfile(f"{dump}/needles_myth.u8", dtype=np.uint8).reshape(-1, 52)
nd_mp = np.fromfile(f"{dump}/needles_mediapipe.u8", dtype=np.uint8).reshape(-1, 52)
N = mp.shape[0]
PT = {1: "I", 2: "P", 3: "B"}
MVT = av.sidedata.sidedata.Type.MOTION_VECTORS
KNN, RMAX = 16, 8

c = av.open(clip)
types = [PT.get(int(f.pict_type), "?") for f in c.decode(c.streams.video[0])][:N]
c.close()
anchors = np.array([i for i, t in enumerate(types) if t in ("I", "P")])


def refs(i):
    a, b = anchors[anchors < i], anchors[anchors > i]
    a = int(a[-1]) if len(a) else None
    b = int(b[0]) if len(b) else None
    if types[i] == "P":
        return a, None
    if types[i] != "B" or a is None or b is None:
        return None, None
    # Inferred per GOP (the export carries only a direction). The 3-B pyramid applies to anchor
    # gap 4 only. Shorter gaps: keep just the unambiguous directions, never guess a reference.
    gap, pos = b - a, i - a
    if gap == 4:
        mid = a + 2
        return {1: a, 2: a, 3: mid}[pos], {1: mid, 2: b, 3: b}[pos]
    if gap == 2:
        return a, b
    return (a if pos == 1 else None), (b if pos == gap - 1 else None)


def velocity_maps():
    c = av.open(clip)
    s = c.streams.video[0]
    s.codec_context.options = {"flags2": "+export_mvs"}
    for i, fr in enumerate(c.decode(s)):
        if i >= N:
            break
        sx, sy, n = np.zeros((UH, UW)), np.zeros((UH, UW)), np.zeros((UH, UW))
        sd = fr.side_data.get(MVT)
        rf, rb = refs(i)
        if sd is not None and (rf is not None or rb is not None):
            mv = sd.to_ndarray()
            fwd = mv["source"] < 0
            scale = np.maximum(mv["motion_scale"].astype(np.float64), 1.0)
            dx, dy = -mv["motion_x"] / scale, -mv["motion_y"] / scale
            dist = np.where(fwd, (i - rf) if rf is not None else 0, (rb - i) if rb is not None else 0).astype(np.float64)
            ok = dist > 0
            vx = np.where(fwd, dx, -dx) / np.where(ok, dist, 1)
            vy = np.where(fwd, dy, -dy) / np.where(ok, dist, 1)
            bw, bh = mv["w"].astype(np.int64), mv["h"].astype(np.int64)
            cx, cy = mv["dst_x"].astype(np.int64), mv["dst_y"].astype(np.int64)
            ux0, uy0 = (cx - bw // 2) // 4, (cy - bh // 2) // 4
            nu = (bw // 4) * (bh // 4)
            rep = np.repeat(np.arange(len(mv)), nu)
            off = np.arange(nu.sum()) - np.repeat(np.cumsum(nu) - nu, nu)
            uxs, uys = ux0[rep] + off % (bw[rep] // 4), uy0[rep] + off // (bw[rep] // 4)
            keep = ok[rep] & (uxs >= 0) & (uxs < UW) & (uys >= 0) & (uys < UH)
            np.add.at(sx, (uys[keep], uxs[keep]), vx[rep][keep])
            np.add.at(sy, (uys[keep], uxs[keep]), vy[rep][keep])
            np.add.at(n, (uys[keep], uxs[keep]), 1)
        yield sx / np.maximum(n, 1), sy / np.maximum(n, 1), n > 0
    c.close()


maps = list(velocity_maps())


def sample(m, pts):
    ux = np.clip((pts[:, 0] // 4).astype(int), 0, UW - 1)
    uy = np.clip((pts[:, 1] // 4).astype(int), 0, UH - 1)
    return m[0][uy, ux], m[1][uy, ux], m[2][uy, ux]


blink_mp = np.maximum(nd_mp[:, 9], nd_mp[:, 10]) >= 128
blink_my = np.maximum(nd_my[:, 9], nd_my[:, 10]) >= 128
events, s = [], None
for f in range(N):
    if blink_mp[f] and s is None:
        s = f
    elif not blink_mp[f] and s is not None:
        events.append((s, f - 1))
        s = None
if s is not None:
    events.append((s, N - 1))


# One-sided expression events: |left - right| >= 0.2 in MediaPipe's blendshapes. Caught when a reused
# or inferred frame inside the event shows the same side in Myth's needles.
PAIRS = {"browDown": (1, 2), "browOuterUp": (4, 5), "eyeBlink": (9, 10), "mouthSmile": (44, 45)}
EXPR = []


def one_sided(src):
    got = tot = 0
    for l, r in PAIRS.values():
        a = nd_mp[:, l].astype(int) - nd_mp[:, r]
        b = nd_my[:, l].astype(int) - nd_my[:, r]
        for sg in (1, -1):
            on = sg * a >= 51
            edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
            for x, y in zip(edge[::2], edge[1::2]):
                tot += 1
                got += any(sg * b[src[f]] >= 51 for f in range(x, y))
    return f"{got}/{tot}"


class Welford:
    def __init__(self):
        self.n, self.m, self.s = 0, 0.0, 0.0

    def exceeds(self, x, k):
        return self.n >= 8 and x > self.m + k * np.sqrt(self.s / max(self.n - 1, 1))

    def add(self, x):
        self.n += 1
        d = x - self.m
        self.m += d / self.n
        self.s += d * (x - self.m)


def run(policy, k=None, R=None):
    src = np.zeros(N, dtype=int)
    errs, inferred = [], 0
    pos, nbr, ref = None, None, 0
    wa, wb = Welford(), Welford()
    for i in range(N):
        fire = i == 0
        if not fire:
            vx, vy, ok = sample(maps[i], pos)
            v = np.stack([vx, vy], axis=1)
            v[~ok] = np.nan
            nv = v[nbr]
            med = np.nanmedian(nv, axis=1)
            miss = float((~ok).mean())
            with np.errstate(all="ignore"):
                mad = np.nanmedian(np.abs(nv - med[:, None, :]).sum(-1), axis=1)
            disp = float(np.nanmedian(mad)) if np.isfinite(mad).any() else 0.0
            if policy == "stride":
                fire = i % R == 0
            else:
                fire = (i - ref) >= RMAX or wa.exceeds(miss, k) or wb.exceeds(disp, k)
                wa.add(miss)
                wb.add(disp)
            if not fire:
                pos = pos + np.where(np.isnan(med), 0.0, med)
        if fire:
            inferred += 1
            ref = i
            pos = myth[i].copy()
            d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
            nbr = np.argsort(d2, axis=1)[:, :KNN]
        src[i] = ref
        errs.append(np.hypot(*(pos - mp[i]).T))
    e = np.concatenate(errs)
    caught = sum(any(blink_my[src[f]] for f in range(a, b + 1)) for a, b in events)
    EXPR.append(one_sided(src))
    return inferred, float(np.quantile(e, .95)), float(e.max()), caught


def gray_frames():
    """Stream luma frames one at a time (no collection kept)."""
    c = av.open(clip)
    for i, fr in enumerate(c.decode(c.streams.video[0])):
        if i >= N:
            break
        yield fr.to_ndarray(format="gray").astype(np.float64)
    c.close()


P = 15  # patch half-size -> 31 x 31


def lk_patch(prev, cur, x, y, init):
    """Translation LK on a patch around (x, y), pre-shifted by round(init), plus one IT1.
    Returns velocity (prev -> cur) or None (refused: low texture / singular / ill-conditioned)."""
    xi, yi = int(round(x)), int(round(y))
    if xi - P - 2 < 0 or yi - P - 2 < 0 or xi + P + 2 >= W or yi + P + 2 >= H:
        return None
    a = prev[yi - P:yi + P + 1, xi - P:xi + P + 1]
    gy, gx = np.gradient(a)
    A = np.array([[(gx * gx).sum(), (gx * gy).sum()], [(gx * gy).sum(), (gy * gy).sum()]])
    det, tr = np.linalg.det(A), np.trace(A)
    n = a.size
    if tr < 4.0 * n or det <= 0 or 100 * det < tr * tr:  # same fail-closed rules (derivative scale)
        return None
    u = np.array([round(init[0]), round(init[1])], dtype=float)
    for _ in range(2):  # pre-shifted pass, then one IT1
        sx, sy = int(round(u[0])), int(round(u[1]))
        y0, x0 = yi + sy - P, xi + sx - P
        if x0 < 0 or y0 < 0 or x0 + 2 * P + 1 > W or y0 + 2 * P + 1 > H:
            return None
        b = cur[y0:y0 + 2 * P + 1, x0:x0 + 2 * P + 1]
        it = b - a
        rhs = -np.array([(gx * it).sum(), (gy * it).sum()])
        d = np.linalg.solve(A, rhs)
        u = np.array([sx, sy], dtype=float) + d
    return u


def run_hybrid(k=2.0):
    src = np.zeros(N, dtype=int)
    errs, inferred, lk_calls, lk_refused = [], 0, 0, 0
    pos, nbr, ref = None, None, 0
    vel = np.zeros((478, 2))
    wb, wr = Welford(), Welford()
    prev = None
    for i, cur in enumerate(gray_frames()):
        fire = i == 0
        if not fire:
            vx, vy, ok = sample(maps[i], pos)
            v = np.stack([vx, vy], axis=1)
            v[~ok] = np.nan
            nv = v[nbr]
            med = np.nanmedian(nv, axis=1)
            with np.errstate(all="ignore"):
                mad = np.nanmedian(np.abs(nv - med[:, None, :]).sum(-1), axis=1)
            mad = np.where(np.isfinite(mad), mad, np.inf)
            # Per-landmark flag: no evidence in the neighbourhood, or dispersion above floor.
            thr = wb.m + k * np.sqrt(wb.s / max(wb.n - 1, 1)) if wb.n >= 8 else np.inf
            flag = ~np.isfinite(med).all(axis=1) | (mad > thr)
            for x in mad[np.isfinite(mad)]:
                wb.add(float(x)) if wb.n < 5000 else None
            step = np.where(np.isfinite(med), med, 0.0)
            refused = 0
            for j in np.nonzero(flag)[0]:
                lk_calls += 1
                u = lk_patch(prev, cur, pos[j, 0], pos[j, 1], vel[j])
                if u is None:
                    refused += 1
                else:
                    step[j] = u
            rshare = refused / max(len(flag), 1)
            fire = (i - ref) >= RMAX or wr.exceeds(rshare, k)
            wr.add(rshare)
            lk_refused += refused
            if not fire:
                vel = step
                pos = pos + step
        if fire:
            inferred += 1
            ref = i
            pos = myth[i].copy()
            vel[:] = 0
            d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
            nbr = np.argsort(d2, axis=1)[:, :KNN]
        src[i] = ref
        errs.append(np.hypot(*(pos - mp[i]).T))
        prev = cur
    e = np.concatenate(errs)
    caught = sum(any(blink_my[src[f]] for f in range(a, b + 1)) for a, b in events)
    EXPR.append(one_sided(src))
    return inferred, float(np.quantile(e, .95)), float(e.max()), caught, lk_calls, lk_refused


if __name__ == "__main__":
    print(f"== {clip.split('/')[-1][:8]} | {len(events)} MediaPipe blink events")
    n, p95, mx, cb, calls, ref_ = run_hybrid(2.0)
    print(f"   HYBRID (MV default + per-landmark LK fallback, RMAX {RMAX}) | inferred {n:3}/{N} {n / N * 100:3.0f}% | blinks {cb}/{len(events)} | one-sided {EXPR[-1]} | p95 {p95:6.2f} max {mx:7.2f} px | LK patches {calls / N:.1f}/frame, refused {ref_ / max(calls, 1) * 100:.1f}%")
    for R in (2, 3, 4, 6, 8):
        n, p95, mx, cb = run("stride", R=R)
        print(f"   stride R={R} + mv-median transport | inferred {n:3}/{N} {n / N * 100:3.0f}% | blinks {cb}/{len(events)} | one-sided {EXPR[-1]} | p95 {p95:6.2f} max {mx:7.2f} px")
    for k in (2.0, 3.0):
        n, p95, mx, cb = run("gate", k=k)
        print(f"   MV gate k={k:.0f} (RMAX {RMAX}, miss+disp floors) | inferred {n:3}/{N} {n / N * 100:3.0f}% | blinks {cb}/{len(events)} | one-sided {EXPR[-1]} | p95 {p95:6.2f} max {mx:7.2f} px")
