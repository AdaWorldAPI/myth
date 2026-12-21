"""NSA-01 scratch (EXO-631): carry already-identified landmarks to their new screen positions with
H.264 decoder motion vectors between inferences (no anatomy, no dense flow). Fixed inference stride R:
at inferred frames take Myth's landmarks; in between, move each landmark by the per-frame velocity
of the MV block that contains it (a block-index lookup, not a flow field). Scored against MediaPipe
landmarks (screen px) on every frame.

Per-frame velocity from reference semantics established in fc91f32f (B-pyramid):
  P: forward ref = previous anchor (d = i - a).  B2: refs a / b.  B1: a / mid.  B3: mid / b.
  forward block:  displacement ref->current = -m/scale, velocity = that / d_fwd
  backward block: displacement future->current = -m/scale; content moves current->future by its
                  negative, so velocity = -(displacement) / d_bwd
  Both available -> mean. None (intra / I frame / uncovered) -> missing evidence.
Transport modes: hold | mv (missing -> 0, counted) | mv+pred (missing -> landmark's previous velocity).

usage: python -I mvtransport.py CLIP.mp4 LM_MYTH.f32 LM_MEDIAPIPE.f32"""
import sys
import time

import av
import numpy as np

clip, myth_path, mp_path = sys.argv[1:4]
with av.open(clip) as _c:
    W, H = _c.streams.video[0].width, _c.streams.video[0].height
myth = np.fromfile(myth_path, dtype="<f4").reshape(-1, 478, 2).astype(np.float64)
mp = np.fromfile(mp_path, dtype="<f4").reshape(-1, 478, 2).astype(np.float64)
N = mp.shape[0]
PT = {1: "I", 2: "P", 3: "B"}
MVT = av.sidedata.sidedata.Type.MOTION_VECTORS

# ---- pass 1: frame types (cheap, streaming) ----
c = av.open(clip)
types = [PT.get(int(f.pict_type), "?") for f in c.decode(c.streams.video[0])][:N]
c.close()
anchors = np.array([i for i, t in enumerate(types) if t in ("I", "P")])


def refs(i):
    a = anchors[anchors < i]
    b = anchors[anchors > i]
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


# ---- pass 2: per-frame velocity lookup at arbitrary points, streaming ----
UW, UH = W // 4, (H + 3) // 4


def velocity_maps():
    """Yield per frame (vx_map, vy_map, valid_map) on the 4x4-px unit grid (block-index raster)."""
    c = av.open(clip)
    s = c.streams.video[0]
    s.codec_context.options = {"flags2": "+export_mvs"}
    for i, fr in enumerate(c.decode(s)):
        if i >= N:
            break
        sx = np.zeros((UH, UW))
        sy = np.zeros((UH, UW))
        n = np.zeros((UH, UW))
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
            uxs = ux0[rep] + off % (bw[rep] // 4)
            uys = uy0[rep] + off // (bw[rep] // 4)
            keep = ok[rep] & (uxs >= 0) & (uxs < UW) & (uys >= 0) & (uys < UH)
            np.add.at(sx, (uys[keep], uxs[keep]), vx[rep][keep])
            np.add.at(sy, (uys[keep], uxs[keep]), vy[rep][keep])
            np.add.at(n, (uys[keep], uxs[keep]), 1)
        valid = n > 0
        yield sx / np.maximum(n, 1), sy / np.maximum(n, 1), valid
    c.close()


def sample(maps, pts):
    vxm, vym, val = maps
    ux = np.clip((pts[:, 0] // 4).astype(int), 0, UW - 1)
    uy = np.clip((pts[:, 1] // 4).astype(int), 0, UH - 1)
    return vxm[uy, ux], vym[uy, ux], val[uy, ux]


t0 = time.perf_counter_ns()
maps = list(velocity_maps())  # per-frame maps are 3 x 176 x 320 floats (~1.3 MB); kept for the 3 strides x 3 modes
t_maps = time.perf_counter_ns() - t0
print(f"== {clip.split('/')[-1][:8]} | frames {N} | MV velocity lookup build {t_maps / N:.0f} ns/frame (incl. decode)")
KNN = 16
for R in (2, 4, 8):
    for mode in ("hold", "mv", "mv+pred", "mv+median"):
        errs, missing, looked = [], 0, 0
        pos = None
        vel = np.zeros((478, 2))
        nbr = None
        for i in range(N):
            if i % R == 0:
                pos = myth[i].copy()
                vel[:] = 0
                # Screen-space neighbourhood of each landmark at the inferred frame (no anatomy).
                d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
                nbr = np.argsort(d2, axis=1)[:, :KNN]
            elif mode == "mv+median":
                vx, vy, ok = sample(maps[i], pos)
                looked += len(ok)
                missing += int((~ok).sum())
                v = np.stack([vx, vy], axis=1)
                v[~ok] = np.nan
                # Robust transport: median velocity over the landmark's K nearest neighbours that have evidence.
                med = np.nanmedian(v[nbr], axis=1)
                med = np.where(np.isnan(med), 0.0, med)
                pos = pos + med
            elif mode != "hold":
                # The landmark moves from frame i-1 to i by frame i's velocity (content into frame i).
                vx, vy, ok = sample(maps[i], pos)
                looked += len(ok)
                missing += int((~ok).sum())
                v = np.stack([vx, vy], axis=1)
                if mode == "mv+pred":
                    v[~ok] = vel[~ok]
                else:
                    v[~ok] = 0.0
                vel = np.where(ok[:, None], v, vel)
                pos = pos + v
            errs.append(np.hypot(*(pos - mp[i]).T))
        e = np.concatenate(errs)
        print(f"   R={R} {mode:7} | landmark error vs MediaPipe: median {np.median(e):.2f} p95 {np.quantile(e, .95):.2f} max {e.max():.2f} px"
              + (f" | missing MV evidence at {missing / max(looked, 1) * 100:.1f}% of landmark lookups" if mode != "hold" else ""))
