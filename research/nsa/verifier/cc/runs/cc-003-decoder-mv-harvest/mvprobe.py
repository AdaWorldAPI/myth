"""NSA-01 scratch (EXO-631): harvest H.264 decoder motion vectors (AV_FRAME_DATA_MOTION_VECTORS via
PyAV export_mvs) and test them against MediaPipe landmark motion on the same 10x6 grid used for
Kimi's LK composition. Streaming: one decoded frame at a time; pixels are never kept, only the
per-frame AVMotionVector array (block support, direction, motion_scale) and per-cell aggregates.

Reference semantics, handled explicitly (not assumed):
  * source < 0: block predicted from a PAST reference; source > 0: from a FUTURE reference.
    Backward (future-ref) vectors are never read as forward motion; they are scored separately
    against truth over (future reference -> current), i.e. the displacement the vector encodes.
  * H.264 export does not say WHICH past/future frame. Candidate temporal distances d (and the
    adjacent anchor) are tested against landmark truth over exactly that interval; all hypotheses
    are reported so the choice is evidence, not assumption.
  * Content displacement reference -> current = dst - src = -motion / motion_scale.
  * Missing evidence (intra block, I frame, pixel not covered by any MV) is counted apart from an
    observed zero vector.

usage: python -I mvprobe.py CLIP.mp4 LANDMARKS_MEDIAPIPE.f32 [W H]
Prints aggregates only."""
import sys
import time

import av
import numpy as np

clip, lm_path = sys.argv[1], sys.argv[2]
W, H = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1280, 704)
COLS, ROWS = 10, 6
CW, CH = W // COLS, H // ROWS
lm = np.fromfile(lm_path, dtype="<f4").reshape(-1, 478, 2)
N = lm.shape[0]
PT = {1: "I", 2: "P", 3: "B"}  # AVPictureType
MVT = av.sidedata.sidedata.Type.MOTION_VECTORS


def decode(export: bool, keep_mv: bool = True):
    c = av.open(clip)
    s = c.streams.video[0]
    if export:
        s.codec_context.options = {"flags2": "+export_mvs"}
    for i, fr in enumerate(c.decode(s)):
        mv = None
        if export and keep_mv:
            sd = fr.side_data.get(MVT)
            mv = sd.to_ndarray() if sd is not None else None
        yield i, PT.get(int(fr.pict_type), "?"), mv
    c.close()


# ---- cost: plain decode vs decode with export_mvs (MV array materialized, nothing else) ----
t0 = time.perf_counter_ns()
types = [t for _, t, _ in decode(False)]
t_plain = time.perf_counter_ns() - t0
t0 = time.perf_counter_ns()
for _ in decode(True, keep_mv=True):
    pass
t_export = time.perf_counter_ns() - t0
anchors = np.array([i for i, t in enumerate(types) if t in ("I", "P")])


def prev_anchor(i):
    a = anchors[anchors < i]
    return int(a[-1]) if len(a) else None


def next_anchor(i):
    a = anchors[anchors > i]
    return int(a[0]) if len(a) else None


stats = {}


def score(key, ux, uy, vx, vy):
    """Per-cell vectors (ux, uy) against truth (vx, vy); arrays."""
    d = stats.setdefault(key, {"cos": [], "ratio": [], "epe": [], "n": 0})
    d["n"] += len(ux)
    d["epe"].extend(np.hypot(ux - vx, uy - vy).tolist())
    vn, un = np.hypot(vx, vy), np.hypot(ux, uy)
    m = vn >= 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(un[m] > 0, (ux[m] * vx[m] + uy[m] * vy[m]) / (un[m] * vn[m]), 0.0)
    d["cos"].extend(cos.tolist())
    d["ratio"].extend((un[m] / vn[m]).tolist())


cov = {"fwd": 0, "bwd": 0, "none": 0, "tot": 0}
cell_x0 = (np.arange(COLS * ROWS) % COLS) * CW
cell_y0 = (np.arange(COLS * ROWS) // COLS) * CH
t0 = time.perf_counter_ns()
n_blocks = 0
for i, pt, mv in decode(True):
    if i >= N:
        break
    covered = np.zeros((H // 4, W // 4), dtype=np.uint8)
    if mv is not None and len(mv):
        n_blocks += len(mv)
        fwd = mv["source"] < 0
        scale = np.maximum(mv["motion_scale"].astype(np.float64), 1.0)
        dx = -mv["motion_x"] / scale
        dy = -mv["motion_y"] / scale
        bw, bh = mv["w"].astype(np.int64), mv["h"].astype(np.int64)
        cx, cy = mv["dst_x"].astype(np.int64), mv["dst_y"].astype(np.int64)
        # Coverage raster in 4x4-px units, vectorized: expand each block to its 4x4 units.
        ux0, uy0 = (cx - bw // 2) // 4, (cy - bh // 2) // 4
        nu = (bw // 4) * (bh // 4)
        rep = np.repeat(np.arange(len(mv)), nu)
        off = np.arange(nu.sum()) - np.repeat(np.cumsum(nu) - nu, nu)
        uxs = ux0[rep] + off % (bw[rep] // 4)
        uys = uy0[rep] + off // (bw[rep] // 4)
        ok = (uxs >= 0) & (uxs < W // 4) & (uys >= 0) & (uys < H // 4)
        bit = np.where(fwd[rep], 1, 2).astype(np.uint8)
        np.bitwise_or.at(covered, (uys[ok], uxs[ok]), bit[ok])
        # Per-cell, per-direction area-weighted mean displacement.
        cell = np.minimum(cy // CH, ROWS - 1) * COLS + np.minimum(cx // CW, COLS - 1)
        area = (bw * bh).astype(np.float64)
        for direction, sel in (("fwd", fwd), ("bwd", ~fwd)):
            A = np.bincount(cell[sel], weights=area[sel], minlength=COLS * ROWS)
            SX = np.bincount(cell[sel], weights=(dx * area)[sel], minlength=COLS * ROWS)
            SY = np.bincount(cell[sel], weights=(dy * area)[sel], minlength=COLS * ROWS)
            have = np.nonzero(A > 0)[0]
            if not len(have):
                continue
            ux, uy = SX[have] / A[have], SY[have] / A[have]
            # B-pyramid hypothesis for I/P B1 B2 B3 P (anchors a, b): B2 refs a and b; B1 refs a and B2;
            # B3 refs B2 and b. Scored per B position so the middle B is not blended with outer ones.
            a, b = prev_anchor(i), next_anchor(i)
            pos = (i - a) if (pt == "B" and a is not None) else 0
            mid = (a + b) // 2 if (a is not None and b is not None) else None
            pyr_f = {1: a, 2: a, 3: mid}.get(pos)
            pyr_b = {1: mid, 2: b, 3: b}.get(pos)
            if direction == "fwd":
                cands = [("P prev-anchor", a), ("P d=1", i - 1)] if pt == "P" else \
                    [(f"B{pos} d=1", i - 1), (f"B{pos} prev-anchor", a), (f"B{pos} pyramid", pyr_f)]
            else:
                cands = [(f"B{pos} d=1", i + 1), (f"B{pos} next-anchor", b), (f"B{pos} pyramid", pyr_b)]
            for name, ref in cands:
                if ref is None or ref < 0 or ref >= N:
                    continue
                # Landmarks inside each cell in the CURRENT frame; truth = displacement ref -> current.
                px, py = lm[i, :, 0], lm[i, :, 1]
                tx, ty, keep = [], [], []
                for j, c in enumerate(have):
                    ins = (px >= cell_x0[c]) & (px < cell_x0[c] + CW) & (py >= cell_y0[c]) & (py < cell_y0[c] + CH)
                    if ins.sum() >= 3:
                        v = (lm[i, ins] - lm[ref, ins]).mean(axis=0)
                        tx.append(v[0])
                        ty.append(v[1])
                        keep.append(j)
                if keep:
                    k = np.array(keep)
                    score((direction, pt, name), ux[k], uy[k], np.array(tx), np.array(ty))
    # Coverage over the face box at frame i (4x4-px units).
    x0, y0 = int(np.clip(lm[i, :, 0].min(), 0, W - 1)) // 4, int(np.clip(lm[i, :, 1].min(), 0, H - 1)) // 4
    x1, y1 = int(np.clip(lm[i, :, 0].max(), 0, W - 1)) // 4 + 1, int(np.clip(lm[i, :, 1].max(), 0, H - 1)) // 4 + 1
    face = covered[y0:y1, x0:x1]
    cov["tot"] += face.size
    cov["fwd"] += int(np.count_nonzero(face & 1))
    cov["bwd"] += int(np.count_nonzero(face & 2))
    cov["none"] += int(np.count_nonzero(face == 0))
t_all = time.perf_counter_ns() - t0


def q(v, p):
    return float(np.quantile(v, p)) if len(v) else float("nan")


px = W * H
print(f"== {clip.split('/')[-1][:8]} | frames {N} | I {types.count('I')} P {types.count('P')} B {types.count('B')} | MV blocks {n_blocks}")
print(f"   cost per frame: plain decode {t_plain / N:.0f} ns ({t_plain / N / px:.2f} ns/px) | decode+export_mvs+MV array "
      f"{t_export / N:.0f} ns (+{(t_export - t_plain) / N:.0f} ns) | +scoring (research harness) {t_all / N:.0f} ns")
t = max(cov["tot"], 1)
print(f"   face-box coverage: forward MV {cov['fwd'] / t * 100:.1f}% | backward MV {cov['bwd'] / t * 100:.1f}% | "
      f"no MV evidence {cov['none'] / t * 100:.1f}%")
for key in sorted(stats):
    d = stats[key]
    c = np.array(d["cos"])
    print(f"   {key[0]} {key[1]} {key[2]:14} cells {d['n']:5} moving {len(c):5} | median cos {q(c, .5):+.3f} "
          f"cos>0.7 {(c > 0.7).mean() * 100 if len(c) else float('nan'):5.1f}% | median |u|/|v| {q(d['ratio'], .5):.2f} | "
          f"EPE median {q(d['epe'], .5):.2f} p90 {q(d['epe'], .9):.2f} px")
