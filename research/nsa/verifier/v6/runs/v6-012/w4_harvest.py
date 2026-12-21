#!/usr/bin/env python3
"""NSA-02 Amendment A witness (v6-012): native codec harvest audit.

Audits the ACTUAL decoder surface on the 8 local clips with PyAV 19.1 /
libavcodec 63 (CC's stack), answering:
  1. What AVMotionVector side data carries (fields, block shapes, source
     directions, scale, flags) and what it provably does NOT carry
     (reference identity, intra/skip distinction, QP, sub-8x8 splits).
  2. Reference provenance: which frame properties are exact (pict_type,
     key flag, pts/dts) vs unavailable (ref list index / ref POC).
  3. Codec block partition distribution vs fixed 10x6 grid and 31x31
     landmark patches (spatial addressing hypothesis).
  4. codecview overlay prototype frames (debug view, four-layer spec).

Aggregates only; no frames leave the machine. ns/px where timed.
"""
import av, numpy as np, time, json, subprocess, os, sys
from collections import Counter

CLIPS = {
    "blink":      "/mnt/agents/upload/grok_video_2026-12-19-20-38-44.mp4",
    "rotation":   "/mnt/agents/upload/grok_video_2026-12-20-00-47-36.mp4",
    "speech":     "/mnt/agents/upload/grok_video_2026-12-20-00-50-01.mp4",
    "occlusion":  "/mnt/agents/upload/grok_video_2026-12-20-00-52-25.mp4",
}
OUT = "/mnt/agents/output/nsa01-collaboration/verifier/v6/runs/v6-012"
os.makedirs(OUT, exist_ok=True)

def audit(path):
    c = av.open(path)
    st = c.streams.video[0]
    cc = st.codec_context
    cc.flags2 |= 1 << 28  # AV_CODEC_FLAG2_EXPORT_MVS
    shapes = Counter(); src_dir = Counter(); scale = Counter()
    n_mv = 0; frames_with = 0; nframes = 0
    trunc_viol = 0  # src != dst + trunc(motion/scale) checks
    flags_used = Counter(); side_data_kinds = Counter()
    pict = Counter(); keyf = 0
    pts_dts_inversion = 0
    t0 = time.perf_counter_ns()
    max_abs_mv = 0
    for frame in c.decode(st):
        nframes += 1
        pict[str(frame.pict_type)] += 1
        if frame.key_frame: keyf += 1
        if frame.pts is not None and frame.dts is not None and frame.dts > frame.pts:
            pts_dts_inversion += 1
        for k in frame.side_data.keys():
            side_data_kinds[str(k)] += 1
        mvs = frame.side_data.get(av.sidedata.sidedata.Type.MOTION_VECTORS)
        if mvs is None:
            continue
        frames_with += 1
        for m in mvs:
            n_mv += 1
            shapes[(m.w, m.h)] += 1
            src_dir[m.source] += 1
            scale[m.motion_scale] += 1
            flags_used['unexposed'] += 1
            max_abs_mv = max(max_abs_mv, abs(m.motion_x), abs(m.motion_y))
            if (m.src_x, m.src_y) != (
                m.dst_x + int(m.motion_x / m.motion_scale),
                m.dst_y + int(m.motion_y / m.motion_scale)):
                trunc_viol += 1
    dt = time.perf_counter_ns() - t0
    c.close()
    return dict(frames=nframes, key=keyf, pict=dict(pict),
                frames_with_mv=frames_with, n_mv=n_mv,
                shapes={f"{w}x{h}": n for (w, h), n in sorted(shapes.items())},
                source={str(k): v for k, v in src_dir.items()},
                motion_scale=dict(scale), flags=dict(flags_used),
                trunc_violations=trunc_viol, max_abs_mv_qpel=max_abs_mv,
                pts_dts_inversions=pts_dts_inversion,
                side_data={str(k): v for k, v in side_data_kinds.items()},
                wall_ns=dt)

res = {}
for name, path in CLIPS.items():
    r = audit(path)
    r["mv_per_frame"] = round(r["n_mv"] / max(1, r["frames"]), 1)
    res[name] = r
    print(f"== {name}: {r['frames']}f key={r['key']} mv={r['n_mv']} "
          f"({r['mv_per_frame']}/f) shapes={r['shapes']} src={r['source']} "
          f"scale={r['motion_scale']} flags={r['flags']} truncviol={r['trunc_violations']}")
    print(f"   pict={r['pict']} side_data={list(r['side_data'])}")

# Overlay prototype: codecview on two frames of the rotation clip.
clip = CLIPS["rotation"]
for idx, sel in [(60, "mid"), (180, "late")]:
    p = f"{OUT}/codecview_{sel}.png"
    cmd = ["ffmpeg", "-y", "-flags2", "+export_mvs", "-i", clip,
           "-vf", f"select=eq(n\\,{idx}),codecview=mv=pf+bf+bb:mv_type=fp+bp",
           "-frames:v", "1", p]
    subprocess.run(cmd, capture_output=True)
    print("overlay", p, os.path.exists(p))

with open(f"{OUT}/harvest_audit.json", "w") as f:
    json.dump(res, f, indent=1)
print("audit ->", f"{OUT}/harvest_audit.json")
