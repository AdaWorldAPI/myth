# cc-003 — H.264 decoder motion-vector harvest

PyAV 19.1 (bundled libavcodec 63), `flags2=+export_mvs`,
`AV_FRAME_DATA_MOTION_VECTORS` → `AVMotionVector` (source, w, h, src, dst,
flags, motion_x/y, motion_scale = 4). Blocks are 16 or 8 px only (sub-8×8
partitions collapse), and `source` is the H.264 list index (L0/L1), not a
temporal direction (`mpegutils.c:34-51,157-190`, cc-006). Reading L0 as past
and L1 as future is a further inference; it fits these clips' scores. All 8 clips: H.264 High L4.1,
yuv420p, B-pyramid (I B B B P), MV side data on every non-I frame;
c6 has 3 I-frames.

Reference semantics are **inferred per GOP** from landmark displacement,
not read from the stream (export carries direction only; v6-012's
challenge accepted): P → previous anchor (d = 4); B₂ → both
anchors; B₁ → previous anchor / B₂; B₃ → B₂ / next anchor. This holds for
an anchor gap of 4 frames: 1,401 of 1,424 B-frames. The other 23 (8 in c3,
15 in c6) sit in shorter gaps, and `mvprobe.py` still scores them with
gap-4 positions, so the c3/c6 per-position rows include them.

MV vs single-pass LK on the grid (moving cells): direction equal or better
on 7/8 clips; amplitude 0.75–1.04 vs 0.38–0.61. Lighting (c3): encoder
vectors are not motion (|u|/|v| down to 0.03). c6: 10 % of the face box
without MV evidence (intra). Cost of export: +2,972 ns/frame over a plain
decode of 2,052,865 ns/frame (single clean run). Residual: not exported.
Full aggregates: `cN.out`. EXO-631 `fc91f32f`.

Command: `python -I mvprobe.py CLIP.mp4 LANDMARKS_MEDIAPIPE.f32`
