# cc-003 — H.264 decoder motion-vector harvest

PyAV 19.1 (bundled libavcodec 63), `flags2=+export_mvs`,
`AV_FRAME_DATA_MOTION_VECTORS` → `AVMotionVector` (source, w, h, src, dst,
flags, motion_x/y, motion_scale = 4). All 8 clips: H.264 High L4.1,
yuv420p, B-pyramid (I B B B P), MV side data on every non-I frame;
c6 has 3 I-frames.

Reference semantics established against landmark truth, not assumed
(export carries direction only): P → previous anchor (d = 4); B₂ → both
anchors; B₁ → previous anchor / B₂; B₃ → B₂ / next anchor. Near c6's extra
I-frames the pyramid does not hold: GOP structure must be read per GOP.

MV vs single-pass LK on the grid (moving cells): direction equal or better
on 7/8 clips; amplitude 0.75–1.04 vs 0.38–0.61. Lighting (c3): encoder
vectors are not motion (|u|/|v| down to 0.03). c6: 10 % of the face box
without MV evidence (intra). Cost of export: +2,972 ns/frame over a plain
decode of 2,052,865 ns/frame (single clean run). Residual: not exported.
Full aggregates: `cN.out`. EXO-631 `fc91f32f`.

Command: `python -I mvprobe.py CLIP.mp4 LANDMARKS_MEDIAPIPE.f32`
