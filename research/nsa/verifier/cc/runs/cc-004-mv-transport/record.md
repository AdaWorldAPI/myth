# cc-004 — landmark transport by decoder MVs

Fixed inference stride R; between inferences each landmark moves by the
per-frame velocity of its MV block (4×4-px block-index raster, no flow
field, no anatomy), modes: hold, mv, mv+pred (missing → previous
velocity), mv+median (median of 16 screen-space nearest neighbours).

R = 8, p95 hold → mv+median: c1 25.9 → 4.6 px, c2 22.5 → 3.7 px,
c4 18.9 → 9.8, c5 23.7 → 9.5, c0 4.5 → 2.5. Falsified on lighting
(c3: 2.15 → 2.26 px, 135 px outlier) and occlusion maximum (c7 up to
226–277 px: the hand's vectors drag landmarks). c6: beyond transport
(R = 2 hold p95 35 px). Full aggregates: `cN.out`. EXO-631 `9e3ee8d5`.

Command: `python -I mvtransport.py CLIP.mp4 LM_MYTH.f32 LM_MEDIAPIPE.f32`
