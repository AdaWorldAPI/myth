# v6-010 — W2: resident fold pipeline on the 7 adversarial clips (real data)

Run: 2026-12-20T00:26:43Z (UTC). Witness: w2_clips_witness.py (archived). Input: 7 local
clips, 241 frames each, 1280x704, BT.601 luma codes (ffmpeg gray), 10x6 region
grid (128x117 regions, 2px interior margin). Per region-pair: ordinal mass P/N,
unipolar mode test, six folds, fail-closed adjugate LK, E_res = E_t - b^T A^-1 b.
NO landmarks, NO model inference. Face data stayed local; only aggregates below.

## Clip identities (content from local montage inspection)
rotation (head turn L->profile->centre) | blink_A (single-subject blink) |
blink_light (blink + warm illumination swing) | smile_squint (neutral->smile->
squint->neutral) | speech_smile (mouth opening, smile) | stationary (LABELED
WRONG: subtle slow head turn, see F4) | occlusion (hand rises over mouth,
touches glasses)

## Measurements (median over 240 pairs unless noted)
clip            mass_med refuse unipolar er_ratio_med er_ratio_p90 speed_p95  confident_med/p95/max
rotation        0.061    0.00   0.00     0.990        0.993        3.0        0 / 3 / 4 @76
blink_A         0.072    0.02   0.00     0.982        0.988        4.1        3 / 9 / 15 @34
blink_light     0.409    0.00   0.05     0.960        0.985       12.1        0 / 5 / 6 @46
smile_squint    0.436    0.02   0.01     0.739        0.892        4.5        0 / 13 / 18 @129
speech_smile    0.075    0.00   0.00     0.983        0.991        4.0        0 / 6 / 10 @85
stationary      0.108    0.01   0.00     0.921        0.972       24.7        0 / 11 / 21 @59
occlusion       0.719    0.00   0.00     0.723        0.828       14.0        9 / 20 / 27 @53

confident = regions with er_ratio <= 0.6 AND speed >= 2 px (translation-
explainable coherent motion). cost 6.6 ns/px scalar process-level (numpy).

## Findings
F1. Feasibility: full pipeline over all 7 clips x 240 pairs x 60 regions runs
in ~11 min scalar; SIMD fold pass projected from the moments_u32 pattern.
F2. Discrimination: median er_ratio separates signal classes — pure rotation
(0.990, translation correctly does NOT explain it) vs occlusion (0.723) and
smile_squint (0.739, deformation partly explainable). Confident-motion counts
localize events: occlusion median 9 (hand), rotation median 0. Onset peaks
match inspected content (occlusion hand @53, smile @129).
F3. Illumination: blink_light shows unipolar regions (5%) during the warm
swing — mode test separates it from geometric change as designed.
F4. LABEL CORRECTION: the 'stationary' clip is a subtle slow head turn; the
pipeline detected the onset at pair 59 (frame inspection confirms gaze/face
rotation change there). Codec false motion was NOT the cause; no false-motion
evidence at median levels. My montage-based 'stationary' label was wrong.
F5. OPEN: per-region noise-floor (RollingFloor) calibration on speed and
er_ratio to set escalation thresholds; p95 tails on quiet clips still need
the floor to suppress codec-noise admixture.
