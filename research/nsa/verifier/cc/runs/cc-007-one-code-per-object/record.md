# cc-007 — one motion code per object on independent real motion

Runs the deferred follow-up of `PROBE-SPRITE-REPLAY` (ndarray
`.claude/plans/x265-sprite-replay-probe-v1.md`): its Signed360 PASS used
motion drawn from helix's own template, so arbitrary motion stayed [H].
Here the motion comes from the 8 local face clips, not from our generator.

**Bands, fixed before the run, per clip:** share of the object within 1 px
of one model: PASS ≥ 90 %, KILL < 50 %, else NEUTRAL. The landmark rows
decide; encoder vectors are rate-distortion choices. No rule for combining
clips was fixed in advance.

P-frames only (previous anchor → current, usually 4 frames), median motion
≥ 1 px, robust fit. Landmarks within 1 px:

| Clip | frames | translation | affine (best single model) | 16 translations | Verdict |
|---|---|---|---|---|---|
| c0 blink | 28 | 66.8 % | 71.8 % | 82.4 % | NEUTRAL |
| c1 head turn | 50 | 40.1 % | 46.7 % | 57.7 % | KILL |
| c2 tilt / nod | 51 | 27.6 % | 75.2 % | 53.0 % | NEUTRAL |
| c3 lighting | 6 | 61.6 % | 63.4 % | 74.8 % | NEUTRAL (few frames) |
| c4 expressions | 55 | 34.6 % | 40.3 % | 53.6 % | KILL |
| c5 talking | 54 | 24.7 % | 29.2 % | 43.1 % | KILL |
| c6 fast glance | 59 | 39.4 % | 45.7 % | 50.4 % | KILL |
| c7 occlusion | 60 | 10.1 % | 23.2 % | 30.0 % | KILL |

## Reading

- **5 of 8 KILL, none PASS.** One 2-D motion code per face does not replace
  the motion field on real faces; a residual is needed. Sixteen codes do
  not reach 90 % either.
- **A single code is still a strong predictor.** Affine cuts the median
  displacement to be coded from 9.07 to 1.12 px (c1) and 6.40 to 0.54 px
  (c2). That supports code + residual, not code alone.
- In-plane roll fits (c2: similarity 72.5 %); yaw and expression do not.

## Limits

- Signed360 itself was not run, and no 3-D model was tested. A rigid 3-D
  head pose could explain part of c1; it cannot explain c4 or c5.
- MediaPipe landmarks are smoothed and unreliable under the hand in c7.
- Generated clips, one face per clip. No bitrate was measured.
- This does not test H.268 as a codec. H.268 is the internal codename for
  the PR-X12 scene codec, not an ITU designation.

Command: `python -I objectmotion.py CLIP.mp4 LANDMARKS_MEDIAPIPE.f32`
