# cc-009 — expression trigger: global motion from the codec, local motion left over

Motion compensation already exists in the stream. Split it into **global**
(head, one affine per frame, fitted on rigid landmarks) and **local** (what
remains at brow, upper lid and mouth corner, left and right). The local part
is accumulated since the last inference in face units (outer-eye distance,
head roll removed) and used twice: to decide *when* to infer (trigger), and
to *carry* the expression in between (curve).

**Clips.** Development: 52–55 (cc-008). Held out: six new clips, content not
described here; local only.

| Clip | sha256 (16) | | Clip | sha256 (16) |
|---|---|---|---|---|
| 56 | `58295590fc482441` | | 60 | `963f6f608a568857` |
| 58 | `be4957096b2dd2d5` | | 61 | `977c6d9e09278652` |
| 59 | `a61fdc4d4afc810e` | | 64 | `bba72c7eab946a16` (1280×720) |

All six pass the G4 admission test. Thresholds were chosen on the
development clips by inference rate only (closest to 25 %), never by recall.

## 1. Trigger (held-out clips)

"Error" is the worst of 52 blendshapes per frame against MediaPipe. The
stride rows average every phase offset; single offsets vary a lot.

| Policy | inferred | blinks | one-sided | error p95 | error mean |
|---|---|---|---|---|---|
| stride 3 | 33.6 % | 87 % | 77 % | 0.197 | 0.0518 |
| stride 4 | 25.3 % | 79 % | 70 % | 0.273 | 0.0716 |
| decoder MVs only, θ = 0.01 | 32.1 % | 11/13 | 31/41 | 0.237 | 0.0623 |
| **codec global + LK local, θ = 0.015** | **26.4 %** | **13/13** | **34/41 (83 %)** | 0.263 | 0.0720 |
| ceiling: true landmarks, θ = 0.015 | 22.8 % | 12/13 | 30/41 | 0.189 | 0.0658 |

- **Decoder MVs alone fail.** They looked good on the development clips
  (28 %: 9/10 blinks, 22/25 one-sided) and lost to stride 3 on the held-out
  ones. Blocks of 8–16 px are too coarse for a lid or a mouth corner.
- **Codec global + LK local works for events:** more blinks and one-sided
  events than stride 4 at nearly the same rate. The mean error is unchanged.
- **The idea has headroom:** with true landmarks the same rule reaches
  stride 3's p95 error with about a third fewer inferences.
- Normalizing by the head fit's residual did not help on held-out clips
  (23.4 %: p95 0.321).

## 2. Carrying the expression along the curve

One ridge map, 12 curve values → change of 52 blendshapes, trained on 12
older clips, tested on the 6 held-out ones. Frames between inferences only.

| Local motion from | stride 4: mean / p95 | stride 8: mean / p95 | clips improved |
|---|---|---|---|
| hold (no curve) | 0.0943 / 0.325 | 0.1543 / 0.506 | |
| decoder MVs | 0.0895 / 0.308 | 0.1416 / 0.446 | 6/6 |
| **codec + LK** | **0.0836 / 0.259** | **0.1293 / 0.387** | 6/6 |
| ceiling: true landmarks | 0.0668 / 0.206 | 0.1041 / 0.304 | 6/6 |

The curve is a usable result in itself: 11–16 % less mean error and
20–24 % less p95 without an inference, about half of the ceiling. The gain
is in the worst channel; averaged over all lid or all mouth channels the
error rises slightly.

## Limits

- 13 blinks and 41 one-sided events, one generator family, MediaPipe as
  reference. Even a trigger that sees the true expression change catches
  only 31/41 one-sided events at 22.5 %, so that count is a blunt measure.
- The held-out clips were used for more than one variant (decoder MVs,
  normalized, codec + LK). A fresh set is needed to confirm the winner.
- Trigger and curve were not yet run together. No timing was taken: the LK
  part is a numpy f64 harness, not the integer fold.

Files: `exprgate.py` (MV trigger, normalized variant, ceilings),
`trigger_lk.py`, `curve.py`, `fit.py`, `localmotion.py`; pooled aggregates
in `pooled_*.out`, `fit.out`.
