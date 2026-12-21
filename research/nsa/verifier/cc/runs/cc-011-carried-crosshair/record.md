# cc-011 — carry crosshair and head turn between inferences

One inference every 8 frames (four offsets); the 1–7 frames in between use only
decoder vectors and gray frames. 18 clips: 12 for training constants, 6
held out. Reference: MediaPipe pose matrix and eyeLook blendshapes.

## Head turn: read it from the whole arrow field

Jan's idea: codec debug views draw motion vectors as arrows; use them for
rotation speed. The bitstream has no rotation value, but a rigid face gives one:
the horizontal arrow grows with depth when the head yaws, the vertical one when
it nods. `rotation.py` fits shift, scale, roll, yaw speed and pitch speed per
frame. Depth is a mean face shape learned from the training clips.

Held-out clips, mean error since the last inference (n = 5,040):

| Method | yaw | yaw, moved > 3° (n = 174) | pitch | pitch, moved > 3° (n = 237) |
|---|---|---|---|---|
| hold the last pose | 0.68° | 4.17° | 0.89° | 4.38° |
| nose offset, points carried by vectors | 0.51° | – | – | – |
| nose offset, points carried by LK | 0.55° | – | – | – |
| same fit on 32 LK patches | 0.59° | 3.51° | 0.77° | 3.90° |
| **fit on the arrows** | **0.38°** | **1.60°** | **0.52°** | **1.88°** |
| ceiling: same fit on true landmarks | 0.33° | 0.83° | 0.37° | 1.07° |

- Speed per single frame correlates only at r 0.72 (yaw) and 0.69 (pitch):
  summed over the span it is good, frame by frame it is noisy.
- Stock FFmpeg exports these vectors for H.264 only; H.265 needs a patched
  decoder (cc-006). These clips are H.264.

## Fast head shake: fails

One training clip has a real head shake, up to 31° in one frame. For the 152 spans
with more than 5° in one frame: yaw error 21.5° with arrows, 25.7° when holding,
5.6° with true landmarks. Fast motion needs a new inference, as in cc-005. The
split at 5° was set after seeing the data; the tables above leave these out.

## Gaze: only a partial gain

| Held-out, mean gaze error | all | gaze moved > 0.2 (n = 107) |
|---|---|---|
| hold | 0.040 | 0.295 |
| iris carried by vectors | 0.039 | 0.265 |
| **iris and corners carried by LK** | **0.036** | **0.159** |
| iris patch search ±24 px | 0.058 | 0.214 |
| ceiling: true landmarks | 0.018 | 0.069 |

- On the training clips LK was slightly worse than holding overall (0.038 vs
  0.035) and better when the gaze moved (0.371 vs 0.524). So it helps with
  noticing a glance, not with precision.
- Clear eye-only movements, all 18 clips: 61 % named correctly with LK, 7 %
  with vectors, 98 % with true landmarks (n = 101). False alarms when neither
  moved: 2 %.
- Vectors cannot see the iris: blocks are 8–16 px and follow the lid and skin.
- Moving the eye corners rigidly with the head, and the patch search, were both
  worse overall than plain LK.

## Limits

- Head-only and combined turns are too rare to score outside the head shake
  (n = 4 and 3).
- The six held-out clips were already used in cc-009 and cc-010. The arrow fit
  has no tuned constant, but fresh clips should confirm it.
- Overlapping spans are not independent samples.
- No timing was measured. The learned shape and per-frame signals are
  face-derived and stay local.

Note for cc-010: its 38 "both" cases are real, but all come from this one head
shake.
