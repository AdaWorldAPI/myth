# cc-013 — replay, mirror and mirror response on an FMA-addressed head

Jan's request: project the tracked face onto the cut-out head of the body
bake (face muscles, eyes), then replay, mirror and answer it. The muscles
stay in because they are the link between expression and emotion: a face
that uses its muscles reads them back (facial feedback).

## Mesh

- 127 parts, 74,122 vertices, 163,756 triangles; every part has an FMA id.
- The body bake behind the q2 release has complete eyes, but no muscles of
  facial expression except platysma. Those come from the older BodyParts3D
  3.0 STL set. Six skull parts align the two: rms ≤ 0.9 mm, max 2.3 mm.

## Tracks (5 clips, 241 frames each)

Pose is carried between inferences by the decoder vector list (cc-012);
expression is held from the last inference.

| Clip | inferred frames | pose error, mean yaw / pitch / roll | expression error, mean / p95 (0–1 scale) |
|---|---|---|---|
| old1 | 31 | 0.37° / 0.27° / 0.21° | 0.052 / 0.306 |
| old4 | 31 | 0.14° / 0.41° / 0.13° | 0.049 / 0.290 |
| old6 (head shake) | 59 | 0.59° / 0.24° / 0.18° | 0.025 / 0.133 |
| 58 | 31 | 0.43° / 0.34° / 0.41° | 0.033 / 0.145 |
| 61 | 31 | 0.83° / 0.55° / 0.49° | 0.043 / 0.216 |

Errors are against inference on every frame, not ground truth. Expression
counts shapes that exceed 0.3 somewhere in the clip. Expression is the weak
part: a short event between two inferences is missed or late.

## Viewer

- **Replay / mirror:** head pose, gaze, lids, jaw and lips move the anatomy;
  colour shows which muscles fit the visible shapes. Turn and gaze
  directions were checked against landmarks where the clip moves clearly
  (r 0.89 to 1.00).
- **Mirror response:** a second head answers mirrored, 0.2–0.45 s late and
  softened (gain 0.6).
- **Mutual:** the recording drives head A only up to its strongest state.
  After that both heads see nothing but each other.

## Mirror loop on QualiaI4_16D

Seen face → mirrored muscles → own state → own expression → own muscles.
Each head reads its own muscles into a slow state (time constant 1.2 s),
packed as in lance-graph's `QualiaI4_16D`: 16 signed 4-bit axes in one u64.
The packed word alone drives the added expression. Five expressions map to
six axes (arousal, valence, tension, warmth, clarity, boundary) with the
archetype values of lance-graph's `classification_distance`. The other ten
axes stay 0 and are shown as not measured; the type itself cannot tell the
two apart.

**The loop latches if the feedback is too strong.** Mutual mode, 100 s after
the hand-over, the three clips with a clear smile:

| feedback strength | packed i4 | same loop, floats |
|---|---|---|
| 0.30 (used) | ends, 3.8–4.7 s | ends, 3.9–4.0 s |
| 0.35 | ends, 10.1–10.9 s | ends, 5.0–5.1 s |
| 0.40 | **never ends** | ends, 6.4–6.6 s |
| 0.50 | never ends | ends, 12.3–12.7 s |
| 0.60 | never ends | **never ends** |

Times are how long the answer stays above 0.1. Without feedback it is 1.4 s.
Rounding to 4 bits holds small states up, so it lowers the safe limit from
between 0.5 and 0.6 to between 0.35 and 0.4.

- Largest answering shape 0.61 (own blinks excluded), no runaway.
- With feedback the two states agree slightly better in one-way mode
  (93.3–95.3 % against 91.3–94.3 % on the three smile clips).
- The other two clips barely move the state; there is no emotion to mirror.
- All five expressions, fed in synthetically, come back as the strongest
  one after packing. The inputs use the same table, so this checks the
  wiring, not emotion recognition. The real clips only contain smiles.

## Limits

- **Nothing is learned.** Muscle → state → expression is a fixed,
  hand-written table. Learning the link needs a second emotion signal that
  does not come from the face (voice, text, context); otherwise a network
  only relearns the table.
- The states are labels for muscle patterns, not evidence of what a person
  feels. In psychology the facial-feedback effect is small and disputed.
- Muscle activity is inferred from visible shape, not measured force. The
  rig is hand-tuned, not a tissue simulation.
- "Free" covers the pose between inferences (vectors already in the
  stream), not the inferences, the fit or the rendering.

Tracks, mesh and the packed page stay local; this folder holds scripts only.
