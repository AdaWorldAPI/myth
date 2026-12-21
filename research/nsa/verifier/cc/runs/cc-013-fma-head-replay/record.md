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
  softened. It reads its own muscles into five slow states (time constant
  1.2 s), and each state adds its own expression.
- With the feedback on, the answering smile stays above 0.2 for 0.7 s
  longer on one clip and 0.4 s longer on another. In a third it lasts to
  the clip's end either way. The gains are bounded: no shape runs away.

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
