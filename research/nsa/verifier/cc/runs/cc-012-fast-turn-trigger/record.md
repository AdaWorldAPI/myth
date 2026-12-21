# cc-012 — re-infer on fast head motion, from the vector list alone

cc-011 failed on a fast head shake. This adds a trigger for a new inference.
Jan's point: the vectors are already there as metadata, so nothing has to be
materialised. The witness builds no motion map, reads no pixels and moves no
landmarks. Each face point looks up its block by address; the state between
inferences is one shift, scale and rotation, and landmarks are computed from
it only when read.

## Which signal shows a fast turn?

28 fast frames (> 5° in one frame, all from one training clip) against all
frames of the other 17 clips:

| Signal | fast, median | other clips, p99 / max | AUC |
|---|---|---|---|
| computed turn in this frame | 4.9° | 1.3° / 1.7° | 0.927 |
| face shift, eye distances | 0.108 | 0.025 / 0.036 | 0.928 |
| face points without a block | 61 % | 33 % / 100 % | 0.961 |
| **misfit of the rigid model, eye distances** | **0.061** | **0.008 / 0.016** | 0.928 |

"Points without a block" has the best AUC but also fires on normal frames.
The misfit separates with the widest margin.

## Result

Re-infer after 8 frames, or when the misfit exceeds 0.015:

| Policy | head-shake clip: inferences | yaw error on fast frames | landmark p95 (frame mean) | other clips: inferences |
|---|---|---|---|---|
| every 8 frames | 12.9 % | 17.7° | 29.4 px | 12.9 % |
| every 4 frames | 25.3 % | 13.2° | 16.9 px | 25.3 % |
| every 2 frames | 50.2 % | 6.0° | 6.7 px | 50.2 % |
| **trigger, misfit > 0.015** | **24.5 %** | **2.0°** | **6.4 px** | **12.9 %** |

- Same rate as "every 4 frames" on that clip, a sixth of the error, and no
  extra inference on the 17 calm clips (rounded; the six held-out clips
  included).
- Thresholds 0.01 to 0.03 all work (2.0–2.7° on fast frames), so the value is
  not delicate.
- Calm clips keep the cc-011 quality: held-out yaw 0.34°, pitch 0.46°
  (inferred frames counted as zero error).

## Limits

- **Detection is shown on one clip only**, and the threshold was chosen on it.
  The held-out clips contain no fast turn, so they test false alarms only.
- The trigger covers head motion. Expression needs the cc-009 trigger;
  the two were not run together.
- The vectors come with the decode, reading them is not free: about 0.62 M ns
  for the address table and 0.66 M ns for the fit per frame in this Python
  harness. A native version was not measured.
- H.264 only with stock FFmpeg (cc-006).
