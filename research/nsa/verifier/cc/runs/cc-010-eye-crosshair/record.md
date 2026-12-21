# cc-010 — eye turn vs head turn from a crosshair and a grid

Jan's rule: same grid spacing but different iris alignment = the eyes turned;
smaller spacing = the head turned. Tested on landmark geometry, no model.

- **Crosshair:** iris centre between the eye corners, −1..1, both eyes.
- **Grid spacing:** (a) outer eye corners, (b) the four rule-of-thirds
  points of the face box; horizontal over vertical distance, so zoom cancels.
- **Nose offset (added):** nose tip relative to the eye midline over eye
  distance; `offset = 0.716 · tan(yaw)`, fitted on 12 training clips.

References: MediaPipe pose matrix and eyeLook blendshapes. They come from the
same landmarks, so agreement is optimistic.

## Which signal works (6 held-out clips, within-clip correlation)

| Signal | for | r |
|---|---|---|
| iris crosshair | gaze | **0.96** |
| nose offset | head yaw | **0.95** |
| corner distance | cos(yaw) | 0.64 |
| zoom-free corner ratio | cos(yaw) | 0.37 |

Mean yaw error 4 frames after a known pose, 18 clips, constants fitted without
the clip under test:

| Starting yaw | hold | corner distance | nose offset |
|---|---|---|---|
| 0–5° | 0.46° | 3.56° | **0.33°** |
| 5–15° | 1.06° | 4.20° | **0.59°** |
| 15–30° | 3.42° | 3.49° | **0.92°** |
| 30–90° (n = 10) | 45.8° | 23.1° | 8.6° |

- **The separation rule holds, the shrinking distance does not carry it.**
  Distance falls with the cosine: 1.5 % at 10°, with no sign, and brow and
  mouth motion move the grid more than that. Only beyond 30° does it beat
  holding the pose. The thirds points were worse still (held-out mean 4.50°
  vs 3.78° for the corners).
- Nose offset uses the same points, is linear near 0° and carries the sign.

## Eyes or head? (18 clips, change over 6 frames, eyes open)

Clear cases only: eyes = gaze change > 0.3, head = yaw change > 8°.

| Truth | n | eyes only | head only | both | neither |
|---|---|---|---|---|---|
| eyes only | 52 | **98 %** | 0 % | 2 % | 0 % |
| head only | 5 | 0 % | 60 % | 40 % | 0 % |
| both | 38 | 0 % | 0 % | **100 %** | 0 % |
| neither | 2,951 | 0 % | 0 % | 0 % | **100 %** |

Near the thresholds it is much weaker (held-out: eyes 62 % precision, 75 %
recall; head 33 % / 29 % with n = 14 and small turns).

## Limits

- Head-only turns are almost absent (n = 5): in these clips the gaze stays on
  the camera, so the eyes counter-rotate (gaze vs yaw r = −0.67).
- All 38 "both" cases and all 10 starts beyond 30° come from one fast head
  shake in one clip (checked in cc-011).
- Overlapping 6-frame windows are not independent samples.
- Landmarks were available on every frame. Driving the crosshair and nose
  offset from transported points between inferences is tested in cc-011.
- Yaw only; pitch (vertical spacing) was not evaluated.
