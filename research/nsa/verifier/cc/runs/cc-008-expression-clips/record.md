# cc-008 — five new clips: subtle and one-sided expression, face loss

Generated clips (24 fps, 241 frames, H.264 High, 3-B pyramid), content
checked on frame sheets before any label was assigned. Local only.

| Clip | file sha256 (16) | content |
|---|---|---|
| 51 | `701aceedb02ecd93` (960×960) | moving camera, blind shadows, hand; face leaves the frame 53–85 |
| 52 | `0a824ba697ef25ca` | frown with skewed mouth, wide eyes, half-closed lids, smile |
| 53 | `9e229c1fe9050b4c` | smile, one raised brow; mouth partly below the frame |
| 54 | `b096823787bef8e7` | smile, raised brows, blink, head tilt |
| 55 | `e3e65dc21c75a20e` | raised brows, side glance, frown, smile, eyes closing; dark hair |

## Myth vs MediaPipe (every frame inferred)

- Presence agrees on 1,205 / 1,205 frames, including the loss and return
  in 51 (missing 53–85 in both).
- 52–55 pass the G4 admission test; tracked p95 0.35–1.13 px, always below
  Myth's own one-level sensitivity.
- **51 fails the tolerance assertion** (p95 0.333 px vs sensitivity 0.104).
  Part of that yardstick is empty: after re-detection Myth and its twin are
  identical, so it reads 0. The opening segment is over the limit on its
  own too (0.787 vs 0.324 px). Its errors above 2 px are in frames 49–52,
  while the face slides out, and peak at 9.1 px.

## Between inferences (52–55)

"One-sided" = |left − right| ≥ 0.2 in brow, lid or smile blendshapes,
threshold fixed before the run; caught if a used frame shows the same side.
51 is excluded (tools assume 1280×704 and a continuous face).

| Policy | inferred | blinks | one-sided |
|---|---|---|---|
| stride 2 | 50 % | 8/10 | 23/25 |
| stride 4 | 25 % | 6/10 | 16/25 |
| **MV gate k=2** | 24 % | 7/10 | **15/25** |
| stride 6 | 17 % | 4/10 | 15/25 |
| MV gate k=3 | 17 % | 7/10 | 16/25 |

- **The MV gate does not help with one-sided expression**: at equal rate it
  is level with a fixed stride. Its blink advantage holds only at 17 %.
  Its triggers (missing vectors, neighbourhood dispersion) do not see slow,
  smooth, one-sided change.
- Transport still pays for position: p95 at stride 8, hold → moved:
  14.2 → 6.7, 17.1 → 10.1, 24.1 → 9.7, 34.0 → 14.4 px.
- Expression values are reused, not recomputed from moved landmarks.
  Whether moved landmarks could carry them is untested.

## One motion code per object (cc-007 bands)

Affine within 1 px: 24.1, 41.1, 41.0, 40.9, 26.1 % (51–55): **5 / 5 KILL**.
With cc-007: 10 of 13 clips KILL, 3 NEUTRAL, 0 PASS.

Small counts (10 blinks, 25 one-sided events), one generator family.
