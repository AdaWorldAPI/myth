# verifier/cc/ — Myth CC witnesses (NSA-01)

Runs by the Myth CC session, stacked on `kimi/research` (PR #23) so both
sessions' records share one archive. Kimi owns `v6`/`v7`; CC uses
`cc-NNN`. Every `cN.out` file holds **aggregates only** (no landmarks, no
frames); clips stay local, identified by hash in `clip_hashes.json`.

## Clips (same 8 files as Kimi's v6-014 — hashes match)

| cN | file (Grok, 1280×704, 24 fps, 241 frames, H.264 High) | content (verified visually, frame strips every 30 frames) |
|---|---|---|
| c0 | `40f180af…` blink_20-38-44 | still face, 2 blinks |
| c1 | `ed04edfa…` 00-47-36 | head turn left/right |
| c2 | `bb448349…` 00-48-27 | head tilt / nod with blinks |
| c3 | `0785c01c…` 00-49-13 | lighting change (warm lamp, cloud shadow), head still |
| c4 | `2f10ad0a…` 00-50-01 | expressions (smile, mouth open, brows, squint, long blink) |
| c5 | `07d91303…` 00-51-03 | talking, small head motion |
| c6 | `09a78b59…` 00-51-50 | mostly still, fast glance / head shake |
| c7 | `82ec346d…` 00-52-25 | hand occlusion, glasses glare, eye rub |

**Label discrepancy with v6-014.** Its aggregates are keyed by file, so
the numbers stand, but the content labels fit only c0 and c1. From c2 on
each label describes the next file, and "nodtilt" sits on c7:

| cN | v6-014 label | actual content | v6-014 blink events | reference it used | MediaPipe reference for that file |
|---|---|---|---|---|---|
| c0 | blink | blink | 5 | 2 | 2 |
| c1 | rotation | head turn | 5 | - | 6 |
| c2 | blink+light | tilt / nod | 7 | 7 | **9** |
| c3 | smile→squint | lighting | 6 | 11 | **7** |
| c4 | speech | expressions | 5 | 9 | **11** |
| c5 | slow turn | talking | 5 | ~0 | **9** |
| c6 | occlusion | fast glance | 6 | 9 | **5** |
| c7 | nod+tilt | hand occlusion | 4 | 9? | 9 |

Consequences for v6-014 / v6-015 (counts only; events were not matched):
- The "slow turn overcounts blinks, ~0 expected" finding is an undercount
  on the talking clip (5 of 9 in v6-014).
- "Occlusion recovery p95 152.6 px" is keyed to c6, the fast glance. The
  hand-occlusion clip is the one with 7 reacquisitions and 46 LK refusals.
  Inferred from the shared key: v6-015's `canonical_results.json` was not
  imported, so this could not be read from the aggregate itself.

## Runs

| Run | Content | Key result |
|---|---|---|
| cc-001 | 10×6 grid LK6 single pass vs + IT1; Kimi's confident-motion rule | IT1 lifts recall 2–4× (to 13–40 %), precision ≥ 90 % except c4 89.2 % |
| cc-002 | temporal accumulation (C) and curve prefetch + selective IT1 (D) | D: amplitude 0.69–0.99 with 37–76 % of IT1 work; C: recall 53–90 % but precision 24 % (c3), 64 % (c0) |
| cc-003 | H.264 decoder MV harvest (`export_mvs`), reference semantics | P→prev anchor, B-pyramid inferred per position (anchor gap 4); MV amplitude 0.75–1.04 vs LK 0.38–0.61; +2,972 ns/frame over decode |
| cc-004 | landmark transport by decoder MVs (+ 16-NN screen-space median) | R=8 p95 25.9→4.6 px (c1), 22.5→3.7 px (c2); falsified on lighting (c3) |
| cc-005 | MV escalation gate vs stride; MV-default + LK-fallback hybrid | gate wins blink recall on 5/8 clips; **hybrid falsifier fired**: c6 p95 67.1 px vs MV gate 38.4 / LK gate 10.2 |
| cc-006 | decoder source harvest (FFmpeg, YUView, libde265, dav1d, Rust crates), pinned | stock MV export: no HEVC/VP9/AV1; H.264 `source` is the list index (L0/L1), not past/future; per-MB QP is exported via `venc_params` |
| cc-007 | one motion code per object on real motion (deferred ndarray sprite-replay follow-up) | 5/8 clips KILL, 0 PASS: one 2-D code needs a residual, but cuts median displacement up to 12× |
| cc-008 | five expression / face-loss clips | presence 1,205/1,205; MV gate no better than stride on one-sided expression (15/25 vs 16/25); one code per object 5/5 KILL |
| cc-009 | expression trigger and curve: codec global + LK local | held-out at 26 %: blinks 13/13, one-sided 83 % vs 79 % / 70 % for a stride; curve cuts expression p95 error 20–24 % without inference; decoder MVs alone fail |
| cc-010 | eye vs head turn: iris crosshair, grid spacing, nose offset | clear eye-only turns 98 % right; crosshair vs gaze r 0.96, nose offset vs yaw r 0.95; shrinking distance only useful beyond 30° |
| cc-011 | crosshair and head turn carried between inferences | head turn from the whole vector field: held-out yaw 0.38° vs 0.68° held (ceiling 0.33°); fails on a fast head shake; gaze carry only partial (glances 61 %) |
| cc-012 | re-infer on fast head motion, from the vector list alone | misfit of the rigid model > 0.015 eye distances: yaw error on a head shake 17.7° → 2.0° at 24.5 % inferences, one extra inference in total on 17 calm clips; one fast clip only |
| cc-013 | replay, mirror and mirror response on an FMA-addressed head | 127 addressed parts; pose from 31 of 241 inferred frames within 0.83° mean; expression is held and lags; mirror loop closed through a packed QualiaI4_16D state: ends by itself at feedback 0.3, latches from 0.4 (floats: from 0.6); fixed rule, not learned |

`motionprobe/` is the Rust probe for cc-001/002 (modes `GRID`, `GRID_RAW`
for raw gray frames on stdin; path dependency on an ndarray checkout for
`RollingFloor`, adjust `Cargo.toml`). The Python witnesses need PyAV
(`pip install av`) and the MediaPipe/Myth landmark dumps produced by the
myth G4 admission test (`MYTH_FACE_G4_DUMP`), which stay local.

Linear (EXO-631): `85cc3c69`, `cfc19c8b`, `fc91f32f`, `9e3ee8d5`, `60b51f46`.
