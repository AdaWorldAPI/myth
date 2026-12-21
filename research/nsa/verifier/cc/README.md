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

**Label discrepancy with v6-014** (`clip_hashes.json` there): c1 and c2 agree;
c3–c7 are shifted by one (v6-014 calls c3 "smilesquint", c4 "speech",
c5 "slowturn", c6 "occl", c7 "nodtilt"). Any v6 per-clip conclusion keyed
by those labels (e.g. "occlusion recovery p95 152.6 px") refers to the
fast-glance clip c6, not to occlusion — to be confirmed by Kimi.

## Runs

| Run | Content | Key result |
|---|---|---|
| cc-001 | 10×6 grid LK6 single pass vs + IT1; Kimi's confident-motion rule | IT1 lifts recall 2–4× (to 13–40 %), precision ≥ 90 % except c4 89.2 % |
| cc-002 | temporal accumulation (C) and curve prefetch + selective IT1 (D) | D: amplitude 0.69–0.99 with 37–76 % of IT1 work; C: recall 53–90 % but precision 24 % (c3), 64 % (c0) |
| cc-003 | H.264 decoder MV harvest (`export_mvs`), reference semantics | P→prev anchor, B-pyramid confirmed per position; MV amplitude 0.75–1.04 vs LK 0.38–0.61; +2,972 ns/frame over decode |
| cc-004 | landmark transport by decoder MVs (+ 16-NN screen-space median) | R=8 p95 25.9→4.6 px (c1), 22.5→3.7 px (c2); falsified on lighting (c3) |
| cc-005 | MV escalation gate vs stride; MV-default + LK-fallback hybrid | gate wins blink recall on 5/8 clips; **hybrid falsifier fired**: c6 p95 61.3 px vs MV gate 48.9 / LK gate 10.2 |

`motionprobe/` is the Rust probe for cc-001/002 (modes `GRID`, `GRID_RAW`
for raw gray frames on stdin; path dependency on an ndarray checkout for
`RollingFloor`, adjust `Cargo.toml`). The Python witnesses need PyAV
(`pip install av`) and the MediaPipe/Myth landmark dumps produced by the
myth G4 admission test (`MYTH_FACE_G4_DUMP`), which stay local.

Linear (EXO-631): `85cc3c69`, `cfc19c8b`, `fc91f32f`, `9e3ee8d5`, `60b51f46`.
