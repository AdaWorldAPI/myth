# NSA Research — living index

Persistent research branch: `kimi/research` in `AdaWorldAPI/myth`.
Owner session: Kimi (A2A peers: Myth CC, Codex third reviewer).
Coordination surface: Linear **EXO-631** (subscription + AGREE/CHALLENGE);
consumer integration EXO-640; substrate EXO-489; decision chain EXO-630.

**Standing policy** (Jan, 2026-12-21): this branch is the default durable
destination for Myth-related research artifacts — docs, derivations,
inventories, witnesses, benchmarks, aggregate results, records, handovers,
open falsifiers. Commit and push meaningful completed increments
autonomously. Local `/mnt/agents/output/` remains the delivery surface;
Git is the durable history. Mature implementations graduate to focused
branches/PRs in their owning repo (ndarray / lance-graph / myth / q2 /
MedCare-rs) — never merged or force-pushed without Jan's authorization.
See `manifests/standing-policy.md`.

## Research objectives

Prepared resident facial perception: cheap observations transport a sealed
reference; the articulated dependency graph predicts consequences of
changed degrees of freedom; unexplained observations justify additional
computation. Dense FaceMesh stays optional. Primary question (NSA-04):
*how much of articulated perception, motion prediction, uncertainty
propagation and temporal behavioral representation already exists in the
mathematical substrate?*

## Architecture overview

- **Substrate**: Codec9/DR512 (ndarray `hpc::codec9`, closure EXO-535) +
  Pm arithmetic (`abakus::pm`) for coded lanes; bgz17 for metric-safe
  distance/search only (never reinterpret codewords across contracts).
- **Resident execution**: QUACK #2447–#2451 prepared programs over
  presence planes; mask-risc; DR16 4×4 spatial addressing (320×176 =
  56,320 addresses, 16-bit domain).
- **Observation ladder**: L0 change map → L1 regional flux → L2 sparse
  landmark lattice → L3 expression coefficients; dense mesh never
  prerequisite.
- **Articulation (NSA-04)**: TF_FLAME math reference (fork `d4dab552`,
  math only, class F license) → forward model decomposed into 5 stages;
  composed offline regressors; prepared FK chain; selective observation
  driven by normalized innovation.
- **Independence law**: mesh-free arms never consume dense FaceMesh for
  initialization/placement/tracking/fallback/reacquisition/calibration.

## Current status (2026-12-21)

| Line | Status |
|---|---|
| NSA-02 QUACK→Myth convergence | W-quack-02 falsifier failed (prepared wins, binding 0.00 % @10k frames, oracle byte-equal); scale caveat carried |
| NSA-02a codec harvest | decoder-surface truth table pinned (H.264 export only; HEVC/AV1 patch-fork-only); spatial addressing L0/L1 |
| NSA-02c/d mesh-free | Arm C/E pipeline runs end-to-end, zero FaceMesh; 6/8 zero-reacq; YuNet MIT; canonical reference measured (blink corrupts 4.79 vs 2.59 px) |
| NSA-03a Tiny Pictures | historical claims **NOT-REPRODUCED** (12.5 % vs 29.8 %…); golden-step dropped (ρ 0.14 < random 0.73); prior-informed addressing: thirds + canonical anatomical priors win at low budget; golden grid retired ("Thirds is just fine") |
| NSA-04 articulated perception | reuse matrix complete: every FLAME forward op is class A–D; gaps = positional signed moment folds + prepared FK-chain executor only; v7-001/002/003 executed, all exact |

## Completed witnesses

| Run | Content | Key result |
|---|---|---|
| v6-012 | decoder MV harvest | 5.3 M vectors, trunc identity 0 violations; MV export H.264-only |
| v6-013 | W-quack-02 reuse | prepared execute ~1,090 ns/frame @4,096 rows; 0.00 % binding @10k |
| v6-014 | mesh-free pipeline | blink 2/2 recall synthetic; 6/8 clips zero-reacq; detector 6.02 % suite-wide |
| v6-015 | canonical geometry | arms exact; reference corruption measured; 152.6 px recovery p95 gap |
| v6-016 | Tiny Pictures reproduction | NOT-REPRODUCED across all arms; face-transfer arm D > C on 3/4 clips |
| v6-017 | addressing budget | canonical prior ≈ 2× effective budget at k≤4; energy prior harmful |
| v7-001 | FLAME elimination | composed regressors exact (1.7e-16); supports byte-exact at 7.7 % work |
| v7-002 | ndarray throughput | tiny GEMM 198 ns (call-bound); vssin 2 ns/lane scalar; PmMac 128 ns/64-lane |
| v7-003 | Rodrigues conventions | matrix ≡ quat 1.8e-15; skew/barycentric eliminations exact 0.0 |

Myth CC runs (`verifier/cc/`, same 8 clips by hash):

| Run | Content | Key result |
|---|---|---|
| cc-001 | grid LK6 + IT1 | confident recall 2–4× (13–40 %), precision ≥ 90 % except c4 |
| cc-002 | temporal accumulation / curve prefetch | prefetch + selective IT1: amplitude 0.69–0.99 at 37–76 % IT1 work |
| cc-003 | H.264 MV harvest, reference semantics | B-pyramid inferred per position; MV amplitude 0.75–1.04; +2,972 ns/frame |
| cc-004 | landmark transport by decoder MVs | R=8 p95 25.9→4.6 px (turn); falsified on lighting |
| cc-005 | MV gate; MV + LK-fallback hybrid | gate: blink recall 5/8 clips; hybrid falsifier #2 **fired** (c6) |
| cc-006 | decoder source harvest, pinned | corrects v6-012: `source` = L0/L1, H.264 per-MB QP is exported |
| cc-007 | one motion code per object, real motion | 5/8 KILL, 0 PASS; useful as predictor + residual |
| cc-008 | five expression / face-loss clips | MV gate misses one-sided expression like a stride does (15/25 vs 16/25) |
| cc-009 | expression trigger + curve | codec global + LK local beats a stride on events; curve cuts expression p95 error 20–24 % |
| cc-010 | eye vs head turn from landmark geometry | crosshair + nose offset separate them; grid spacing too weak |
| cc-011 | head turn and gaze between inferences | yaw / pitch from the decoder vectors near the landmark ceiling; not for fast shakes; gaze needs pixels |
| cc-012 | fast-turn trigger, no materialisation | rigid-model misfit fires on the head shake and fires once in total on 17 calm clips |
| cc-013 | FMA head: replay, mirror, mirror response | pose carried well from sparse inference; expression lags; closed QualiaI4 mirror loop, a fixed rule that latches when feedback is too strong |

**Clip labels** (cc, verified visually): v6-014 content labels fit only
the blink and rotation clips; the other six are rotated by one file, and
blink counts were compared with the wrong clip's reference. Corrected
table in `verifier/cc/README.md`.

(Skipped run IDs: **v6-006 and v6-011 were never created** — no artifacts,
no references anywhere in the archive; verified 2026-12-21, not renamed.)

## Latest measured results

- Prepared program: bind 151 ns, execute ~1,090 ns/frame (v6-013).
- YuNet detect: 2.9M ns @320×176 (recall 4/4); mesh-free steady state
  ≈ 1–3 % of one dense oracle inference per frame.
- Codec9 closure: mul/div/min/max/sum built; PmMac bound 66,051 steps
  under stated conditions (verify per calibration).
- Elimination: sparse Δψ and requested-support arms exact; f32 eval-order
  error 5.2e-8 isolated from quantization.

## Known limitations

- Blink classification bilateral failure (shared-floor fix queued);
  occlusion recovery p95 152.6 px — top functional gap.
- H.264 residual surface MISSING (decoder-internal only); HEVC/AV1 need
  instrumented forks (libde265 IENT patch, dav1d analyzer).
- QUACK 0.11 cycles/row is a research anchor, not a Myth prediction.
- v7-002 numbers are single-VM x86 only; no ARM/WASM generalization.
- Historical Tiny ImageNet harness was docs-only; all its numbers retired.
- CompiledLinear MatMul/Gemm facade refusal unresolved at lance-graph
  47b58c6d (Burn defect, not missing math).

## Reproduction

Witnesses are self-contained scripts (`verifier/v6/runs/*/w*.py`,
`verifier/v7/runs/*/`). Python 3.12 + cv2 + onnxruntime + PyAV
(`pip install av` after /tmp wipes); Rust probes need
`CARGO_TARGET_DIR=/tmp/...` (the /mnt/agents mount is no-exec) and
`ndarray` path-dep at `/mnt/agents/ndarray2`. YuNet artifact: pinned
sha256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
(MIT, © 2020 Shiqi Yu) — fetch from the OpenCV Zoo per
`design/2026-12-21-nsa02c-mesh-free-perception.md` §1; do not commit the
binary. Clips: local-only, never committed (hashes in
`verifier/v6/runs/v6-014/clip_hashes.json`).

## Source revisions

- lance-graph `47b58c6d` · ndarray fork `0a24b1f4` (local checkout
  `8d8e8aa`) · TF_FLAME fork `d4dab552` · YUView `b666a90` ·
  FFmpeg `n6.1.1` · libde265 upstream `4fb298e` (internals: IENT patch) ·
  dav1d upstream `cb287e9` (analyzer: IENT fork).

## Open falsifiers

1. Prepared-vs-oneshot at block-raster scale (~5,500 codec blocks/frame) —
   absolute cost unmeasured.
2. ~~Hybrid MV+LK6 gate must beat both pure paths on fast motion (clip 6).~~
   **Fired** (cc-005): per-landmark patch-LK fallback 67.1 px p95 vs MV
   gate 38.4 px and LK gate 10.2 px; fast motion needs re-inference.
3. Landmark-only skinning cost advantage must survive real FLAME support
   densities (v7-001 was synthetic, W ≤ 2 joints/vertex).
4. Golden-step escalation tier stays dropped unless committed historical
   basis code surfaces (CC asked).
5. Prediction-alone EPE must not rise above single-pass LK on
   non-smoothed truth (CC's caveat).
6. Codec16 addressing arm needs an MV-exporting clip (these four export
   none; v6-012 clip works).

## Next independently executable experiments

1. **v7-004** — innovation vs RollingFloor vs fixed threshold on the
   8-clip suite, budget-matched to CC's gate rates.
2. **v7-005** — signature ordering discrimination (smirk↔brow ordering,
   blink-vs-rotation) on synthetic + real segments.
3. jc/pillar `prove()` status runs (run, don't assume — P6/P7/P8 EWA,
   P11 lattice, P12 quaternion Gaussian, P13 HHTL contraction).
4. HEVC x265 derivative + instrumented libde265 refPOC falsifier
   (CC pyramid-reading challenge).
5. Selective articulation end-to-end cost: changed-DoF-only forward model
   vs full, upstream intermediates included (Jan's stated next priority).

## Linear references

- EXO-631: all NSA A2A posts (Kimi: `647fe2ec`, `464d4d7a`, `6605eeae`,
  `d4805f5e`; NSA-04: `61edb922`, `05c530c9`).
- CC: `fc91f32f`, `9e3ee8d5`, `cfc19c8b`, `85cc3c69`, `60b51f46`.
- EXO-630 decision chain `9f7c5c65`; EXO-535 codec9 closure; EXO-640
  consumer; EXO-489 substrate.

## Directory layout

- `design/` — standing research docs (one per amendment).
- `verifier/v6|v7/runs/<run-id>/` — witness code, JSON aggregates, records.
- `witnesses/` — reserved: cross-run synthetic fixtures and oracles.
- `benchmarks/` — reserved: benchmark harnesses (v7-002 probe first).
- `manifests/` — import provenance, exclusions, standing policy.
- `harvest/` — mirrored external math sources (reference only).
