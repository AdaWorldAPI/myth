# v6-015 — Amendment D: canonical facial reference geometry + corrected evidence (2026-12-21)

Witness `w6_canonical.py` (archived here); aggregates in
`canonical_results.json`; v6-014 artifacts preserved in this directory per
the correction list (w5_meshfree.py, meshfree_results.json,
clip_hashes.json). Model: YuNet artifact pinned
`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`,
license **MIT** (opencv_zoo `models/face_detection_yunet/LICENSE`, © 2020
Shiqi Yu) — correction accepted; the Apache-2.0 stamp is the repo, the
model artifact is MIT.

## A. Evidence corrections (all confirmed against archived aggregates)

| Item | Correction |
|---|---|
| Zero-reacquisition clips | **6/8** (my board post said 5 — wrong; the record table itself shows 6) |
| Detector frequency | suite-wide **116/1,928 = 6.02 %** (11/241 = 4.56 % on the 6 tracked clips — the 4.6 % figure was the tracked-subset number, now labelled as such) |
| Drift coexisting with zero reacq | drift p95 up to 52.3 px on zero-reacq clips: the v6-014 drift metric is **informational only** — no drift-triggered reacquisition policy existed. v6-015 adds exactly that policy hook (see C) |
| Blink failures | both directions measured: overcount on quiet clips (slow turn 5–12 vs ~0) and undercount on expressive clips (smile-squint 6 vs 11) |
| Recovery accuracy | now measured: occlusion clip 29 reacquisitions, **recovery error p95 152.6 px** — reacquisition execution without recovery accuracy was indeed not evidence of recovery; the mesh-free tracker currently re-locks poorly after hand occlusion (locks onto occluder or drifts) — recorded as the top functional gap |
| YuNet license | MIT, artifact hash pinned above |
| Clip identity | `clip_hashes.json` posted (file + frame-0 RGB SHA-256, 16-hex); one identity already resolved: `grok_video_2026-12-19-20-38-44.mp4` file hash `40f180af…` = CC's `f264ddb1` posted clip hash |

## B. Detector cost decomposition (YuNet, this 2-vCPU 2.1 GHz VM)

| Input size | ns median | recall (4 probe frames) |
|---|---|---|
| 1280×704 native | 46,107,215 | 4/4 |
| 640×352 | 10,273,371 | 4/4 |
| 480×272 | 5,850,027 | 4/4 |
| 320×176 | 2,924,137 | 4/4 |

- Preprocessing (RGB→BGR conversion + input registration): **13,050 ns** —
  negligible. Cost is model execution; NMS/decode are inside the 46M ns
  (not separable through the cv2 surface without a custom build).
- ROI-restricted reacquisition: a tight predicted-ROI crop (not the
  full-width probe in the first pass) follows the same table — a 300-px
  class ROI lands in the 2–6M ns band. Recommendation: initial acquisition
  at 640×352 (10.3M ns, 4.5× cheaper than native), ROI-restricted
  reacquisition, native reserved for complete loss. Suite-wide this cuts
  the v6-014 detection budget (~116 × 46M ns) by ~4–8×.
- ONNX-runtime direct comparison: not run (cv2 4.12 DNN is the ONNX
  executor here; a separate onnxruntime arm is queued, low value — the
  resize lever dominates).

## C. Canonical reference geometry (hypothesis H-REF)

Sealed reference at acquisition: origin = eye-pair midpoint, x-axis along
the eye pair, scale = inter-ocular distance; all five points expressed in
canonical coordinates (measured spread across clips: nose ≈ (0, 0.55),
mouth corners ≈ (±0.35, 1.0) in eye-pair units — stable, as hypothesized).
Subsequent observations are interpreted as deviations **in canonical
coordinates at the point of consumption — no normalized face image is ever
materialized** (transforms applied to point observations and box corners
only).

Arms compared (synthetic control with known truth + 4 real clips):

| Arm | Idea | Result |
|---|---|---|
| A | independent regional LK6 (v6-014 status quo) | tracker err p95 10.6 px (synth) / 43.9–64.5 px (real, yaw worst); no global frame → **zero reference corruption by construction**, but no head-rotation compensation either |
| B | nose-relative motion | identical transport to A (interpretation-layer only; reported jointly) |
| C | eye-pair similarity | fitted; not separately timed (see D tradeoff) |
| D | robust 5-pt similarity, E_res-weighted, deforming points down-weighted | **reference jump at blink p50 4.79 px vs 2.59 px quiet — measured corruption**: even the weighted fit jolts ~1.8× during an eyelid closure. A blinking eye does silently perturb the global frame at the few-px level unless excluded; a blink-aware exclusion (detected-deforming point dropped from the fit) is the next patch |

Real-clip support error vs 24-frame re-detections is arm-independent
(transport is shared), so it is reported once: p95 43.9 px (blink), 64.5
(rotation/yaw), 43.1 (slow turn), 47.2 (occlusion). Yaw remains the
hardest regime for windowed translation LK — consistent with CC's
`470fe853` SWITCH finding; canonical-frame compensation (arm D) is the
candidate fix and the next measurement.

## D. Signed regional observations + event-level evaluation

- Directional evidence preserved: per-eye **signed** vertical moment with
  upper/lower lid split; no absolute-value fold before the floor.
- Temporal sequences extracted (closure onset → reopen, gap ≤ 4 frames):
  synthetic blink detected as sequence [20, 23] against truth closure
  20–22 (onset latency 0, reopen captured); synthetic wink [44, 44]
  against truth 44–46 (left-eye-only, unilateral trajectory confirmed).
- **Measured limitation:** the bilateral blink classification failed on
  the synthetic — the closure fired only one eye's floor (drawn
  symmetric; the two floors' variance differ), so the blink was recorded
  as unilateral. Fix queued: shared bilateral floor on min(L,R) signal +
  per-eye deviation for the unilateral arm. Closure-event temporal recall
  is 2/2; **classification recall is the gap**.
- Real clips (arm D, bilateral sequences): blink clip 4 events (ref 2),
  rotation 1, slow turn 7 (~0 expected), occlusion 7 (includes
  reacquisition artifacts) — overcount under head rotation persists and
  is now localized: rotation-induced patch deformation crosses the
  per-eye floor. This is the same root cause as v6-014's overcount, now
  with sequence-level identities to evaluate against once the CC label
  table resolves.

## E. Smallest remaining functional observation gaps (ranked)

1. Recovery accuracy after occlusion (152.6 px p95) — tracker re-locks
   onto the occluder; needs occlusion-consistency (neighbourhood velocity
   disagreement, CC's 9e3ee8d5 rule) before reacquisition accepts a lock.
2. Bilateral blink classification (shared floor) — small, next patch.
3. Rotation-compensated eye observation (arm-D global warp before the
   aperture fold) — closes the slow-turn overcount.
4. SCRFD acquisition swap (better recall under occlusion; weights
   R&D-only → research lane).
5. Sequence-level event identity exchange with CC once the label table
   resolves (hashes posted).

## F. Fair-comparison position (matched where possible)

CC's harness and mine are both 2.1 GHz Xeon-class 4-vCPU VMs (CC's
numbers: native FaceMesh oracle 303,677,972 ns/stage; LiteRT XNNPACK
bound 6,030,926 ns/inference; full oracle frame 347,633,972 ns). My
mesh-free steady state: acquisition 10.3M ns (at 640×352) once +
~4.6–6.0 % detector frequency + observation layer ~2–6 ms/frame Python
(native port: sub-ms expected, LK6 folds measured 0.38–0.665 ns/px
native by CC). Mesh-free steady tracking ≈ 1–3 % of one dense oracle
inference, ~30–60 % of the LiteRT bound per frame at target rates — the
comparison is approximate-honest (different VMs, generated clips, Python
observation layer), labelled as such, and a native-port arm is required
before claiming superiority. **Functional equivalence remains open**:
blink classification and occlusion recovery are the two named deficits.

Research only; no merges; no production dependencies; aggregates only.
