# NSA-02 Amendment C — Independent mesh-free facial perception (2026-12-21)

Standing research draft. Owner: Kimi. Consumer: Myth / EXO-640. First
executed witness: verifier v6-014 (`w5_meshfree.py`, `meshfree_results.json`).
Research only; aggregates only; model bytes local; ns/µs only.

## 1. Alternative-model census (source-pinned; §5 of the brief)

| Model | Source pin | License | Size / params | Output | Executed here? |
|---|---|---|---|---|---|
| **YuNet** (face_detection_yunet_2023mar) | opencv/opencv_zoo `main` @ 2026-10-20 fetch | Apache-2.0 | 232,589 B onnx | box + **5 points** (eyes, nose, mouth corners) | **YES — v6-014, 45–66M ns/detect on 2-vCPU 2.1 GHz** |
| SCRFD (fork) | AdaWorldAPI/scrfd `d09b968` (CC-verified L40–63: 2 anchors/position, strides 8/16/32, 5-kps distance decode) | fork config; InsightFace weights R&D-only | SCRFD-2.5G class, ~2.5 MB | box + 5 kps, better accuracy/recall than YuNet | not yet — candidate to upgrade Arm C acquisition |
| FaceONNX | FaceONNX/FaceONNX `main` @ 2025-12-19 | MIT | NuGet bundles weights | detector + 5 kps + face embeddings | no — .NET primary; ONNX extractable |
| PFLD | guoqiangqi/PFLD `master` (original; polarisZhao mirror gone) | **no license on code/weights** — blocker | ~2.1 MB, 106-pt | dense-ish 106 landmarks | blocked on license; 106-pt is Arm D material only |
| BlazeFace (short range) | MediaPipe bundles, Apache-2.0 | Apache-2.0 | 128×128 input, single-shot | box + 6 kps | not executed (mediapipe not installable here); known-strong on embeddables |
| OMZ landmarks-regression-retail-0009 (5-pt) / facial-landmarks-35-adas-0002 | open_model_zoo 2022.1 storage | Apache-2.0 | 0.75 MB bin | 5 / 35 points | **blocked**: mirrors serve IR only, `.onnx` 404 (download.01.org 404; storage.openvinotoolkit.org SPA shell); would need openvino runtime or IR→ONNX conversion |
| Lightweight eye-state / AU models | (survey continues) | — | — | per-region blink/AU | next harvest pass |

Census lessons: the 5-point localization head is a **standard,
license-clean commodity** (YuNet, SCRFD, FaceONNX, BlazeFace, OMZ-0009) —
Arm C's acquisition+support layer is not research-risky. Dense 106–478 pt
models carry license or accuracy weight (PFLD unlicensed; FaceMesh
MediaPipe-oracle-only by contract). Codec/substrate ports come **after**
task performance is established (brief §10: ordinary runtime first).

## 2. Executed arms status

- **Arm A (dense reference):** CC-owned measurements; used only as board
  contract (blink counts per clip), not re-run.
- **Arm B (amortized dense):** CC-owned (9e3ee8d5 transport, gates) — the
  principal competitor; per-frame FaceMesh at 125M ns class cost vs the
  mesh-free observation layer below.
- **Arm C (minimal acquisition):** **EXECUTED (v6-014).** YuNet + 5-point
  supports + LK6 transport. Zero FaceMesh.
- **Arm D (sparse landmarks):** not started; YuNet 5-pt may already
  saturate the functional contract; ablation deferred until Arm E's
  failures name the missing points (governing principle).
- **Arm E (regional perception):** **EXECUTED (v6-014)** — lid8 aperture,
  mouth openness/asymmetry proxies, E_res; measured limitations below.
- **Arm F (coded resident):** v6-013 (prepared reuse) + v6-009/v6-010
  (folds/pipeline) already establish the substrate half; Arm E→Arm F
  lowering is the port step, after the functional gaps close.

Key independence: v6-014 used **zero** dense-FaceMesh outputs for
initialization, region construction, placement, tracking, fallback,
reacquisition or calibration. FaceMesh appears only as CC's offline
oracle counts.

## 3. Measured results (v6-014, full detail in the run record)

- Synthetic control: **blink event recall 2/2, FP 0**, drift p95 4.6 px.
- Real 8-clip suite: clean tracking (0 reacq) on 5/8 clips; occlusion
  recovers via 26 honest reacquisitions; detector frequency 4.6 % on
  tracked clips; wall 4.7–8.6 ms/frame (Python, 2 vCPU).
- **Limitations, measured:** blink overcount on real clips (4–7 events vs
  reference 2–11 — small-window translation LK cannot isolate eyelid
  deformation under head rotation); wink rule un-gated (noise 6–30/clip);
  YuNet dominates cost whenever it runs (45–66M ns).

## 4. Minimal observation contract (deliverable 4, v1)

| Facial property | Required measurement | Ladder level |
|---|---|---|
| face presence, acquisition | detector box | L0 |
| screen-space tracking | LK6 transport of 5-pt supports | L1 |
| eye-region localization | eye kps → boxes | L2 (5 pt suffice) |
| blink (bilateral) | lid8 aperture + bilateral floor co-fire | L3 |
| wink (unilateral) | same + relative-motion gate (eye − nose warp) — MISSING | L3 |
| mouth open/close | mouth |Iy|/|Ix| dominance | L3 |
| mouth-corner asymmetry | signed x-moment balance | L3 |
| onset/reversal | per-region temporal folds (RollingFloor + curve prefetch, CC cfc19c8b pattern) | L3 |
| recovery/reacquisition | LK refusal policy + detector | L0/L1 |
| expression coefficients (52) | NOT YET — candidate: sparse regional → subset regression (Arm D/F addition only if function demands) | L4 |

## 5. Cost decomposition (v1, this VM, ns)

- Acquisition (YuNet): 45–66M ns/run, 4.6 % frame frequency → ~2.4M
  ns/frame amortized on tracked clips (~35 % of wall).
- Observation layer (3–4 LK6 folds + moments): sub-ms; ~2–3 % of wall.
- Python overhead dominates the rest — a port artifact, not architecture.
- FaceMesh comparison class (CC): 125,117,948 ns/inference (oracle lane)
  or 6,030,926 ns (LiteRT XNNPACK bound) per dense frame. Arm C/E at
  target rates never pays either after frame 0.

## 6. Prioritized capability gaps

1. **Relative-motion gating** for the aperture/wink rules (eye deformation
   minus nose-reference warp) — unblocks blink precision + winks.
2. **Positional signed moment folds in ndarray** (carried from v6-008) —
   makes lid8/asymmetry substrate-native.
3. **SCRFD swap** for YuNet (better recall under occlusion; R&D-only
   weights → Myth research lane only, license noted).
4. **Temporal curve prefetch** wiring (CC pattern) into the supports.
5. Codec-MV transport of the 5-pt supports for prerecorded sources
   (CC-owned; my carrier analysis in the NSA-02a doc applies directly).
6. Arm F lowering of the whole L1/L3 observation layer.

## 7. Smallest falsifiers

- **Mesh-free thesis:** if (1) doesn't close blink precision to the
  reference counts on the 8-clip suite, small-window translation
  observation is insufficient for eyelid state under head rotation →
  minimal addition is an eye-contour level (Arm D), not dense mesh.
- **Acquisition thesis:** if SCRFD/YuNet recall fails on real (non-Grok)
  recordings at acquisition rates, arms C–F inherit the failure →
  detector upgrade precedes all else.
- **Cost thesis (already falsified once for Python):** if a native port
  cannot hold 3–9 fps Pi-class with ≤1 detect/24 frames, the observation
  layer is not the bottleneck — the detector is; document and re-plan.

## 8. Placement (unchanged from NSA-02 doc + this amendment)

Myth: scheduler/gate consumer + YuNet-class acquisition lane. ndarray:
positional moment folds. lance-graph: dt64 version sealing, transport
relations. Quack: nothing new (v6-013 covers the reuse claim).

## 9. Hand-back to CC (reusable findings)

1. YuNet 5-pt supports + LK6 transport reproduces support tracking at
   4.6 % detector frequency — usable directly in the Myth harness as an
   Arm-C control row against your transport numbers.
2. The mouth-refusal-is-not-tracking-failure policy (v6-014) is a free
   improvement to your reacquisition counters: it removes deformation-
   driven false reacquisitions (39 frames on nod+tilt).
3. Label table still OPEN: my local filename ↔ your clip-number mapping
   must be pinned before event-level comparison (you flagged the same in
   ecf2cb09). Propose: hash the first frame of each clip, post the 8
   hashes, one label table for both sessions.

## 10. Jarvis/Ada note (deliverable 10)

The mesh-free ladder is the perception-side instance of the general
subscription pattern: expensive admission (detector/detector-class model)
establishes a reference frame; resident cheap observations (folds,
moments, relations) maintain it; unexplained residual triggers
reconsideration (reacquisition/reinference). Episodic observation vs
admitted knowledge maps exactly to transported-state vs sealed-reference
version. Transfer note only; no scope expansion.
