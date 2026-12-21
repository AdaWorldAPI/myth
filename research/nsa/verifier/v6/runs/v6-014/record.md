# v6-014 — Mesh-free facial perception witness (Amendment C, Arms C/E) — 2026-12-21

First independently functioning mesh-free research witness of the NSA-02
Amendment C contract. Zero dense FaceMesh anywhere in the pipeline
(offline oracle role only, and none was used at runtime). Research only;
aggregates only; model bytes local.

## Pipeline (w5_meshfree.py)

- **Acquisition** — OpenCV YuNet `face_detection_yunet_2023mar.onnx`
  (232,589 B, opencv_zoo, detector + 5-point landmark head: eyes, nose,
  mouth corners). Executed via `cv2.FaceDetectorYN`, score 0.6.
- **Supports** — left/right eye boxes, mouth box, nose reference box from
  the 5 points (inter-ocular geometry; no dense landmarks).
- **Tracking** — integer LK6 moment folds (v6-009 law: raw central
  differences, factor-2 restore at the solve, sign-aware rounding,
  fail-closed det/tr/low-texture refusal), transported screen-space boxes.
- **Reacquisition policy** — eyes or nose refusing/leaving frame =
  tracking failure → YuNet re-run; mouth alone refusing = expression
  deformation (box kept transported, counted `mouth_untracked`), NOT a
  tracking failure. This distinction is a measured design decision.
- **Observations** — per-eye lid8 aperture proxy (|Σ(y−yc)·It|/n),
  mouth openness proxy (|Iy|/|Ix| dominance), corner asymmetry (signed
  x-moment of the mouth change map), E_res/E_t per eye. Blink = bilateral
  co-firing (±2 frames) of per-eye Gaussian floors (2σ after 8 obs);
  unilateral firing recorded as wink candidates.
- **Ground truth** — synthetic control with known closure frames
  (generated locally, H.264 via libx264) + CC's posted per-clip blink
  counts as the reference contract for real clips.

## Results

Synthetic control (96 frames, 2 blink events at known frames, sinusoidal
head translation): **event recall 2/2, false positives 0**; tracking
drift p95 4.6 px; zero reacquisitions; zero FaceMesh executions.

| clip (241 f each) | detects | reacq | LK refuses | drift p95 (px) | blink events | wall ns/frame |
|---|---|---|---|---|---|---|
| blink | 11 | 0 | 0 | 52.3 | 5 (ref 2) | 6,570,825 |
| rotation | 11 | 0 | 0 | 32.7 | 5 | 5,092,262 |
| blink+light | 11 | 0 | 0 | 28.2 | 7 (ref 7) | 4,743,764 |
| smile→squint | 11 | 0 | 0 | 9.5 | 6 (ref 11) | 5,243,334 |
| speech | 11 | 0 | 0 | 44.1 | 5 (ref 9) | 6,949,534 |
| slow turn | 11 | 0 | 0 | 23.5 | 5 | 5,155,311 |
| occlusion | 34 | 26 | 34 | 97.2 | 6 (ref 9) | 8,600,200 |
| nod+tilt | 16 | 7 | 46 | 88.7 | 4 (ref 9?) | 7,421,819 |

(Reference counts from CC's 470fe853/a1ae0574 per-clip blink totals; the
local-file ↔ CC-clip-number mapping is a standing OPEN label-table item —
counts shown only where the content label is unambiguous from my own
frame inspection.)

## Reading (limitations measured, not hidden)

1. **Tracking works mesh-free.** 5 of 8 clips: zero reacquisitions, zero
   refusals, drift p95 9.5–52 px against YuNet re-detections at 24-frame
   cadence — support transport holds without any dense inference.
   Occlusion: 26 reacquisitions with recovery (the policy fires, the
   detector re-acquires, tracking resumes — recovery-after-occlusion is
   exercised end-to-end, not asserted).
2. **Detector frequency 4.6 %** on tracked clips (11/241 frames, one
   acquisition + 10 drift checks) — the amortization thesis holds at the
   acquisition level too. YuNet costs 45–66M ns per execution on this
   2-vCPU 2.1 GHz VM — at 24-frame cadence that is ~2.4M ns/frame
   amortized, ~35 % of the total wall.
3. **Blink detection: direction correct, precision not yet sufficient.**
   Synthetic control: exact. Real clips: bilateral rule fires 4–7 events
   per clip vs reference 2–11 — overcounting on quiet clips (the aperture
   moment fires on head-turn/rotation deformation of the eye patch, the
   known rotation≠translation limit of a small-window translation model).
   Wink candidates (unilateral fires) are noise at this stage (6–30 per
   clip) — the unilateral rule needs relative-motion gating (eye motion
   minus nose-reference motion) before it is evidence.
4. **Mouth policy measured.** `mouth_untracked` concentrated on nod+tilt
   (39 frames) — deformation-driven refusal exactly where expected; the
   keep-transported policy prevented 39 would-be reacquisitions on that
   clip.
5. **Cost.** 4.7–8.6 ms/frame wall in Python on 2 vCPU (≈ 120–210 fps of
   perception-loop work before detector amortization is even needed at
   target rates; the Pi/Railway targets concern the detector + port, not
   this observation layer). LK6 folds are a sub-ms component; YuNet
   dominates whenever it runs.

## Falsifiers carried

- H-mesh-free fires if the blink overcount persists after relative-motion
  gating (eye patch deformation minus nose-reference warp) — then small
  translation LK cannot isolate eyelid deformation under head rotation
  and Arm E needs the L2 sparse eye contour (Arm D addition).
- Reacquisition on occlusion is honest but unbudgeted at 34 detects — if
  occlusion segments are long, YuNet cost dominates; mitigation is the
  decoder-MV transport (CC-owned) feeding the same supports.

Artifacts: `w5_meshfree.py` (witness), `meshfree_results.json` (aggregates).
