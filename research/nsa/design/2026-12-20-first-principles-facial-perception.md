# First-principles facial perception over lance-graph-onnx / TFLite

Date: 2026-12-20. Status: design brief (draft, no code, no merges).
Scope qualifier carried from EXO-631 / PR #2445: every claim below holds only
for a calibration population that spans the deployment face scale.

## Principle

Start from the observation, not the mesh. The unit of perception is a
**regional expression change** — a bounded spatiotemporal signal over a face
region. Everything is built bottom-up from the cheapest observation that is
already useful, and dense mesh reconstruction is never a prerequisite for any
observation level.

## Observation ladder (bottom-up maturation)

- **L0 — code-domain change map.** Cheapest useful observation: presence +
  ROI + per-region Codec9 delta (`Δcode = c_new − c_old`). Update detection is
  XOR/popcount over packed 9-bit lanes; sub-code noise is `Δcode = 0` and can
  never inflate compute. An expression change is visible at L0 as regional
  code-mass flux — no landmarks, no mesh, no blendshapes.
- **L1 — regional flux descriptors.** Per-region code histograms / flux
  vectors over the 256:256 codec9:residue alphabet, reduced to a small set of
  expression axes (brow, eyelid, cheek, mouth corners). Read directly from
  code-domain statistics; fidelity deliberately reduced.
- **L2 — sparse landmark lattice.** Landmarks harvested from PFLD / MediaPipe
  representations, but computed only inside changed regions and amortized
  (keyframes + `|Δcode| ≥ 1` triggers + receptive-field dilation, per the
  Myth #22 sparse-delta semantics, with the threshold now native: the code
  step is the threshold). Landmarks are *queries into the substrate*, not
  prerequisites.
- **L3 — expression coefficients.** Blendshape-style coefficients as regional
  readouts over the coded substrate, with residue carriers (R=4 stays
  planned-only until authorised) giving sub-code precision where a task needs
  it. Precision is measured in task units (landmark px error, blendshape score
  error, detection IoU) — never raw tensor max error.
- Dense mesh is an optional mature rendering artifact, produced only if a task
  demands it, from L2/L3 state. It is never on the critical path.

## Harvest map (take the math, leave the architecture)

| Source | Harvest | Leave behind |
|---|---|---|
| SCRFD | Multi-scale stride-8/16/32 feature pyramid operators; **two anchors per position** with distance-based (l/t/r/b) box regression; context modules (correction 2026-12-20 per operator reading of `src/scrfd.rs`; direct API retrieval of that file unindexed — OPEN to re-verify) | Whole dense detection pipeline |
| FaceONNX | Lightweight landmark + alignment operators; small-model operator idioms | Packaging, inference-session architecture |
| PFLD | Efficient landmark backbone operators (inverted-residual style), geometry/pose auxiliary heads | Full pre-trained pipeline as-is |
| MediaPipe | Landmark graph topology and blendshape coefficient semantics (task-level units); ROI propagation idea (previous-frame region seeding) | Dense per-frame graph execution, the fused mega-graph |

Rule: an operator is admitted only if it runs on the substrate (Codec9 coded
arithmetic, positional SIMD, guard-div / LUT9 normalization) — otherwise it is
re-derived, not wrapped.

## Substrate commitments (priority order)

1. **Codec9 coded arithmetic.** 256 magnitude codes × polarity; values that
   genuinely leave the substrate (e.g. the radius DIV that saturated) are
   scoped explicitly, not silently.
2. **Residue.** Residue alphabet mirrors the codec alphabet (256:256), so
   sub-code corrections are code-addressable and update detection stays
   uniform (main value or residue — always compare codes, never floats).
3. **Positional SIMD.** Turbovec9 9-bit lanes, packed; change detection and
   flux statistics are vector ops (XOR, popcount, histogram) over lane words.
4. **Temporal amortization.** Keyframes every M calls; between keyframes,
   recompute only cells with `|Δcode| ≥ 1`, dilated by prefix-sum receptive
   fields, MAC-weighted work accounting. Code domain makes the trigger test
   nearly free and noise-immune.

## Fidelity posture

Deliberately reduced initial fidelity is accepted at every level; the ladder
matures only where task-unit measurement shows the deficit matters. Timing in
ns/µs only (ms = failed gate). Calibration spanning the deployment face scale
comes before any width or residue work.

## Constraints

Drafts and PRs only; no merges without Jan. Face-derived inputs and model
bytes stay local to the owning session; board records carry permitted
aggregates, source pins, stable case identities, witness hashes — no model
identifiers or secrets. AGREE/CHALLENGE with evidence on EXO-631. R=4 residue
carrier remains planning-only.

## Revision 2026-12-20 (operator review: AGREE + three CHALLENGEs)

AGREE on the observation ladder and bottom-up maturation; this draft is
preserved as the architectural direction. Deliberate reduced fidelity,
independent investigation, and reciprocal subscription with Myth CC are
preserved. L0/L1 admission is held pending the three challenges below.

### CHALLENGE 1 — XOR/popcount is not ordinal distance

127 → 128 flips eight magnitude bits; 0 → 128 flips one. Raw Hamming weight
over binary Codec9 words cannot be the invalidation metric. Reconciliation
path: keep XOR only as a nearly-free *any-change pre-mask*, and make the
admission decision on the **threshold stack** Myth CC already verified
experimentally — the **directional fold** (sign/polarity crossing, which is
exactly where 127 → 128 lives) and the **multiplicity fold** (how many cells
crossed). Ordinal distance `|Δcode|` with the directional fold applied is the
candidate metric; the experimentally verified folds are the evidence base it
must not regress. OPEN: which fold combination reproduces ordinal distance at
SIMD cost.

### CHALLENGE 2 — sub-code noise can cross quantization boundaries

127.499 ↔ 127.501 oscillation invalidates continuously at negligible
amplitude. Investigation paths, non-exclusive:
- **Codec9 × residue as separate temporal invalidation domains**: a residue
  change is preserved locally (information kept) without automatically
  propagating an invalidation into the coded domain.
- **Hysteresis**: sticky codes — the coded value changes only when the
  accumulated residue crosses a band, not at the boundary.
- **Accumulated directional movement**: repeated same-sign sub-code drift
  admits on sum even when no single step crosses a code.
- **Operator-specific downstream admission**: downstream operators that are
  locally monotone or sensitivity-bounded do not inherit a raw-cell
  invalidation.

### CHALLENGE 3 — regional histograms lose spatial redistribution

Code histograms are blind to mass moving within a region. Investigation:
directional spatial moments over the existing Cartesian positions plus
temporal masks. Audit existing ndarray primitives first: power sums, moment
folds, SIMD stride patterns, resident mask operations — the cheapest witness
reuses what is already resident before anything new is built. Smallest
decisive witness: distinguish a **unilateral mouth-corner lift** from
**brightness variation** and from **equal-mass redistribution** — without
invoking dense landmarks. L1 stays CHALLENGE until that witness exists.

### Evidence obligations carried

- C1: fold-combination comparison against ordinal distance, with CC's
  verified threshold-stack results as the reference.
- C2: a boundary-oscillation case (127.499 ↔ 127.501 class) demonstrating
  which domain separation / hysteresis rule stops continuous invalidation.
- C3: the three-way witness above, run on the prepared clip with verified
  models; aggregates only.
- SCRFD correction: two anchors per position **resolved** — Myth CC direct read of
  `AdaWorldAPI/scrfd@d09b968` `src/scrfd.rs` (fmc=3, strides [8,16,32],
  num_anchors=2, distance decode from shared centers), EXO-631 `3dee637d`.

## Extension

See `2026-12-20-nsa01-motion-compensated-resident-perception.md` — H.265-style
temporal amortization over the ladder, accepted counterpart evidence, the
centroid-motion-vector synthesis, three separated residues, and the smallest
decisive experiment (arms A–E, adversarial suite, total-system-cost bill).
