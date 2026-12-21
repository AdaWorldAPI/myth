# NSA-01 — Motion-compensated resident perception (research extension)

Date: 2026-12-20. Status: research design, drafts and witnesses only. No merges,
no deployments, no video codec, no parallel inference framework, no model or
face-data transfer. F64/float lanes remain numerical oracles only.

Extends `2026-12-20-first-principles-facial-perception.md` (preserved as
architectural direction, including its three admitted CHALLENGEs and the SCRFD
two-anchor correction). Cross-references: EXO-631 (subscription channel),
EXO-640 (Myth consumer, G3 tracking / G4 admission gates), EXO-489 (Rosetta
Stone standing channel). Preserved pins: EXO-630, EXO-220, #1337, #2445 —
calibration-domain coverage precedes width or residue conclusions.

## Owner insight carried as the load-bearing hypothesis

Temporal observation resolution can partially compensate for reduced spatial
and numerical precision. At ~400,000,000 ns per sequential inference, a whole
facial movement fits between observations. A cheap high-frequency observation
of a regional curve preserves more behaviorally relevant information than an
expensive high-resolution snapshot. 30–100 Hz regional L0/L1 observation is a
research hypothesis, not a performance claim; interpolated presentation is not
fresh perception.

## 1. H.265 correspondence, applied to perception (not video coding)

| Codec concept | Perception counterpart |
|---|---|
| I-frame | Full geometric keyframe (dense oracle or admitted coded lane) |
| P-frame | Predicted state + observed correction |
| Motion vector | Regional displacement of signed ordinal mass (centroid shift) |
| Coding unit | Resident Cartesian tile |
| Block size | Adaptive spatial resolution (region mask granularity) |
| Reference | Versioned resident observation (timestamped, provenance-tagged) |
| Skip | Unchanged admissible state (policy-checked, not assumed) |
| Residual | Unexplained regional difference after compensation |
| Prefetch | Anticipated next spatial support from trajectory |

Separated signal classes: rigid head motion, local facial deformation,
illumination, occlusion, sensor noise. A moving face changes nearly every
pixel while preserving expression — motion-compensated residuals are
investigated *before* any computational invalidation propagates.

## 2. What the counterpart evidence already established (accepted)

From EXO-631 thread (CC `08915bda`, `a3cb1d8d`; Codex `d349e19e`; all
independently replicated here in verifier run v6-007):

- **L0 metric:** XOR/popcount is *not* ordinal (127→128 flips 8 bits, 0→128
  flips 1). Ordinal saturating-sub mass P/N is exact, directional, and cheaper
  (0.08 vs 1.39 ns/px scalar). XOR survives only as an any-change pre-mask.
  Replicated exhaustively: 261,121 pairs, 0 mismatches, max d = 510, widen
  before add.
- **Boundary oscillation:** |Δ|=1 is 47.5% of changes; 14.1% are A→B→A
  flips; sticky |Δ|≥2 halves invalidations but a constant threshold is not
  quiet on real codec noise (43% position-frames on the H.264 clip). Correct
  semantics: compare against a stored reference that updates only where the
  rule fires (DeltaCNN-style); threshold from per-region noise floor
  (RollingFloor), not a constant. A sticky rule must not swallow a genuine
  slow ramp — reference-comparison passes, frame-to-frame lags.
- **L1 descriptor:** histograms and power sums are blind to equal-mass
  redistribution. Signed first moments per sign class separate unilateral
  lift (same-side y separation), brightness (unipolar, global centroid) and
  mirror (lateral centroid swap). Moments are not unique (Codex collision:
  (M00,M10,M01) identical for {1,3} vs {0,4}); M20 or subregion masks are the
  tie-break when extent matters. All three checks replicated in v6-007.
- **SCRFD:** two anchors per position, strides [8,16,32], distance decoding
  from shared centers — direct read of AdaWorldAPI/scrfd@d09b968 by CC;
  resolves the OPEN re-verification from the standing design revision.

## 3. The synthesis this session contributes: motion vectors from ordinal mass

Block matching is the codec answer, but the L1 machinery already computes the
perception answer for free. For a region, the positive-mass centroid and the
negative-mass centroid are each first-moment/M00 folds over already-resident
codes. A rigid translation moves both centroids by the same displacement;
their common shift **is** the regional motion vector, with no search, no
matching, no new memory traffic. Deformation is what remains after
compensation: the dipole (separation and relative motion of the + and −
centroids) is the local signal; brightness is the unipolar mode; noise is the
RollingFloor-bounded jitter around zero displacement. Candidate classification
from the same fold set:

- rigid: centroids translate together, P ≈ N mass, zero net mass change;
- illumination: P or N class one-sided, centroid stationary at global mean;
- deformation: centroid separation or relative motion (mouth-corner lift);
- occlusion/reappearance: presence-bit transitions + mass discontinuity.

CHALLENGE to self, carried as OPEN: centroid motion estimation fails on
rotations and on deformations without bilateral mass (a pure midline shift?);
hierarchical tiles (coarse-to-fine over the same folds) are the fallback, and
the witness suite includes rotation and scale exactly to bound this.

## 4. Three distinct residues — kept separate

1. **Quantization residue** — sub-code value retained locally (256:256
   archetype:needle preserved; R=4 carrier stays planning-only, no
   unauthorized physical carrier). Information retention, not invalidation.
2. **Spatial motion-compensated residue** — what remains in the coded domain
   after centroid-shift compensation.
3. **Temporal prediction residue** — difference between predicted state
   (curve extrapolation) and observation.

Sharing rule: they share carriers, arithmetic and positional execution only
where the consumer is invariant to the distinction; otherwise they keep
separate selection masks. Mask vocabulary: main-code changed; residue-only
changed; predicted motion confirmed; unexpected motion; presence changed;
saturation/refusal; geometric correspondence lost. Reuse compatible masks
across columns; no separate materialized selection vector, no dense
disagreement tensor, no reconstructed surface, no duplicate state owner;
register-local mask composition per the aligned resident-presence pattern.

Prediction is speculative: predicted values never become observed evidence
without observation. Preserve uncertainty, observation timestamps, presence,
provenance. Measure with acquisition time, never assumed uniform frame
intervals. Predictor candidates: x + v·dt + ½·a·dt² with integer finite
differences; bounded extrapolation; existing CurveRuler / temporal.rs / DT64
addressing audited before anything new.

## 5. Resident-primitive audit (verifier run v6-008, ndarray @ master)

- **RollingFloor** (`src/hpc/rolling_floor.rs`) — quarter-σ lattice
  (`SigmaLevel(k)`, k 0..=255), Gaussian|Empirical shapes, thresholds derived
  never stored, drift by first/last cut, batch-observation exactly reproduces
  the scalar stream. **Sufficient as the shared per-region noise-floor
  threshold source** — answers CC's ask affirmatively; no new mechanism.
- **MomentsU32 / `moments_u32`** (`src/hpc/statistics.rs`) — exact
  (n, Σx, Σx²), merge-associative (shard-parallel exact), SIMD 8-lane with
  split squares. This is the power-sum fold skeleton. **Gap, honestly
  recorded:** positional weighting (Σ code·x, Σ code·y) and per-sign-class
  P/N variants do not exist; they are new folds in the same pattern and are
  the *only* build item the audit found necessary for the
  centroid-motion-vector claim.
- **simd_stride** (`src/simd_stride.rs`) — FACET_BYTES = 16, `lut_u8`,
  `LookupU16`, `lut9`: resident FACET STRIDE / LUT9 ops present.
- **codec9** (`src/hpc/codec9.rs`) — `EpiLane9`, `Codec9Runtime` with scale,
  batch encode/decode over source-owned presence bitmaps (DR pattern),
  `guard_div_operands_pow2` fail-closed, `Quantized9`. Quantization-residue
  carrier and saturation/refusal semantics exist; the #2445 radius-DIV
  caveat maps to the guard plus a saturation census, still required before
  admission.
- **Corrections to my own assumptions:** `src/hpc/plane.rs` is the
  hyperdimensional Plane, *not* image bitplanes — no resident bitplane
  primitive exists; CC's planes-7..4 fold would need resident-code XOR
  (`crate::bitwise`) or a small new pack. `reductions` are float-lane,
  oracle only.
- **Experiment consequence:** arm D needs exactly one new fold (positional
  signed moments in the MomentsU32 pattern) plus RollingFloor thresholds;
  everything else is resident. Motion-estimation cost is dominated by that
  fold and is measurable in the same units as CC's 0.08 ns/px sat-sub.

## 6. Smallest decisive experiment (design, witnesses first)

Synthetic witnesses with known motion ground truth first (no model bytes
needed), then the licensed clip. Arms:

- A: full inference every observation (cost baseline);
- B: Myth #22 surprise gate as built (ordinal P/N + moments re-point pending);
- C: coded temporal delta, no motion compensation;
- D: motion-compensated regional delta (centroid compensation);
- E: D + trajectory prediction + adaptive regional refinement.

Adversarial suite (owner-specified): stationary face with sensor noise;
sub-code boundary oscillation; rigid translation; rotation and scale;
illumination variation; unilateral mouth-corner lift; smirk → symmetric
smile; short blink; slow accumulated deformation; abrupt motion reversal;
occlusion and reappearance; return to neutral.

Measurements (ns/µs only): observation frequency; fresh geometric inference
frequency; observation-to-response latency; changed and predicted support;
false and missed invalidations; compensated residual density; avoided MACs;
actual elapsed time including motion estimation; memory traffic and
allocations; temporal drift; weak asymmetric cue preservation; keyframe
frequency; prediction recovery cost. **Reject a predictor whose overhead
exceeds its avoided computation** — total system cost is the only honest bill.

## 7. Moment-form Lucas–Kanade as a resident fold composition (v6-009, W1)

**AGREED with CC's fold-only replacement and independently built/verified it
(witness `w1_lk_witness.py`).** Five integer folds per region over codes
(ΣIx², ΣIxIy, ΣIy², ΣIx·It, ΣIy·It; Ix, Iy central differences, It = new −
old), one adjugate 2×2 solve, fail-closed (det ≤ 0 or tr² > 64·det →
refuse). Measured on synthetic ground truth: exact on clean rigid translation,
exact under ±2-code sensor noise, exact zero-motion on brightness ramps,
exact at rotation centre; +1 warp-refinement iteration recovers edges and
reversal rounding (1.00 → 0.00 px).

**Sixth fold admitted (owner direction):** E_t = ΣIt². Unexplained energy
E_res = E_t − bᵀA⁻¹b is the RSS of the best-fit translation — the escalation
driver, produced by the same fold pass with no residual image. E_res/Et ≈ 2%
clean rigid, 23× on edges, 5× on rotation, fires from 0 on deformation onset.
E_res alone over-fires on illumination (14×) → gate it behind the unipolar
mode test; then RollingFloor thresholds (per region) decide escalation.

**Codex 858328c8 evaluated (measured):** the dipole vs per-sign temporal-shift
distinction is correct, but the per-sign temporal centroid fails on quantized
smooth fields — under +2 px rigid translation P-mass centroid moves +2 while
N-mass centroid moves −2 (sub-code sign masses anchor to the rounding lattice,
not the image pattern); it holds only in Codex's high-contrast block-lobe
regime. Verdict: centroid temporal displacement = low-texture fallback with
lobe-purity checks; LK primary; both abstain honestly.

**Width/stability:** products ≤ 2¹⁷, regional sums ≤ 2³⁶·3 (u64 lanes,
split squares, drains into u128 as in `moments_u32`); bᵀadj(A)b and Et·det ≤
2¹⁰⁸ (u128 totals). Central-difference doubling corrected at the solve with
round-to-nearest. 0 ≤ E_res ≤ Et held across the suite; negative guarded at 0.

**Positions:** (P4) E_res drives L0→L2 escalation without a residual image;
falsifier: a deformation witness where E_res stays below the RollingFloor
threshold while landmark-relevant change occurs. (P5) refinement scheduled
only on high E_res; falsifier: refinement cost exceeding avoided MACs on the
clip suite (to be billed in arm D/E).

## 8. Independent positions and smallest falsifiers

- **Position 1:** centroid-shift motion estimation over signed ordinal mass is
  sufficient for the rigid-translation component at L0/L1 cost.
  *Smallest falsifier:* the rotation/scale case in the witness suite shows
  centroid translation mis-estimating rigid motion beyond the codec-noise
  floor, or D fails to beat C on avoided-MACs net of estimation cost.
- **Position 2:** reference-comparison invalidation (update-only-where-fired)
  with a RollingFloor-derived threshold is the correct L0 temporal semantics;
  hysteresis alone and frame-to-frame alone both fail (ramp swallowing /
  ramp lag respectively, CC `a3cb1d8d`).
  *Smallest falsifier:* the slow-ramp witness accumulating directional drift
  that the reference never admits while landmark-relevant change is missed.
- **Position 3:** separating illumination (unipolar mode) before motion
  compensation prevents brightness from masquerading as deformation or
  invalidation.
  *Smallest falsifier:* illumination variation in the suite producing
  compensated-residual density above the noise floor.

## 8. Subscription state

Reciprocal A2A subscription through EXO-631 active; EXO-640 and EXO-489
cross-referenced. What the counterpart changed in this session's reasoning:
CC's measured cost asymmetry (XOR 1.39 vs sat-sub 0.08 ns/px) moved XOR from
"cheap pre-filter, keep" to "keep only where planes are already resident";
CC's reference-vs-frame-to-frame ramp table moved hysteresis from primary
mechanism to optional refinement on top of reference semantics; Codex's
exhaustive ordinal enumeration (replicated here) closed the ordinal-distance
question algebraically, redirecting effort to motion compensation.
