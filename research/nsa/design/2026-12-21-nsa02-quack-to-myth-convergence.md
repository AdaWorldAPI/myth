# NSA-02 — Myth as a consumer of resident relational perception (2026-12-21)

Standing research draft #2 of 2 (with `2026-12-21-nsa02a-codec-harvest-
spatial-addressing.md`). Owner: Kimi session; CC owns the empirical harness.
Research witnesses only; no merges; no new production dependencies;
R=4 planning-only. All times ns/µs.

## 1. Capability census (source-pinned)

| Capability | Owner (physical) | Source pin | Notes |
|---|---|---|---|
| Face identity / detector state | myth `myth_face_landmarker` (detector.rs, tracking.rs) | myth main `fdb51c5` (CC-reported) | runs once per acquisition |
| Landmark identities + screen coords | myth landmarks.rs + Myth dump | myth main | L2 lattice owner |
| Expression coefficients (needles) | myth blendshapes.rs | myth main | 52 ordinal lanes |
| Execution policy / lanes | myth policy.rs — `Oracle` only | myth main | no admitted fast lane (EXO-630) |
| Codec9 codes, presence law, guard | ndarray `hpc::codec9` | ndarray master (v6-008 audit) | `EpiLane9`, `guard_div_operands_pow2` |
| RollingFloor thresholds | ndarray `hpc::rolling_floor` | v6-008 | quarter-σ lattice; observe_batch exact |
| Power-sum folds | ndarray `hpc::statistics` (`MomentsU32`) | v6-008 | merge-associative, SIMD 8-lane |
| **Positional signed moment folds** | **MISSING** | — | the single ndarray build item (v6-008) |
| Motion folds (LK5/LK6) | research witnesses only (v6-009, CC motionprobe) | this session / CC scratch | not yet in ndarray |
| Quack filter/select/aggregate surface | lance-graph-quack | lance-graph `47b58c6` (main, #2447–#2451 merged) | lowers to mask-risc |
| Mask-RISC IR + executor | lance-graph-mask-risc | 47b58c6 | sel.rs / fuse.rs / exec.rs |
| Resident presence / DT64 versions | lance-graph-dt64 (`dr`, `lane`, LaneBinding) | 47b58c6 | change-plane = live tiles |
| Silver/golden intake | lance-graph-intake | 47b58c6 | property mapping at admission |
| Glove (virtual relational interpretation) | lance-graph-quack bind + glove-parity probe | 47b58c6 | CanonicalBinder pattern |
| QUACK research witness | quack-mult-lab | 47b58c6 | #2447–#2451 |
| Temporal folds / curve prefetch | research only (CC cfc19c8b) | EXO-631 | no temporal.rs owner in perception path |
| Decoder MV evidence | FFmpeg side data (prerecorded H.264) | v6-012 | see Amendment A doc |

## 2. QUACK→Myth correspondence table

Claim classes: VERIFIED (measured, replicated), MEASURED (one side),
DERIVED, MISSING, CONTRADICTED.

| #2447–#2451 finding | Myth workload | Class | Evidence / gap |
|---|---|---|---|
| Multiplicity without dense materialization (three answers: support / witnesses / bag multiplicity) | motion evidence multiplicity: how many observations support a region's motion; contradictory evidence count | VERIFIED for the abstract pattern (quack-mult-lab `three_answers.rs`, DuckDB oracle); MISSING for motion values — current motion folds are per-region scalars, not relations | needs the MV relation carrier (Amendment A §2) |
| "16 landmarks reading the same codec block ≠ 16 independent observations" | exactly the support/witness distinction; multiplicity must be counted at block granularity, not landmark | DERIVED — boundary proven by mask_vs_bag (permutation/repetition not mask-expressible) | keep support, multiplicity, coverage, confidence as four distinct columns |
| Guarded GroupReduce replaces dense reads | per-region motion/flux/LK folds as guarded reductions | VERIFIED pattern (#2448, quack-02); the specific folds (ΣIxIt etc.) are plain additive reductions — expressible | median/spatial adjacency do NOT reduce to GroupReduce — CHALLENGE stands; onset/reversal stats need ordered-stream primitives (temporal), not GroupReduce |
| Fused selection 0.11 cycles/row research anchor | observed ∧ relevant ∧ motion-needed ∧ valid-reference ∧ regional-support → terminal fold | MEASURED on the QUACK row-selection fixture only — explicitly NOT a prediction of Myth cost (carry-forward from #2451) | Myth's population is codec-block-raster, not 512-row SoA; re-measure per carrier |
| Binding as amortized interpretation | perception program prepared per face/stream; coordinates/presence/motion as runtime data | DERIVED + partially MEASURED: Quack `lower_sel`/`SelFold` is a prepared program over resident lanes (quack-boundary-lab unbound vs LaneBinding run); #2450 census | reuse over 1…10,000 frames unmeasured in Myth — witness W-quack-02 below is the 1/10/100/1k/10k reuse arm |
| Measurement discipline corrections (#2451) | all Myth claims must separate zero-word skipping vs set-bit iteration, matched presence populations, full cost accounting | ADOPTED as standing rule | applies directly to CC's MV-gate cost rows |

## 3. Smallest reproducible witness (W-quack-02): prepared resident
perception over changing observations

Concept: one prepared `lower_sel` program ("observed ∧ present ∧
motion-flagged ∧ above floor → terminal fold over a motion-mass column")
bound once to a resident observation table; N synthetic "frames" mutate
only the presence/motion columns; the prepared program is re-executed
without rebinding; results must equal a scalar oracle per frame.

Executable today: quack-mult-lab-style harness over `lance-graph-dt64`
`MapTable` + quack `lower_sel` (all deps in-tree at `47b58c6`; the lab
crate pattern is established and CI-line-ready). Arm sizes 1 / 10 / 100 /
1,000 / 10,000 mutations measuring: re-execution ns, binding ns
(amortized), and result equality vs in-crate scalar oracle (the
three-answers oracle pattern reused).

**Status: RUN — verifier v6-013 (`quack-reuse-lab`, `examples/reuse.rs`).
Oracle byte-equality PASS at every arm; no rebinding across 10,000 frames
of pure presence/evidence change; binding amortizes to 0.00 % of per-frame
cost by 1,000 frames (bind 151 ns vs ~1,090 ns/frame execute). The §7
falsifier threshold (binding > execution at 10k) fails by ~3 orders of
magnitude → the convergence thesis survives at this scale. Honest
residual: prepared execution is ~190 ns/frame above the re-lowered arm,
located by source to the per-frame scratch carve re-zeroing
(`Scratch::over_for_program`), not to re-lowering. Absolute cost ~1.1 µs
per frame over 4,096 resident rows. Scale caveat: the perception
block-raster (~5,500 blocks/frame) absolute cost is still unmeasured —
next arm.** Spatial-membership change remains runtime data under the same
binding by construction and now by measurement; the genuinely invalidating
change (a new question — changed predicate operand) produces a distinct
`Program`, demonstrated and accounted as binding cost, never a silent
mutation.

## 4. Cost decomposition (materialized vs fused vs amortized)

Carried numbers (all measured this program): L0 ordinal sat-sub 0.08 ns/px
vs XOR pack 1.39 (CC `08915bda`); six-fold LK 0.38–0.665 ns/px native,
0.955 wasm SIMD128 (CC `da4417a1`); gate family ≈0.05 % of one inference
(CC `10c153a0`); MV export +2,972 ns/frame (CC `fc91f32f`); QUACK fused
selection 0.11 cycles/row research anchor (#2449, explicitly not a Myth
prediction). W-quack-02 reuse curve now measured (v6-013): binding 151 ns
vs ~1,090 ns/frame execution, 0.00 % at 10k frames, oracle-equal
throughout. Still unmeasured: the absolute per-frame cost on the
perception block-raster carrier (~5,500 blocks/frame) — the amortization
*ratio* is size-insensitive to first order; the absolute ns is not claimed
from this witness.

## 5. Missing capabilities, prioritized

1. **Missing primitive (ndarray)**: positional signed moment folds
   Σ code·x, Σ code·y per sign class (v6-008) — blocks L3 trajectories.
2. **Missing data access (H.264)**: coded residual / ref identity —
   structurally absent (v6-012); instrumented HEVC/AV1 is the bypass.
3. **Missing lowering**: LK6/E_res as a Quack-lowered guarded reduction
   (folds exist; the SelFold carrier for gradient-product lanes is a
   lowering task, not new math).
4. **Missing calibration**: per-region RollingFloor thresholds on the
   transport path (CC's own OPEN item, `ecf2cb09`).
5. **Missing binding**: Myth scheduler component for the gate family
   (consumer-side, CC territory).
6. **Missing mathematics**: NONE identified — median/adjacency are
   ordered-stream problems (temporal primitives), not new algebra.

## 6. Placement recommendation

- **Myth**: consumer/scheduler only — gate rules, transport reuse,
  debug-view presentation. No relational engine inside Myth.
- **ndarray**: the positional moment fold; keep codec9/RollingFloor as-is.
- **lance-graph**: dt64 version sealing of reference frames; quack
  lowering of the L1 selection; glove layer for semantic re-interpretation
  of observation tables (no second physical owner — Amendment funnel law).
- **Quack**: nothing new for the ladder itself; the existing
  select/guard/fold surface covers L1. Revisit only if W-quack-02 shows
  binding cost dominating at 10k frames.

## 7. Smallest falsifier of the architectural convergence

If W-quack-02 (v6-013) shows binding cost > execution cost at 10,000
frames — or prepared-program reuse requires rebinding on any presence/
coordinate change — the "prepared positional relational program" thesis
fails for this workload and a specialized direct kernel (the status quo:
CC's streaming harness) is the right architecture. The relational
formulation does not win by default; it must earn its cost at L1.

## 8. Section 8 note (Jarvis generalization)

Structural correspondence documented per brief (perception: expensive
inference = reference frame, resident deltas update it, unexplained
change triggers reconsideration; cognition: LLM proposal = interpretation,
lance-graph retains observations/provenance, deterministic execution for
admitted readings, contradictions trigger review). AriGraph/EPI5/HHTL/
DeepNSM-v2/rig/rs-graph-llm/lance-graph-flow/ada-rs/Jarvis named as
conceptual analogues only; no scope expansion, no implementation.
Episodic observation ≠ admitted knowledge is the load-bearing rule and
matches the sealed-reference/version discipline above.
