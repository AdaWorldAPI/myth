# NSA-03 Amendment A — Tiny ImageNet historical recovery + motion-compensated regional perception

Date: 2026-12-21. Owner: Kimi. Board: EXO-631 (NSA program).
Status: historical census complete (bgz17 + codec9/TFLite both lines checked);
reproduction + addressing witnesses complete (v6-016, v6-017). Arm-by-arm
residual analysis: Part 2 (face transfer) executed; HHTL/NARS cascade
tiers pending CC's basis-construction answer.

## 1. Historical capability census (source-pinned)

Two numerical-substrate lines exist in lance-graph/ndarray history. The
instruction "TFLite codec9 is probably newer than Bgz17, check both"
is confirmed by the board chronology. Both lines are checked below.

### 1.1 bgz17 — the OLDER line (in-tree, executable)

- Location: `crates/bgz17/` in lance-graph main (full clone at
  `/mnt/agents/lg-full`, base `47b58c6`). `src/base17.rs` (228 lines):
  `encode(acc: &[i8]) -> Base17`, `l1()`, `l1_weighted()`, `sign_agreement()`,
  `xor_bind`, `bundle`, `permute`, `to_bytes/from_bytes` (34 bytes/bundle);
  `SpoBase17` encode(s,p,o).
- `crates/bgz17/KNOWLEDGE.md`: 4-layer distance codec + CAKES
  metric-safety contract. Native semantics: HEEL = 1-byte scent Hamming
  (explicitly NOT metric-safe as a pre-filter), Palette 3B, ZeckBF17 102B,
  full planes; also `rabitq_compat.rs` (RaBitQ correction factors for
  unbiased L2² estimates — referenced by the vision doc, line 316).
- Board anchors: bgz17 appears in board entries as early as
  2026-08-08 (`e-three-named-probes-are-one-measurement.md`) and
  2026-08-24 (`e-bpe-over-defuse-chains-...md`); CHANGELOG line 147
  ("archetypes (256/plane in bgz17)").
- Relation to the vision doc (`session_tensor_codec_vision.md`): the doc's
  HHTL table reuses bgz17 layer NAMES (HEEL/HIP/BRANCH/LEAF) but maps them
  onto vision descriptors (LEAF 432D centroid patch 50.5%, BRANCH+HIP 17D
  golden-step, HEEL 2D scent). **This is a proposed correspondence, not
  bgz17's native semantics.** The 2026-10-29 board entry
  (`palette512-turbovec9-nsl-worksteal.md`) codifies the same discipline for
  the 9-bit spaces: names may be reused, codewords may never be reinterpreted.

### 1.2 Codec9 / DR512 + TFLite — the NEWER line (ndarray fork + lab crate)

Chronology from board entries (newest first):

| Date | Entry | Content |
|---|---|---|
| 2026-12-18 | `codec9-one-sided-centered-reading.md` | REJECTED-BY-CONTRACT: centered (Asym, zp=255) reading of one-sided lanes; measurement kept labelled (38.49% int8 / 40.30% Codec9 / 43.99% centered equal codes on 302 SDXL rows). Contract: Sym only, ZERO_POINT=0; ±255 overflow goes to `Quantized9::Wide(i64)` carry, never a repurpose of the 9th bit. Fisher-z companded arm proposed, never run, withdrawn. Census: 57/134 activation tensors one-sided. |
| 2026-12-18 | `int8-blendshape-9bit-lane-sim.md`, `int8-sum-signed.md`, `tflite-int8-kernels-blendshape.md` | TFLite int8 kernels on Codec9 lanes, blendshape graph; signed SUM law. |
| 2026-12-15 | `tflite-prepared-infer-allocation.md`, `tflite-to-dr-borrow-all-mapping.md` | Prepared inference allocation; full TFLite→DR operator borrow-all mapping. |
| 2026-12-14 | `tflite-blendshape-v2-float-intake.md`, `tflite-f3-lens.md`, `tflite-improved-math.md` | Blendshape v2 float intake; F3 lens; improved math kernels. Also `face-models-coded-substrate-census.md` (2026-12-15) — directly relevant to our face work. |
| 2026-12-05 | `codec9-closure-matrix.md` (knowledge, EXO-535, D-CODEC9-CLOSURE-0) | **Arithmetic closure over P×M**: polarity laws `lift_odd/lift_even/lift_xor/cmp_pm`; ops `mul_pm, div_pm, div_const_pm, rem_pm, min/max/clamp_pm, abs/relu/square/shr/avg/sum_pm, PmMac/PmMacWide`. Two non-mixable contracts share the 8+1 bits: Arithmetic511 (Codec9) and Codebook512 (TurboVec9). 8 mul/div oracle tests, 8 disable-runs red, 6 backends green. |
| 2026-12-05 | `tflite-resident-codec9.md`, `tflite-int8-dot-on-codec9.md` (D-TFLP-LAB-1) | Resident DR512 lanes in the EasyOCR TFLite recognizer: resident path 1 encode + 2 decodes per inference vs #2319's 7+8; 38 sites × 9 strata equal to LiteRT BUILTIN_REF; W6/W7 double/single-rounding lanes; NEON green under qemu. |
| 2026-12-04 | `tflite-easyocr-ce64-certified-lanes.md` | EasyOCR recognizer on native kernels as CausalEdge64 registers over W lanes. |
| 2026-11-24 | `codec9-presence-operand.md` | Presence-operand bug: negatives counted as NULL; fixed by refusal for declared layouts; the presence bit is epistemic, not numeric. |
| 2026-11-15 | `d-xlog-c9-0-codec9-degree-deltas.md` | First Codec9 lab arm: degree deltas travel as lanes, escape vs saturating write policies for \|Δ\|>255. |

TFLite lineage predates Codec9 residency: `2026-10-25-d-tflp-0-tflite-palette-polyfill.md`
and four 2026-10-26 entries (D-TFLP landing, parity audit, tanh proof /
tract harvest, v2 synergy) are the palette-polyfill era, before the
Codec9 substrate existed.

Canonical source of truth: `ndarray::hpc::codec9` (`codec9.rs`, 1211
lines; live fork checkout at `/mnt/agents/ndarray2`). The lance-graph
tflite crate's evidence is the board entries above plus `easyocr.rs`
test counts quoted in them.

Codec9 contract (codec9.rs:1-35, verbatim semantics):

| P | M | Meaning |
|---|---|---|
| 0 | 0 | −0 = NaN = epistemically NEVER_TOUCHED |
| 0 | 1..=255 | negative −1..=−255 |
| 1 | 0 | valid +0 |
| 1 | 1..=255 | positive +1..=+255 |

512 codewords, 511 numeric values, 1 never-touched sentinel. Nearest
rounding only (TiesEven/TiesAway); scale via compile-time `Calibration`
(`Codec9`) or construction-checked runtime scale (`Codec9Runtime`,
batch encode/decode). Storage/polarity/Sym/NaN policy NOT configurable.
Two scale forms share one encoder → equal scales give byte-identical
codewords. `encode_checked` → `Quantized9::Wide(i64)` exact carry escape.

### 1.3 Convergence with our session's independent Codec9 zero law

This session's standing substrate law (NSA-02, QUACK transfer #2447–#2451,
mesh-free arms) was derived independently: zero law — NEVER_TOUCHED
(P=0,M=0) ≠ observed zero (P=1,M=0) ≠ absent; round magnitude
half-ties-away then polarity. The ndarray canonical DR512 Codec9 is the
same lattice with the same sentinel semantics, with two refinements we
adopt:

1. **Ties-even is also admitted** (`TiesEven`) as a type parameter —
   our half-ties-away remains the default for observation lanes because
   it preserves sign of small motions under symmetric truncation, but
   the closure-matrix work shows ties-even is the fully-tested second mode.
2. **The carry is the sanctioned overflow path** (`Quantized9::Wide`),
   matching abakus carry lanes — consistent with our "R=4 residue stays
   planned-only" discipline (never widen the lane silently).

Also directly loadable for NSA-03a: `mul_pm/div_pm` give exact 16-bit
signed products over magnitude bytes with the xor polarity law — the
"multiplicative kernel" our residual-domain arms (signed LK observations,
residual energy products) would otherwise have to rebuild.

### 1.4 What this changes for the Tiny Pictures program

- The historical vision numbers (grid 29.8%, hotspot 43.5%, centroid
  50.5%, NARS 51.5%, golden-step ρ=0.6476/0.0806) come from the bgz17-era
  docs-only harness. They are reproduction targets only; v6-016 ran the
  reproduction.
- The motion-compensated residual arms (A–G) and the resident execution
  layer should target the **Codec9/DR512 line, not bgz17**: presence-aware
  residuals (a skipped/unobserved block is NEVER_TOUCHED, not zero),
  arithmetic closure for residual products, and the TFLite resident
  measurement (1 encode + 2 decodes) as the admission-cost precedent.
- bgz17 remains the distance/search layer (L1 metric-safe contract,
  rabitq_compat) for cross-frame neighborhood retrieval — e.g. temporal
  evidence hashing for multi-scan NARS — exactly as the 2026-10-29 entry
  disciplines: one mapping through decoded numeric interpretation, never
  a raw codeword reinterpretation.
- The HHTL cascade for vision must therefore be specified over Codec9
  lanes with bgz17 semantics only where the search layer is named; the
  vision doc's LEAF/BRANCH/HIP/HEEL names stay labels, per §1.1.

## 1b. Prior-informed addressing (Jan's clarification, 2026-12-21)

The Photography Grid was a **compositional prior** — stock-photo subjects
cluster near thirds / golden-ratio intersections because of the producer's
framing decision. It is independent of bgz17's golden-step projection
(mathematical). Both are recovered and verified independently (§2, §2b).
Transferable principle: **prior-informed addressing** — spend the
observation budget where production/structure already concentrates
information. Facial analogues: canonical relative eye/nose/mouth positions
(anatomical prior, NOT φ — per Jan's warning, golden-ratio geometry is not
assumed for facial anatomy), energy-centroid selection, encoder-selected
prediction partitions, established temporal trajectories. Comparison
protocol: identical budget, fixed photographic grids (thirds AND golden),
canonical facial grid, energy-centroid, codec-informed, uniform.

## 2. Reproduction witness (v6-016) — COMPLETE, claims NOT-REPRODUCED

Script: `verifier/v6/runs/v6-016/w7_tinypictures.py` (φ-grid per Jan's
correction). Results in `tin_reproduction.json`, `face_transfer.json`,
`record.md`:

- All historical accuracies fail to reproduce: grid 12.5% (hist 29.8%),
  hotspot 12.5% (43.5%), centroid 13.0% (50.5%), NARS 18.0% (51.5%) vs
  random 10% on 200 images / 10 classes, leave-one-out nearest-class-mean.
- Golden-step ρ = 0.1433 vs random-projection control 0.7327 at the same
  12288→17 budget: the historical basis construction as documented is
  distance-destroying; the golden-step escalation tier is dropped unless
  different historical code surfaces. Status: NOT-REPRODUCED; no figures
  transferred to face perception.
- Face-transfer residual arms (Part 2): descriptor drift p50; arm D
  (head-compensated) beats arm C (consecutive diff) on 3/4 clips
  (rotation 0.2792 vs 0.3395; blinklight 0.2280 vs 0.3585; speech
  0.2590 vs 0.3335; slowturn exception 0.2988 vs 0.2807). Raw
  appearance (arm A) useless under re-reference (~0.9999). HEEL scent
  escalation never fired (rate 0.0).

## 2b. Prior-informed addressing witness (v6-017, w8_addressing.py)

Identical budget 16 × 8×8 RGB patches on the tracked face box (64×64 grid).
Results in `addressing_budget.json`:

- Full budget: all fixed grids 0.004–0.020 drift (equivalent); energy16
  0.21–0.37 (expression-unstable regions — actively harmful); codec16
  MISSING (clips export no MV side data; bitstream-dependent, cf. v6-012).
- Low budget is where priors pay: at k=4 samples canonical16 halves the
  gap to reference vs uniform on speech (0.471 vs 0.534) and slowturn
  (0.449 vs 0.503); thirds16 wins on rotation/blinklight. golden16 ≈
  thirds16 on every clip — **dropped as redundant per Jan ("Thirds is
  just fine")**; the two fixed priors carried forward are thirds
  (compositional) and canonical16 (anatomical).
- Conclusion: an anatomical/canonical prior buys ~1.5–2× effective budget
  at k≤4; at k=16 coverage dominates and priors wash out. Prior value is
  exactly the low-budget regime — the answer to "how much computation can
  be avoided" is: with a canonical facial prior, half the samples of
  uniform sampling at equal drift; with an energy prior, none (negative).

## 3. Residual-domain arms (A–G) — status after v6-016 Part 2

Arms A original / B canonical / C consecutive diff / D head-compensated /
E head+jaw / F codec residual (H.264 — MISSING per v6-012 harvest audit;
HEVC/AV1 instrumented only) / G signed LK observations. Measured: C vs D
head-compensation drift on four clips (§2); E–G pending the HEVC
instrumented path and the LK6-coded lowering. Falsifier 3 stands (arm D
≥ arm C fired on 3/4, slowturn exception carried).

## 4. HHTL as measured escalation — revised

Escalation cost model follows the TFLite resident precedent: count
representation transitions per inference (1 encode + 2 decodes baseline),
not per-operator encodes. **Revision after §2**: the BRANCH/HIP 17-dim
tiers cannot rest on the golden-step basis as documented (ρ below random).
Proposed substitute pending measurement: canonical-prior sampled centroid
descriptors (12×12×3 = 432D LEAF) escalated by per-scan confidence-weighted
combination (NARS-style, §5) with the projection tier replaced by either
(a) learned linear projection on labeled face data or (b) direct 432D L1
search on the bgz17 layer (metric-safe contract already exists). Decision
after CC answers the basis-construction hand-back.

## 5. Multi-scan NARS temporal evidence

Independence discipline per 2026-10-29 entry: scans share constants but
their similarity scores must not be double-counted as independent
evidence; weighting by confidence as in the historical NARS combine.
Applied in v6-016 (confidence-weighted scan accumulation; combined 18.0 %
on the reproduction — the mechanism works, the historical accuracy does
not stand).

## 6. Smallest falsifiers — status

1. Reproduction: FIRED — historical numbers labelled NOT-REPRODUCED;
   face-transfer design does not cite them.
2. Golden-step: FIRED — ρ 0.1433 < 2× random control; 17-dim tier dropped.
3. Residual arms: arm D ≥ arm C on 3/4 clips (slowturn exception carried);
   falsifier re-tested at HEVC granularity when the instrumented path
   lands.
4. Codec9 transfer: no zero-law violation observed in these witnesses
   (residual arms operate on observed pixels only). Re-check when coded
   lanes carry unobserved blocks.

## 7. Integration recommendation

Target: Codec9/DR512 resident lanes over 4×4 spatial addressing
(320×176 = 56,320 addresses in 16 bits), presence-aware residuals,
bgz17 only behind the search/neighborhood interface, thirds + canonical
anatomical addressing priors at low observation budgets. HHTL escalation
names are labels over Codec9 lanes; the measured escalation-cost model is
the TFLite resident transition count.
