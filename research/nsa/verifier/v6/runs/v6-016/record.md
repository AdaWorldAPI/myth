# v6-016 / v6-017 record — Tiny Pictures reproduction + prior-informed addressing

Date: 2026-12-21. Witnesses: `w7_tinypictures.py` (reproduction + residual
arms), `w8_addressing.py` (identical-budget addressing comparison).
Outputs: `tin_reproduction.json`, `face_transfer.json`, `addressing_budget.json`.

## A. Historical recovery — two substrate lines (user: "TFLite codec9 is
## probably newer than Bgz17, check both")

CONFIRMED by board chronology (§1 of the NSA-03a design doc has the full
source-pinned census):

- **bgz17 — OLDER**: in-tree `crates/bgz17/` since the 2026-08 board era;
  base-17 distance codec, 34-byte bundles, CAKES metric-safety contract,
  `rabitq_compat.rs`. The vision doc's HHTL names (HEEL/HIP/BRANCH/LEAF)
  are a proposed mapping, NOT bgz17 native semantics (HEEL natively = 1-byte
  scent Hamming, explicitly not metric-safe as a pre-filter).
- **Codec9/DR512 + TFLite — NEWER**: `ndarray::hpc::codec9` (1211-line
  canonical module; live fork at `/mnt/agents/ndarray2`; `crates/lance-graph-tflite`
  is a workspace member whose evidence rests on the board entries). Lineage:
  2026-11-15 degree-delta lab arm → 11-24 presence-operand fix → 12-05
  arithmetic closure (EXO-535, polarity laws + mul/div/min/max/sum closure,
  8 oracle tests, 6 backends) → 12-05 TFLite resident (1 encode + 2
  decodes/inference vs 7+8 per-operator) → 12-14/15/18 TFLite int8/blendshape
  → 12-18 one-sided centered reading REJECTED-BY-CONTRACT (Asym forbidden;
  carry is the sanctioned overflow).
- Session convergence: our independently-derived Codec9 zero law matches the
  canonical DR512 lattice verbatim (NEVER_TOUCHED = P=0,M=0; observed zero =
  +0). Adopted refinements: TiesEven admitted as second rounding mode; carry
  (`Quantized9::Wide`) as sanctioned overflow. `mul_pm/div_pm` are loadable
  for residual-domain products.

## B. Reproduction (w7 Part 1) — historical claims NOT REPRODUCED

Protocol: `zh-plus/tiny-imagenet` validation stream, first 10 classes × 20
images = 200 images, 64×64 RGB, leave-one-out nearest-class-mean cosine.
Grid arms use the φ-grid per Jan's correction (lines at n/φ, n/φ²).

| arm | dims | measured | historical |
|---|---|---|---|
| grid_pts (φ intersections) | 12 | 12.5% | 29.8% |
| grid_lines (φ lines) | 192 | 12.5% | n/a (doc: 768D ρ=0.9237 reported) |
| hotspot 8×8, 4 hottest | 768 | 12.5% | 43.5% |
| centroid 12×12 | 432 | 13.0% | 50.5% |
| scans NW/NE/SW/SE/CT | 432 ea | 10.5–20.5% | 39–51% |
| NARS combined | — | 18.0% | 51.5% |
| golden-step ρ (12288→17) | 17 | 0.1433 | 0.6476 |

Random-projection control at the same 17 dims: ρ = **0.7327** — five times
higher than the golden-step implementation. Verdict: under a documented,
independent re-implementation the historical vision numbers do not reproduce;
the historical golden-step basis as specified (idx = ⌊i·φ⌋ mod K, sign from
φ² parity, ‖·‖=√(D/K)) preserves pair distances WORSE than a Gaussian
random projection. Status: **NOT-REPRODUCED** (docs-only harness; the
historical basis construction may have differed — no committed code exists
to diff against). The NSA-03a design does not cite these accuracy figures.

## C. Face transfer residual arms (w7 Part 2)

Drift (1−cosine, p50) of the 12×12 eye-region Tiny Picture under re-reference
every 12 frames; arm A = raw appearance, C = consecutive diff, D =
head-compensated diff:

| clip | A | C | D |
|---|---|---|---|
| rotation | 0.9999 | 0.3395 | 0.2792 |
| blinklight | 0.9999 | 0.3585 | 0.2280 |
| speech | 0.9999 | 0.3335 | 0.2590 |
| slowturn | 0.9997 | 0.2807 | 0.2988 |

Arm D beats C on 3 of 4 clips (falsifier 3 passes narrowly; slowturn is the
exception). Raw appearance (A) is useless as expected under re-reference.
HEEL escalation rate 0.0 — the 2-dim scent never fired; escalation tier
remains unexercised.

## D. Prior-informed addressing (w8) — identical budget 16×8×8×3

Jan's clarification implemented: compositional prior (thirds AND golden
intersections, both fixed photographic grids) recovered independently of
bgz17's golden-step math; canonical16 is anatomical (NOT φ); energy16 =
gradient-energy centroid prior; codec16 = encoder MV partitions.

Drift p50 at full budget (16): fixed arms 0.004–0.020 (all equivalent);
energy16 0.21–0.37 (worst — high-gradient regions are expression-unstable);
codec16 **MISSING** — clips export no AV_FRAME_DATA_MOTION_VECTORS side data
(h264, has_b_frames=2; MV export is bitstream/decoder-flag dependent,
consistent with the v6-012 audit).

Budget curve (drift at k of 16 samples), the "how much computation can be
avoided" answer:

- **k=1**: uniform worst on 3/4 clips (0.78–0.87); priors 0.75–0.86.
  Single-sample addressing: any structured prior ≥ uniform.
- **k=4**: canonical16 best on speech (0.471 vs uniform 0.534) and slowturn
  (0.449 vs 0.503); thirds best on rotation/blinklight. φ-grid (golden16)
  ≈ thirds — the compositional prior is NOT φ-specific; both express
  "off-center subject" and perform equivalently. Confirms Jan's warning:
  golden-ratio geometry is not universal, and here not even advantageous.
- **k=16**: priors wash out; coverage dominates. At full coverage the
  addressing prior buys nothing — its value is exactly the low-budget regime.

Verdict: prior-informed addressing is worth ~1.5–2× effective budget at
k≤4 (canonical reaches uniform's k=8 drift at k=4 on speech/slowturn);
energy-centroid priors are actively harmful for identity stability;
codec-informed selection is unmeasurable on these clips (no exported MVs).
Golden grid dropped as redundant per Jan ("Thirds is just fine"); carried
priors: thirds (compositional) + canonical16 (anatomical).

## E. Falsifier status

1. Reproduction mismatch → NOT-REPRODUCED (recorded, design does not cite).
2. Golden-step ρ < 2× random control → FAILED as specified (0.14 vs 0.73);
   the golden-step escalation tier is dropped from the vision cascade unless
   a different historical basis construction is recovered.
3. Arm D ≥ arm C → passes 3/4 clips.
4. Zero law → no dense-zero-for-unobserved violation in these witnesses
   (residual arms operate on observed pixels only).

## F. Hand-back to CC

- Addressing results challenge the HHTL escalation story: if golden-step
  17-dim projection preserves distances worse than random at 12288 D, the
  BRANCH/HIP tiers need a different projection basis before any measured
  escalation claim. CC: do you hold any committed code or session scratch
  from the 2026-03 vision experiments that specifies the basis construction?
- codec16 arm needs clips with exported MVs (v6-012 grok clip worked) or a
  decoder-flag path; propose moving the addressing comparison to that clip.
