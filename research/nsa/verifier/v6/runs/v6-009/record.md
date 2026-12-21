# v6-009 — W1: temporal-centroid vs 5-fold LK vs 6-fold (LK + E_t) vs +1 refinement

Run: 2026-12-19T23:36:44Z (UTC). Witness: w1_lk_witness.py (archived alongside). Synthetic
ground-truth scenes, integer folds only, fail-closed adjugate solve
(kappa: refuse when tr^2 > 64*det or det <= 0). Scalar process-level timings;
NOT substrate SIMD costs. All six folds measured per region-pair.

## Results (96x96 regions, median over seeds/pairs)

Case                LK5 endpoint   +1it    cent-shift cos   E_res (median)
rigid +2 clean      0.00 px        0.00    -1.000 (FAILS)   2.3e4  (low)
rigid +2 with edges 1.00 px        0.00    -1.000           5.4e5  (high)
rotation (1deg)     0.00 @center   n/a     n/a              1.2e5  (high)
deformation onset   0.00           n/a     n/a              0 -> 8.4e4 onset
brightness ramp     0.00           n/a     n/a              3.3e5  (high, unipolar)
noise (+/-2 codes)  0.00           0.00    n/a              3.6e4  (floor-gated)
reversal            1.00 (round)   0.00    -0.946           5.5e5

Cost ns/px (scalar Python): folds 9-41 (numpy overhead-dominated), solve ~0.2,
refinement pass ~7. Fold count is the real currency; SIMD version follows the
moments_u32 8-lane split-square pattern.

## Findings

F1. LK5 exact on clean rigid translation, EXACT under sensor noise (+/-2 codes),
exact rejection of brightness ramps (motion estimate 0), exact at rotation
centre. The five gradient-product folds are a resident integer-fold
composition (AGREE with CC's fold-only replacement, now independently built
and verified).

F2. The sixth fold E_t gives E_res = E_t - b^T A^-1 b = RSS of the best-fit
translation. It is the escalation driver, computable from the SAME fold pass
(no residual image materialized): E_res/Et is low when translation explains
the change (2% clean rigid), high when it does not (edges 23x clean, rotation
5x, brightness 14x, deformation onset fires from 0).

F3. Codex's temporal centroid distinction (858328c8) EVALUATED: the dipole vs
per-sign temporal shift distinction is correct, but the per-sign temporal
centroid FAILS on quantized smooth fields: under rigid +2px translation the
P-mass centroid moves +2 while the N-mass centroid moves -2 (quantization-grid
anchoring: sub-code sign masses anchor to the rounding lattice, not the image
pattern). Codex's block-edge witness (contrast +/-50) is the regime where it
holds. Verdict: centroid temporal displacement valid only under lobe-purity
(contrast-dominated sign masses); LK5 dominates wherever texture exists and
abstains fail-closed on aperture/single-edge/ill-conditioned regions. The two
are complementary: centroid as low-texture fallback with lobe checks, LK as
primary.

F4. Refinement (+1 warp iteration) recovers exactness on edge-dominated scenes
(1.00 -> 0.00 px) and reversal rounding; on already-exact scenes it is a
no-op increment of 0. Cheap, worth scheduling only when E_res is high.

F5. Width/stability audit: Ix, Iy, It <= 255 magnitude; products <= 65025
(17 bits); per-region sums <= N * 65025 fits u64 for N <= 2^20 with the
moments_u32 split-square discipline (lanes drained into u128 at 2^28 chunks).
b1^2 * A22 <= 2^108, Et * det <= 2^108: u128 totals required and sufficient.
Central-difference raw (R-L) = 2x derivative: solved motion doubled with
sign-aware round-to-nearest (floor division alone cost a full pixel).
E_res = (Et*det - num)/det with a floor guard at 0; 0 <= E_res <= Et held
across the whole suite; singular (det <= 0) and ill-conditioned
(tr^2 > 64*det) refused fail-closed.

F6. Escalation policy candidate (no residual image): fire when
E_res > RollingFloor.threshold(SigmaLevel(k)) per region, AFTER the unipolar
mode test removes illumination (E_res alone over-fires on brightness 3.3e5);
brightness then rides the code-shift compensation path, not geometric
escalation.
