# v7-003 record — Rodrigues conventions + §6 eliminations

Date: 2026-12-21. Witness: `w10_rodrigues.py` → `rodrigues_results.json`.
f64 oracle throughout.

| Test | Result |
|---|---|
| A. TF Rodrigues matrix vs quaternion path (500 random rotations, incl. \|θ\|>π) | 1.8e-15 — conventions equivalent: R(θ)v == q(θ/2)·v·q*, axis = θ, angle = ‖θ‖ |
| B. batch_skew ScatterND → fixed positional store | exact (0.0), reference-equal — ScatterND eliminable (class C confirmed) |
| C. Landmarks gather+einsum → three-address weighted fold | 0.0 — eliminable (class C confirmed) |
| D. zero rotation | 0.0 (TF clip-to-1e-16 guard replicates exactly) |
| D. near-zero 1e-12 | 1e-12 (first-order, expected) |
| D. antipodal axis | (−axis, θ) ≡ (axis, θ)ᵀ — 0.0; identity is the transpose, not equality (test initially asserted the wrong identity — corrected in-witness) |
| D. wraparound θ+2π (unit axis) | 4.4e-16 — exact modulo libm argument reduction |
| D. incremental drift: 1000 × 0.001-rad quat compositions + per-step renormalize vs one 1.0-rad rotation | dot = 1.0; vector error 1.2e-14 — quaternion incremental integration is safe at this step count |

## Notes for the design doc

- Multiplication order: FK chain in TF composes A_parent @ A_local with
  row-vector-free column convention; the ndarray Mat4/quat path must use
  the same left-multiplication chain (verified by v7-001 FK already).
- Zero-rotation handling: replicate TF's clip guard OR refuse zero norms
  explicitly — both lawful; pick per prepared-program policy (refusal
  keeps the never-touched contract clean).
