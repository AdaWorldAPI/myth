# v7-001 record — algebraic elimination of FLAME intermediates (synthetic)

Date: 2026-12-21. Witness: `w9_elimination.py`. Results:
`elimination_results.json`. Synthetic model only (brief §13): no FLAME
parameters, no licensed assets. 300 verts, 5 joints (neck/skull/eyes/jaw),
8 shape + 6 expression coefficients, sparse regressor, pose correctives,
sparse skinning, 8 barycentric landmarks.

## Results

| Arm | Claim | Result |
|---|---|---|
| A vs independent oracle | full forward J correct | max err 1.1e-16 (f64) |
| F composed regressors | J = J0 + (J_regᵀ·B_s)β + (J_regᵀ·B_e)ψ offline-composed | max err 1.7e-16 — EXACT |
| S sparse Δψ (2 of 6 coeffs) | delta path equals full re-eval | 5.3e-17 — EXACT by linearity |
| E requested supports | landmarks only through skinning | 0.0 err at 23/300 verts, 115/1500 skinning mults (7.7 %) |
| f32 eval-order | error from f32 alone, no quantization | 5.2e-8 verts / 3.0e-8 landmarks vs f64 |

## Corrections to the brief's §5 (recorded in the design doc)

- The form "J = J_identity + (R_joint × B_expression) × expression" is NOT
  valid: SMPL/FLAME regress joints from *pre-pose* shaped vertices. The
  exact composition is J_regᵀ × B_expr offline (no R_joint involvement);
  pose nonlinearity enters downstream at S3/S4 and cannot cross S2.
- Landmark-only skinning is exact AND cheap at this support density; the
  cost ratio is support-fraction-linear, mesh-size-independent.

## Falsifier status

- Elimination equivalence: PASSES (oracle-level exactness).
- Boundary: exactness holds because J_reg is dense-exact and bases are
  fixed; with a pose-dependent joint regressor (not SMPL/FLAME) F fails —
  recorded as scope boundary, not observed.
- Next: v7-002 (physical throughput of batched matmul / quat_mul_x16 /
  vssin-vscos / PmMac on this 2.1 GHz x86 VM), v7-003 (Rodrigues
  conventions), then the clip-suite witnesses v7-004/005.
