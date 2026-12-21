# NSA-04 Amendment C/D — Articulated perception: TF_FLAME × ONNX/TFLite × ndarray HPC × JC Pillars

Date: 2026-12-21. Owner: Kimi. Board: EXO-631 (subscription active).
Method: HARVEST FIRST — assemble from existing primitives before
implementing anything new. Research/witnesses only; no merges without Jan.

Source pins:
- TF_FLAME fork `AdaWorldAPI/TF_FLAME @ d4dab552` (math sources mirrored in
  `harvest/tf_flame/`; TF 1.15.2, float64 reference).
- lance-graph `47b58c6d` (full clone at `/mnt/agents/lg-full`).
- ndarray fork: Ada pinned `0a24b1f4`; local checkout is at `8d8e8aa`
  (newer, includes the div-guard merge). Census verified against the local
  tree; pin difference noted, not blocking for signature-level census.

## 1. TF_FLAME forward-model decomposition (from source)

`batch_smpl.py` (SMPL.__call__, 5 stages) + `batch_lbs.py`:

| Stage | Math | TF op | Notes |
|---|---|---|---|
| S1 shape blend | V_shaped = β·Shapedirs + V_template | matmul, reshape, add | β: 10–300; shapedirs 3V×num_betas, static |
| S2 joint regression | J = V_shapedᵀ·J_regressor (per axis, 3 matmuls) | matmul ×3, stack | J_regressor static sparse (V×24) |
| S3 pose blend | V_posed = pose_feature·Posedirs + V_shaped | matmul | pose_feature = Rs[1:]−I flattened, 9(J−1) dims |
| S4 FK | A_i = A_parent·A_local; new_J = A[:, :3,3] | loop matmul, pad, concat | parents static; pure 4×4 chain |
| S5 skinning | T = W·A(16); V = T·V_homo + trans | matmul (V×24×16), matmul | weights static sparse |
| — | R = Rodrigues(θ): cos·I + (1−cos)·rrᵀ + sin·K(r) | norm, div, cos/sin, matmul, scatter_nd (batch_skew) | skew = fixed-layout write, ScatterND eliminable (§6.1) |
| — | landmarks | gather + einsum (barycentric w0v0+w1v1+w2v2) | fixed embedding → three-address fold (§6.2) |
| — | inverse fit | lbfgs over θ/β/cam against 2D reprojection | separate execution problem from forward model |

FLAME-specific deltas (from TF_FLAME README/fit files, same shape):
neck/jaw/eyeball joints, expression blendshapes added in S1-style pass
(V = V_template + Σβ B_shape + Σψ B_expr), and `landmarks.py` uses a fixed
vertex subset + barycentric weights rather than faces.

Separation confirmed in source: forward model (S1–S5) is a pure function of
static model tensors + (β, θ, ψ, trans); inverse fitting is an optimizer
around it. No mandatory TF runtime needed for the forward model — all ops
map onto the census below.

## 2. Operator-level reuse matrix

Classes: **A** existing native primitive · **B** primitive + thin adapter ·
**C** algebraically eliminable · **D** prepared graph composition ·
**E** genuinely missing · **F** unsupported numerical/licensing contract.

| FLAME op | ndarray native | class | ONNX facade | TFLite crate | Codec9 | notes |
|---|---|---|---|---|---|---|
| dense matmul f32 | `general_mat_mul` (linalg), `batched_gemm_f32`, `batched_gemm_4d_f32`, shared-RHS `matmul_f32_batched` | A | **REFUSED** (CompiledLinear identity defect, d-onnx-native-v1.md:71 — UNRESOLVED at 47b58c6d; facade exclusion, not missing math) | FullyConnected f32+i8 | no (f32 lane) | batched_gemm loops per-matrix backend calls (§4 perf caveat) |
| matvec (J_regressor per axis) | `general_mat_vec_mul` | A | — | — | PmMac vertical fold for coded | J_regressor sparse: only nnz rows needed |
| int8 GEMM | `matmul_i8_to_i32`, `PackedI8B`, VNNI/AMX/BF16 tile gemms | A | — | FC int8 | via `abakus::pm` SM9 `dot4_u8_i8_add_masked` | x86 gates; do not generalize to RPi/WASM |
| Rodrigues rotation | `Quat::from_axis_angle`, `mul`, `rotate_vec`, `slerp`; `quat_mul_x16` | B | — | — | LUT9 on magnitude for sin/cos approx if admitted | verify axis-angle convention + multiplication order (§6.3); TF uses R = cos·I+(1−cos)rrᵀ+sin·K, quaternion path equivalent up to convention |
| skew matrix K(v) | fixed-layout write (8 named positions + 3 zeros + sign flips) | C | — | — | polarity-free (pure f32) | ScatterND unnecessary: positional store at preparation (§6.1) |
| FK chain (4×4) | `Mat4` + row ops; or quaternion+translation pair | A/B | — | — | — | parents static → prepared chain (§6.4) |
| 4×4 inverse | affine 4×4 inversion (`linalg/inverse.rs`) | A | — | — | — | |
| LBS weighted fold | vertical `PmMac` / `PmMacWide` / `PmMacSum::total` | A (coded), D (prepared) | — | — | **yes** — exact P×M MAC, 66,051-step bound under stated conditions | scale compatibility witness required (§7) |
| expression/shape blend | matmul (A) or sparse Δ-coefficient fold (§8) | A/C/D | — | — | PmMac | global basis support — do NOT assume regional sparsity |
| barycentric landmarks | 3-address weighted fold per coordinate | C (gather+einsum → fold) | — | Gather+FullyConnected | PmMac | prebind addresses+weights; evaluate only requested landmarks (§6.2) |
| camera projection (weak-perspective/orthographic) | 3×3 matvec + 2D affine | A | — | — | — | fit_2D uses s = f/Z̄·Π + t; all 2×3 matmul |
| SVD | `svd`, `svd_one_sided` (const generics) | A | — | — | no | covariance/innovation filters |
| polar decomposition | `polar::<N>` | A | — | — | no | rotation/noise separation in deformation |
| symmetric eig | `eig_sym_2/3/4`, jacobi/QR/generic N | A | — | — | no | Σ screen-time transforms, uncertainty axes |
| 3×3 inverse/det | `invert_mat3` | A | — | — | no | S = JΣJᵀ construction |
| sin/cos batch | `vssin`, `vscos` (scalar transcendental inside batching — perf caveat §4) | A | — | — | LUT9 admitted approx (EXO-630 discipline: calibrated table IS the identity; no Fisher-z roundtrip) | Rodrigues gating |
| exp/ln/sqrt/abs | `vsexp/vdexp/vsln/vdln/vssqrt/...` | A | — | RSQRT/LOGISTIC exist (PR #2433) | LUT8/9 | |
| EWA covariance sandwich | `ewa_sandwich_step_2d`, `ewa_sandwich_3d`, `sandwich_update_3x3` + `is_spd_3x3` | A | — | — | no | Σ_screen = J W Σ Wᵀ Jᵀ direct primitive |
| temporal Σ propagation | `temporal_sandwich` (pillar) | A (pillar) | — | — | no | Σ_pred = F Σ Fᵀ + Q per-version |
| SPD aggregation | `koestenberger` (jc + pillar) | A (probes) | — | — | no | Köstenberger–Stark on SPD observations |
| dependent temporal noise | `jirak` (jc) | A (probe) | — | — | no | threshold calibration (kσ gates) |
| temporal dependence | `dueker_zoubouloglou` (jc) | A (probe) | — | — | no | uncertainty through versions |
| hierarchical approx / quantization error | `pflug` (jc + pillar) | A (probe) | — | — | no | cascade tier error accounting |
| trajectory signatures | `signature_d2_deg3`, `sigker_hl` (Hambly–Lyons kernel), `brownian_path_d2` | A (pillar, executable) | — | — | no | behavioral microcode candidate (§11) |
| integer lattice signatures | `lattice_signature`, `Step`, `LatticeSignature`, `is_reduced` | A (pillar) | — | — | **coded movement histories** | deterministic, replayable |
| rolling floors / thresholds | `RollingFloor` (helix) | A | — | — | yes | per-region adaptive gates (CC's kσ + our floors converge here) |
| quaternion Gaussian (P12) | ndarray `hpc/pillar` — verify in witness phase | proposed | — | — | — | Pillar 12 quaternion-oriented Gaussian construction |
| HHTL cascade contraction (P13) | `hhtl_contraction` (pillar) | A (probe) | — | — | — | escalation-cost contraction |
| selection/masks/resident exec | mask-risc (`sel.rs` Count, `exec.rs`, `fuse.rs`), QUACK #2447–#2451, DR16 4×4 addressing | A/D | — | resident lanes (12-05 entry) | yes | sparse Δ-coefficient × requested-support (§8) |

**Genuinely missing (E) after harvest:** (1) positional signed moment folds
(already known from v6-008); (2) a **prepared 4×4 FK-chain executor** —
pieces exist (Mat4, quat chains) but no prepared versioned chain object with
lazy descendant projection; (3) nothing else at signature level — every
FLAME forward op maps to A–D.

**F items:** FLAME parameter files themselves (licensed, separate from the
fork — synthetic witnesses only, §13); TF float64 exactness is a numerical
contract, f32 substrate needs an explicit error budget witness.

## 3. Algebraic elimination (§5 of brief) — analysis from source structure

- S1+S2 composition: J = J_regressorᵀ·(V_template + B·β). Since J_regressor
  is linear, **J_identity + (J_regressorᵀ·B)·β** — compose offline:
  J_regressorᵀ·B_shape is num_joints×3 × num_betas, tiny. J from β becomes
  a 24×num_betas matmul instead of V×num_betas + V×24 regression.
  Same for expression: J_expr = (J_regressorᵀ·B_expr)·ψ composed offline.
  VALID wherever J_regressor is dense-exact (it is, per pickle).
- The brief's J = J_identity + (R_joint × B_expr)·ψ is **NOT** valid as
  written: B_expr displaces vertices, and joint regression applies to
  *posed* vertices? No — SMPL regresses J from V_shaped (pre-pose),
  so expression composition is valid exactly as above; the R_joint×B_expr
  form would only apply if J were regressed post-rotation, which it is not.
  Correction recorded: compose J_regressorᵀ·B_expr offline (linear, exact);
  the pose-dependent nonlinearity enters at S3/S4 and cannot cross S2.
- S3: V_posed = V_shaped + pose_feature·Posedirs — pose_feature is dense in
  9(J−1) once any joint rotates; sparse Δθ only helps if few joints move
  (facial case: jaw ± eyeballs + neck — expect 4–6 active joints of ~10–20,
  worth measuring, not assuming).
- S4: FK chain — prepared parent list; lazy projection valid for requested
  landmarks only (descendants of unchanged joints unchanged — proven from
  the chain formula).
- S5: skinning restricted to requested supports: T_i needed only where
  weights are nonzero; landmarks touch ≤ a few joints each.

Everything above is verified against the source lines in §1; equivalence
witnesses against an independent oracle are queued (witness v7-001).

## 4. Physical implementation caveats (from source, to be measured)

- `batched_gemm_f32`: iterates individual backend GEMM calls (per-matrix
  call overhead; shared-RHS `matmul_f32_batched` is the strided-view path).
- `quat_mul_x16`: explicit scalar loop over 16.
- `vssin/vscos`: scalar transcendentals inside batching.
- AMX/VNNI/BF16-tile: x86-only gates — never quoted for RPi/WASM.
- Presence of API ≠ efficient physical implementation: witness v7-002
  measures these four directly (ns/µs, medians of runs).

## 5. JC/Pillar verification discipline (§9 of brief)

- jc pillars are `prove() -> PillarResult` executables; a deferred result
  MAY report pass=true — each pillar's certification status, assumptions
  and scope must be read individually before reliance (witness phase).
- JC Cartan-Kuranishi: **deferred** — recorded, not relied on.
- Do not conflate jc pillar numbering with ndarray pillar numbering —
  separate prove_runner tracks (witness phase: run both, diff statuses).
- Hierarchy of evidence carried: established math → executable probe →
  sampled certification → proposed facial application → measured facial
  improvement. Only the last two tiers are new work.

## 6. Section-6 eliminations (skew / barycentric / Rodrigues / FK)

6.1 batch_skew: ScatterND writes 6 values at fixed positions of a 3×3 with
3 fixed zeros — replace with a fixed positional store (or SIMD shuffle +
sign-mask); zero dynamic indexing. **C**.

6.2 Landmarks: gather+einsum → prebound three-address weighted fold per
coordinate; only requested landmarks evaluated. **C/D**; PmMac with splatted
weights is the coded form (§7).

6.3 Rodrigues: options A (direct) vs B (Quat::from_axis_angle + rotate)
vs D (helix orientation + axial roll) vs E (LUT9 approx). Handling:
zero rotation (TF clips angle to 1e-16 then divides — replicate guard or
refuse), near-zero, antipodal axes, wraparound, incremental drift
(quaternion renormalize per composition; accumulate in quat space, not
axis-angle). Convention: TF rotation matrices are right-multiplied in the
FK chain (v_row · R); quaternion equivalent requires order verification —
witness v7-003 fixes conventions by test before any composition claim.

6.4 FK: T_world(i) = T_world(parent) × T_rest(i) × ΔT_local(i). Full
descendant update NOT required for requested projections — consume chain
lazily. Prepared chain = D-class composition over existing Mat4/quat.

## 7. Codec9 × weighted deformation (brief §7)

Available: PmMac (elementwise acc += a·b), PmMacWide (i64 flush),
PmMacSum::total, SM9 horizontal dot `dot4_u8_i8_add_masked`, full
`mul_pm/div_pm` closure. The 66,051-step bound: stated for full-magnitude
products under the documented conditions — applicability to a given
calibration must be verified per witness, not assumed. Physical contract
preserved: NEVER_TOUCHED ≠ observed zero; TiesAway; fail-closed scale
guards; saturation evidence via `into_saturated_parts`; carry escapes via
PmWide/Quantized9::Wide. P3's signed-int64 simulation established NO
physical Codec9 encoding equivalence — coded lanes only where Pm lanes are
admitted. R=4 residue-carrier admission remains separate (unchanged).

## 8. Sparse expression deltas × QUACK (brief §8)

Arms A–G mapped: A full forward; B prepared identity + full expression;
C changed-coefficients-only; D requested-supports-only; E changed×requested
(the prepared-program candidate); F composed regressors (offline
J_regressorᵀ·B_expr, §3); G lazy chain projection (§6.4). Basis has global
support (do not assume muscle-local coefficients — measure actual Δψ
sparsity on synthetic + real fits). Cost accounting per brief: binding,
allocation, presence loads, mask construction, source traffic,
changed-support propagation, intermediate writes, output materialization,
terminal folds — the v6-013 prepared-program pattern carries over; the
0.11 cycles/row anchor remains a QUACK research number until a
facial-workload witness exists. SoA lanes + resident presence planes from
#2447–#2451; mask-risc for register-local intersection; no materialized
selection vectors.

## 9. Uncertainty-driven perception (brief §10)

Primitives all present: EWA sandwich (Σ_screen), temporal sandwich
(Σ_pred through versions), SVD/eig for conditioning, jc jirak for kσ
threshold calibration, koestenberger for SPD aggregation. Innovation
d = rᵀS⁻¹r with S = JΣJᵀ + R — S small (2×2 per landmark region) so
invert is closed-form. Candidate arms A–F as briefed; the six quantities
(native codec motion / codec residual / decoded diff / optical-flow
residual / anatomical projection residual / statistical innovation) stay
distinct lanes with different presence semantics — Codec9 zero law applies
to each separately. Geometric splat extent (EWA σ) and statistical Σ stay
physically distinct objects; SPD preservation ≠ calibration (witness must
show calibrated coverage, not just SPD-ness).

## 10. Temporal signatures / behavioral microcode (brief §11)

Existing: signature_d2_deg3 (depth-2 degree-3 truncated signature,
fixed length), sigker_hl (Hambly–Lyons kernel on those signatures),
lattice_signature (integer lattice, reduced words, deterministic coded
histories). Signed area A_ij for two coordinates is the level-2 Lie term of
exactly these signatures — no new machinery needed to test ordering
discrimination (smirk-then-brow vs brow-then-smirk, blink-vs-rotation
ordering). Costs/sensitivities to measure: truncation, quantization,
time-warp, noise, memory; adding physical time as a channel where duration
must be distinguishable from speed. No universal uniqueness claim from a
finite-depth signature — stated as a boundary, not discovered.

## 11. HEVC connection + debug view (brief §12)

H.264 MV transport stands (CC `9e3ee8d5`/`60b51f46`); HEVC via x265 +
YUView/libde265 instrumented build for refPOC-exact provenance (v6-012
audit: upstream libde265 has NO internals API — patch-fork only). The six
residual lanes kept distinct (§9 above). Anatomical-prediction residual
(green) vs native codec motion (blue) vs LK6 unexplained E_res (red) map
onto the standing debug-view palette; add Purple (expression deformation)
and Cyan (admitted supports) to the v6-012 spec. Live input: no
encode/decode roundtrip; LK6 fallback retained.

## 11b. Witness results (2026-12-21)

- **v7-001** (`verifier/v7/runs/v7-001/`): synthetic articulated head;
  composed regressors exact (1.7e-16); sparse Δψ exact; requested-supports
  byte-exact at 7.7 % of skinning work; f32 eval-order error 5.2e-8 isolated.
  Correction recorded: brief §5's R_joint×B_expr form invalid; exact form
  is offline J_regᵀ·B (joints regress pre-pose in SMPL/FLAME).
- **v7-002** (`verifier/v7/runs/v7-002/`): ndarray2 @ 8d8e8aa, rustc
  1.100.1 release, 2.1 GHz x86 VM. batched_gemm_f32: 198 ns per tiny
  (24×8@8×16) GEMM — per-call overhead dominates (batch loop confirmed as
  physical implementation). quat_mul_x16: 1.5 ns/quat (loop vectorizes at
  this width — caveat theoretical here). vssin: ~2.0 ns/lane scalar — the
  one real physical caveat. PmMacWide: 128 ns per 64-lane full-magnitude
  product fold. Implication: prepared-composition arms win on physical
  overhead too, not just algebra.
- **v7-003** (`verifier/v7/runs/v7-003/`): Rodrigues matrix ≡ quaternion
  path to 1.8e-15 (convention: axis = θ, angle = ‖θ‖, Hamilton q v q*);
  skew-store and barycentric-fold eliminations exact (0.0); antipodal ≡
  transpose (0.0); wraparound 4.4e-16; 1000-step incremental quat
  composition drift 1.2e-14 with per-step renormalization.

## 12. Next witnesses (execution order deliverables 3–8)

- v7-004 covariance selective observation on the 8-clip suite: innovation
  vs fixed threshold vs RollingFloor (with CC's gate rates matched).
- v7-005 signature discrimination: ordered expression pairs on synthetic
  trajectories + real clip expression segments.

(v7-001/002/003 executed — see §11b. Remaining: v7-004, v7-005, then the
jc/pillar prove() status runs and the HEVC x265 derivative. Jan's stated
next priority: selective articulation end-to-end cost — changed-DoF-only
forward model vs full, upstream intermediates included.)

Deliverable-2 matrix above is the standing census; deltas to be posted to
EXO-631 as each witness lands. No merges; research only; R=4 planning-only;
face-derived material local.
