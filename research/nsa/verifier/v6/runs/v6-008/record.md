# v6-008 — ndarray resident-primitive audit for NSA-01 (motion-compensated perception)

Run: 2026-12-19T23:01:07Z (UTC). Source: AdaWorldAPI/ndarray @ master (API reads, paths + line refs below).

## RollingFloor — src/hpc/rolling_floor.rs
- SigmaLevel(k): quarter-σ lattice, k in 0..=255; Gaussian | Empirical shape;
  thresholds derived never stored; drift judged by first (1σ) / last (3σ) cut
  motion; recalibrate adopts exact running moments; shade() = how many lattice
  points a response survives.
- observe_batch reproduces the scalar observe/recalibrate stream exactly at
  any chunking (test: arbitrary_batching_equals_scalar_stream).
- VERDICT: sufficient as the shared per-region noise-floor threshold source
  (CC ask 2, EXO-631 comment a3cb1d8d). No new mechanism needed.

## MomentsU32 / moments_u32 — src/hpc/statistics.rs
- Exact (n, Σx, Σx²); merge is plain integer addition → associative,
  commutative, shard-parallel exact; SIMD via U64x8 with 32-bit-split squares,
  drain every 2^28 chunks; float appears only at mean/variance readout.
- VERDICT: this is the power-sum fold skeleton for L1. GAP, honestly recorded:
  positional weighting (Σ code·x, Σ code·y) and per-sign-class (P/N) variants
  do not exist; they are new folds in the same pattern and are the only build
  item the audit found necessary for the centroid-motion-vector claim.

## simd_stride — src/simd_stride.rs
- FACET_BYTES = 16; lut_u8, LookupU16 (const 256-entry), lut9.
- VERDICT: resident FACET STRIDE / LUT9 substrate ops present.

## codec9 — src/hpc/codec9.rs
- EpiLane9, Codec9Runtime (scale), encode/decode batch with presence bitmaps
  (presence is source-owned, per DR pattern), guard_div_operands_pow2
  fail-closed (Pow2DivGuardError), NearestRounding9, Quantized9.
- VERDICT: quantization-residue carrier + saturation/refusal semantics
  available for the mask vocabulary; the radius-DIV saturation caveat
  (#2445) maps to Pow2DivGuardError / saturation census, still required
  before admission.

## Not found / corrections to my own assumptions
- src/hpc/plane.rs is the hyperdimensional Plane (Fingerprint<256>), NOT
  image bitplanes. Bitplane packing (CC's gate) has no resident ndarray
  primitive; XOR on packed codes is available via crate::bitwise. CC's
  planes-7..4 fold would need either resident-code XOR or a small new pack.
- reductions (sum/mean/max/min/nrm2) are float lane — oracle only per
  EXO-630.

## Consequence for the smallest decisive experiment
Arm D (motion-compensated regional delta) needs exactly one new fold
(positional signed moments in the MomentsU32 pattern) plus RollingFloor
thresholds; everything else is resident. Motion-estimation cost is dominated
by that fold, measurable in the same units as CC's 0.08 ns/px sat-sub.
