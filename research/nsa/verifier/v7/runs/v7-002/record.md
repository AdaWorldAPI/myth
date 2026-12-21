# v7-002 record — physical throughput probe (ndarray2 @ 8d8e8aa)

Date: 2026-12-21. Crate: `throughput-probe` (this dir), path-dep on
`/mnt/agents/ndarray2`, features std+linalg, rustc 1.100.1 --release,
CARGO_TARGET_DIR=/tmp/v7target (the /mnt/agents mount is no-exec).
Host: 2 vCPU 2.1 GHz x86_64 (AVX2-class VM; AVX-512 claims NOT made here).

Medians of 7 runs:

| Kernel | Shape | ns | per-unit reading |
|---|---|---|---|
| `batched_gemm_f32` | 32 × (24×8 @ 8×16) | 6,337 | 198 ns per tiny GEMM — per-matrix call overhead dominates at FLAME scale; the batch loop is the physical implementation (brief §4 caveat confirmed) |
| `quat_mul_x16` | 16 quat muls | 23.5 | 1.5 ns/quat — explicit loop vectorizes fine at this width; caveat theoretical at our scale |
| `vssin` | 1,024 f32 lanes | 2,023 | ~2.0 ns/lane — scalar transcendental inside batching CONFIRMED; the one kernel where the physical caveat bites |
| `PmMacWide` fold | 16 × 64-lane full-magnitude products | 2,054 | 128 ns per 64-lane product (accumulator init included); ~2 ns/lane-product, Codec9-exact |

## Implications for the reuse matrix

- Rodrigues at facial joint counts (≤20 rotations/frame): quaternion path
  cost is negligible (~30 ns); vssin/vscos path costs ~40 ns per rotation at
  20 lanes — still negligible per frame but NOT vectorized; LUT9 coded
  approximation only worth it if sin/cos volume grows (batch skinning of
  many vertices with per-vertex angles — not our shape).
- Joint-regression/skinning matvecs at 24×8 scale: per-call overhead means
  the prepared-composition arms (F/E from v7-001) win not just on algebra
  but on physical overhead — one composed matvec beats 3 axis matvecs +
  32-batch loops.
- PmMac weighted fold is ready for the LBS/landmark coded arms: 128 ns per
  64-lane product with exact cancellation; 66,051-step bound per the
  closure matrix (verify scale applicability per witness, §7 of the
  design doc).

## Falsifier

None fired; all four kernels physically executed with medians. Caveat:
single-VM numbers; do not generalize to RPi (ARM NEON) or WASM — separate
runs required there per brief §4.

Note: an intermediate run.log (with a const-folded quat benchmark,
since fixed with black_box in src/main.rs) is excluded from publication as
a stale intermediate; final medians above.
