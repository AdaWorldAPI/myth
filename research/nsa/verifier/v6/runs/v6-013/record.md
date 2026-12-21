# v6-013 — W-quack-02: prepared resident perception over changing observations (2026-12-21)

The smallest reproducible witness promised in the NSA-02 convergence doc §3.
Crate `quack-reuse-lab` (this directory is the source; path-deps pinned to
lance-graph `47b58c6` main; own workspace, research-only). Built with the
pinned toolchain rustc 1.100.1, `--release`, x86-64 sandbox host. Command:

```
cargo run --release --example reuse
```

## Semantics

One perception question — *of the observed ∧ motion-needed ∧
valid-reference rows, how many motion observations support each region?* —
lowered once (`lower` → `Program`, `CompiledProgram::new`, 4,096 rows, 64
regions, terminal per-region count over resident planes). Then N ∈
{1, 10, 100, 1_000, 10_000} frames mutate **only runtime data**: presence
bits (Mask 0), motion-needed bits (Mask 1), evidence values (Col 1). Table
shape and program unchanged. Every frame's sink is compared byte-for-byte
against an independent scalar oracle; the oneshot arm (re-lowered every
frame) must equal the prepared arm.

## Results (median of 3 runs; per-frame ns, steady state)

| frames | prepared ns/frame | oneshot ns/frame | bind % @ N | oracle |
|---|---|---|---|---|
| 1 | 15,550–16,550 (first-execute warm-up) | 1,900–2,170 | 0.92–0.99 % | PASS |
| 10 | 1,060–1,100 | 880–930 | 1.39–1.42 % | PASS |
| 100 | 1,050–1,070 | 890–920 | 0.14–0.15 % | PASS |
| 1,000 | 1,080–1,090 | 880–890 | 0.01 % | PASS |
| 10,000 | 1,090–1,100 | 910–920 | 0.00 % | PASS |

Binding: `lower()` 179 ns; `lower` + compile (the full bind) 151 ns
(measured apart, medians; both well under one microsecond).

## Reading

1. **Thesis holds.** A prepared positional relational program executes
   across 10,000 frames of pure runtime-data change with byte-equal oracle
   results and **zero rebinding**. Spatial-membership/presence/coordinate
   changes are runtime data under an unchanged prepared program — by
   construction and now by measurement. The only rebinding trigger is a new
   question (changed predicate operand demonstrated: a distinct `Program`,
   accounted as binding cost, never a silent mutation).
2. **Binding amortizes to 0.00 % of per-frame cost by 1,000 frames.**
   The falsifier threshold (binding > execution at 10k) fails by three
   orders of magnitude.
3. **Honest residual.** Prepared execution is consistently ~190 ns/frame
   slower than the oneshot arm (1,090 vs 910). Cause located by source, not
   guessed: the prepared path re-carves its scratch each frame
   (`Scratch::over_for_program` zeroes the carved arena prefix, exec.rs
   `over()`), while the oneshot path zeroes only a fresh allocation of the
   same size. No re-lowering is involved. This is the known scratch-lifetime
   trade, not a convergence defect; a frame-persistent scratch (or
   `Terminal::Keep`) closes it and is a consumer choice, not a new
   mechanism.
4. Absolute cost: ~1.1 µs/frame for the full L1 terminal fold over 4,096
   resident observations. Against CC's class numbers (gate ≈ 31,000–62,000
   ns/frame for the LK folds; one inference 125,117,948 ns) this selection
   stage is ~3 % of the gate and ~0.001 % of an inference.

## Status

Convergence falsifier §7 of the NSA-02 doc: **fails (thesis survives)** at
this scale. Scale caveat, stated: 4,096 rows here vs 901,120 px / ~5,500
codec blocks per frame in the perception workload — the 0.11 cycles/row
anchor was already flagged as not a Myth prediction (#2451), and this
witness measures the binding/execution *ratio*, which is size-insensitive
to first order; the absolute ns at perception scale remain to be measured
on the block-raster carrier (next arm, with the positional moment folds).

Research only; no merges; no production API, owner, store or executor added
or changed.
