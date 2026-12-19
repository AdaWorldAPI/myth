# NSA-01 tools: the P3 coded Blendshape lane, its DIV guard and residue arms

These are research tools for EXO-631 / NSA-01 (Myth CC ↔ Kimi). They contain no face data and no model files. Every input is passed in as a path at run time.

- **Not a production lane.** Myth's Blendshape stage still runs the oracle lane only (EXO-640 rules).
- **Findings and witness hashes** are on Linear EXO-631, thread `0edecc71`.

## Files

| file | what |
|---|---|
| `p3_ablation.py` | lance-graph #2421's exact-sums Codec9 simulation ("P3"), plus switchable arms. Run with no arm variable set, it reproduces P3 byte for byte. |
| `weakcue.py` | Two measures per arm: weak unilateral cues on strong bilateral movement, and the eyeBlink extra-crossing case list |
| `summarize.py` | Support, L1, direction, jawOpen, blink, squint and bilateral totals for one arm |
| `guardparity/` | Rust parity check of ndarray #466 `guard_div_operands_pow2::<R>` against P3's guard, on the DIV operand pairs P3 dumps |

## Arms in `p3_ablation.py` (environment variables)

| variable | effect |
|---|---|
| `P3_ROUND=even\|away` | Rounding at every internal site: `np.round` (as P3 shipped) or the owner law: \|x\| half-up, then sign |
| `P3_FIX_BEFORE=K`, `P3_FIX_ONLY=p,q` | Oracle substitution of the first K ops, or of the listed ops |
| `P3_EXACT_OP=p,q`, `P3_EXACT_SAT=1\|0` | The listed binary op computed in f64 from its coded operands, either clipped as the table read would see them or wide |
| `P3_CAL_SCOPE=entry\|all` | Diagnostic: extends the calibration with the even held-out faces. Evaluate with `ROWS=odd` |
| `P3_POW2_DIV=1` | The power-of-two DIV guard: both operands shifted by a common 2^k before the table read; the rounding follows `P3_ROUND` |
| `P3_POW2_DUMP=file` | Writes every guarded pair as four little-endian int64: n, d, n′, d′ |
| `P3_RES=R` | Residue emulation. Every tensor is carried at needle scale / 2^R; table reads interpolate (linear for rows, bilinear for binary tables). `R=0` reproduces P3 byte for byte |

## Run

```
python -I p3_ablation.py ORACLE MODEL FIXTURE_INPUTS DUMP_DIR
python -I summarize.py DUMP_DIR LABEL        # ROWS=odd|even for a subset
python -I weakcue.py DUMP_DIR LABEL
cargo run --release --manifest-path guardparity/Cargo.toml -- even|away PAIRS.i64
```

The arguments are the same as the original P3:
- `ORACLE` is lance-graph's `crates/lance-graph-tflite/tools/face_models_oracle.py`.
- `MODEL` is the pinned `face_blendshapes.tflite`.
- `FIXTURE_INPUTS` is `tests/fixtures/blendshape-v2-oracle/inputs_67x146x2.f32`.
- `DUMP_DIR` holds a G4 needle dump: `rows.tsv` and `inputs_myth.f32`.

## Results so far (58 ChatGPT IMAGE faces)

- **Parity:** the guard matches ndarray #466 on 16,936 of 16,936 real pairs, in both modes. No refusals fire.
- **Without domain repair:** R = 4 alone does not move the net bias.
- **With domain repair:** entry recalibration plus R = 4 plus the guard reaches oracle-DIV L1 on the held-out faces, with 0 weak-cue erasures and 4 blink crossings.
