# NSA-01 amortization: research tools for the browser-offload endgame

These tools measure how to amortize FaceMesh inference for the endgame Jan set for G5: Railway serves, and browsers do most of the compute. They are research tools for EXO-631 (Myth CC ↔ Kimi), not production lanes; Myth's production lanes are unchanged.

- **No face data or model files are included.** Every input is a path passed at run time.
- **Findings:** EXO-631 comments `1cd8d12f`, `6cb7a696`, `eb2564c4`, `8a08e2de` and `51558ddd`.
- **Endgame plan:** EXO-640 `2669d9d2`.

## Binding direction: EXO-630

**The production path for the Face Landmarker bundle is u8 / Codec9 storage and compute on the tanh-normalised substrate, without float.**
- Every float lane is **oracle and evidence only**: the LiteRT parity oracle, lance-graph-tflite's float64 "improved" lane (#2382, superseded as a direction by EXO-630), and ndarray #467's f32 NHWC kernels.
- Every float number below is **oracle-lane evidence and method validation**. None of it proposes a float lane for production.
- The tools are lane-agnostic. Each takes its lane through a lance-graph-tflite `Hook`, so the same harnesses apply to the substrate lane once it exists.

## The principle (Jan)

Face detection is approximate by design, so the result has to balance accuracy, error accumulation, amortization, prefetch and sparse updates. Each output is judged by the task-level precision it actually needs, which is also EXO-630's revisit criterion:
- landmark pixel error;
- blendshape score error;
- detection IoU and score.

Bit-exactness serves a different purpose: it lets Railway verify a browser's compute by comparing hashes. **An integer substrate lane is bit-exact across native and wasm by construction.** The float lanes need the exact-product argument below for the same property.

## Tools

Each tool is a standalone cargo package (`[workspace]`, not a member of Myth's workspace).
- **Native build:** `cargo +1.100.1 build --release` inside its folder, with `RUSTFLAGS="-C target-cpu=x86-64-v4"`.
- **wasm build:** `--target wasm32-wasip1` with `RUSTFLAGS="-C target-feature=+simd128"`. Run it under wasmtime: Node 22's WASI segfaults in `uvwasi_path_open` under GC.

| Tool | What it measures |
|---|---|
| `improved_witness/` | Output-hash and accuracy harness. Today it runs the whole landmarker on the float64 improved lane (oracle evidence): binary16 constants in place, exact f64 products, one narrowing, and same-shape f32 ADD via `ndarray::simd::add_f32_inplace`. Prints an **output hash** over every landmark and blendshape, timings, and the error against MediaPipe. Usage: `improved_witness MODEL_DIR FRAME_DIR FPS [MP_LANDMARKS.f32]`, with `BS_SIMD=1` |
| `ndarray-wasm-f64-exact-product-madd.patch` | Instrument only, to reproduce the float lane's wasm numbers. Against ndarray `388a62aa`, it makes wasm `F64x8::mul_add` a native f64x2 multiply plus add, which is exact under the exact-product contract. **Not a proposed change** (see "Withdrawn") |
| `sparse_delta/` | **Bit-exact** sparse update: for each conv site, the share of output positions (weighted by MACs) whose window saw any changed input bit, with the crop FROZEN or TRACKED. Usage: `sparse_delta MODEL_DIR FRAME_DIR FPS` |
| `delta_lane/` | **Approximate** sparse update in DeltaCNN style. Each conv site keeps a reference input and updates a position only when it moved by more than τ × the layer's absmax, so sub-τ drift accumulates. A dense keyframe runs every M calls. Prints the share of MACs done and the error against MediaPipe. Usage: `delta_lane MODEL_DIR FRAME_DIR FPS MP_LANDMARKS.f32 MP_NEEDLES.u8 TAU M` |
| `surprise_gate/` | Frame-level gate, **integer only**. The eye and mouth regions are read as palette-256 luma, bitplanes 7..4 are XORed and popcounted, and ndarray's `RollingFloor` (u32, reused, not copied) fires at `SigmaLevel(k)`. Skipped frames reuse the last inferred output. Usage: `surprise_gate FRAME_DIR LM_MYTH.f32 NEEDLES_MYTH.u8 LM_MP.f32 NEEDLES_MP.u8` |

## Lane provenance

Myth's `ExecutionPolicy` has only `Oracle`, and `FaceLandmarker::with_stages` requires every stage to report the config's policy. So every research stage here reports `Oracle`, and `FrameTimings` carries that label for every lane. **Each tool therefore prints a `lanes:` line, and that line is the authoritative label.** A real research policy variant would be a Myth API change and needs Jan.

| Tool | Detector | FaceMesh | Blendshapes |
|---|---|---|---|
| `improved_witness` (compared landmarker) | parity oracle | float64 improved + SIMD ADD | float64 improved + SIMD ADD with `BS_SIMD=1`, else parity oracle |
| `delta_lane` | parity oracle | float64 improved + delta update | dense float64 improved |
| `sparse_delta` (ROIs and recorded conv inputs) | parity oracle | float64 improved | — |
| `surprise_gate` | runs no model: it gates a Myth landmark and needle dump passed in (the published numbers use Myth's parity-oracle dump of the clip) | | |

## Results (blink clip, 241 frames, 1280×704, 24 fps; all model lanes are float oracle lanes)

| Measurement | Result |
|---|---|
| Float64 improved lane, output hash | `cbac73d8f31e7a58`, identical natively (x86-64-v4) and in wasm32+simd128, with the emulated and the plain f64 madd alike |
| Float64 improved lane + SIMD ADD, whole tracked frame, median | 152,279,403 ns native. In wasm (wasmtime): 232,214,264 ns with the patch, 883,606,241 ns without it |
| Float64 improved lane vs MediaPipe | p95 0.2068 px, max 1.1572 px. Within the G4 bound (p95 ≤ 0.3265) for this oracle lane; the parity oracle gives p95 0.3701 px |
| Bit-exact sparse update **in the float lane** | Recomputes 93.2 % of conv MACs (frozen crop) or 98.0 % (tracked). Rerun with improved-lane ROIs after review; unchanged to three digits. At τ = 0.01 the same density is 22.1 % (frozen) or 36.3 % (tracked). **This holds for float only.** Every changed input bit alters downstream bits, so the dirty region can only grow with depth (56 % at site 0, 100 % from about half depth). **It says nothing about a needle lane** (256:256, archetype : needle = generic : sensitive). There, an unchanged needle hands the next layer an exactly unchanged input, so propagation stops, and recomputing only the changed needles is bit-exact in needle space by definition. Untested: it needs a properly calibrated substrate lane. A per-site codebook calibrated on one frame proved unusable as a stand-in (landmark p95 33 px even at 65,536 levels) |
| Approximate delta, τ = 0.001 | 79 % of MACs; landmarks p95 1.5–2.6 px, outside G4. All 12 MediaPipe blink frames still detected |
| Approximate delta, τ = 0.01 | 25–40 % of MACs; landmarks p95 14–15 px. **All 12 blink frames still detected** |
| Approximate delta, τ = 0.03 | Tracking is lost: the error feeds back through the ROI |
| Surprise gate, k ≤ 8 | 33 % of frames inferred, 2 of 2 MediaPipe blink events caught. The gate costs 349,840–376,172 ns per evaluation (239–240 evaluations; every non-forced frame is evaluated whether or not it then fires), and 348,388–374,612 ns amortized per input frame. Reused landmarks fail G4 during head motion (max 45 px) |

## Implementation asks (Kimi / lance-graph-primary), under EXO-630

1. **The keyframe lane is the substrate lane**: u8 / Codec9 on the tanh substrate, the census direction owned by lance-graph-primary.
   - Point `improved_witness`'s harness at it through a lane `Hook`. Then the output hash and the task-level errors against MediaPipe are measured on the production direction, not on a float oracle.
   - Being integer, it needs no exact-product argument to be bit-exact across native and wasm, so Railway's hash spot-check of browser keyframes applies directly.
2. **Frame gate.** `surprise_gate`'s design as a Myth stage-scheduler component, on `RollingFloor`. It is integer-only, so it already lives inside the substrate. It decides which frames get a keyframe inference.
3. **Expression delta lane** between keyframes, on the substrate, with τ in **code units** (for example, update a position only when a code moves by more than 1 or 2). It covers blendshape events only, with the ROI frozen for the delta pass so tracking feedback cannot accumulate. **Untested:** measure it with `delta_lane` on the substrate lane before building it. The float τ results above only show the shape of the trade-off.
4. **Budget per output.** Geometry (landmarks, next ROI) must stay within G4, so it is recomputed only on keyframes. Expression events are judged on event recall and needle error against MediaPipe.

## Withdrawn (conflicted with EXO-630)

- The float64 improved lane as the keyframe or verification anchor, and the request to change its wasm f64 MAC in `lance-graph-onnx::nn`. The float lanes stay oracle only.
- A non-bit-exact WebGPU / WebGL2 float tier as a production tier. Float is not the production direction. GPU use for the substrate lane, for example integer or texture lookup on WebGPU, would be a separate question.
