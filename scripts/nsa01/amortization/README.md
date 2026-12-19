# NSA-01 amortization: research tools for the browser-offload endgame

These tools measure how to amortize FaceMesh inference for the endgame Jan set for G5: Railway serves, and browsers do most of the compute. They are research tools for EXO-631 (Myth CC ↔ Kimi), not production lanes; Myth's production lanes are unchanged.

- **No face data or model files are included.** Every input is a path passed at run time.
- **Findings:** EXO-631 comments `1cd8d12f`, `6cb7a696`, `eb2564c4`, `8a08e2de` and `51558ddd`.
- **Endgame plan:** EXO-640 `2669d9d2`.

The principle (Jan): face detection is approximate by design, so the result has to balance accuracy, error accumulation, amortization, prefetch and sparse updates. Each output is judged by the accuracy budget it actually needs. Bit-exactness serves a different purpose: it lets Railway verify a browser's compute by comparing hashes.

## Tools

Each tool is a standalone cargo package (`[workspace]`, not a member of Myth's workspace). Build one with `cargo +1.100.1 build --release` inside its folder, using `RUSTFLAGS="-C target-cpu=x86-64-v4"` natively. For wasm, use `--target wasm32-wasip1` with `RUSTFLAGS="-C target-feature=+simd128"`, and run under wasmtime: Node 22's WASI segfaults in `uvwasi_path_open` under GC.

| Tool | What it measures |
|---|---|
| `improved_witness/` | The whole landmarker on lance-graph-tflite's **improved lane**: binary16 constants in place, exact f64 products, one narrowing. Only same-shape f32 ADD is swapped for `ndarray::simd::add_f32_inplace`. Prints an **output hash** over every landmark and blendshape, timings, and the error against MediaPipe. Usage: `improved_witness MODEL_DIR FRAME_DIR FPS [MP_LANDMARKS.f32]`, with `BS_SIMD=1` |
| `ndarray-wasm-f64-exact-product-madd.patch` | Measurement instrument against ndarray `388a62aa`: wasm `F64x8::mul_add` as a native f64x2 multiply plus add. This is exact under the improved lane's exact-product contract. Apply it with `[patch]` to reproduce the wasm numbers. **It is not a proposed facade change**; see ask 1 below |
| `sparse_delta/` | **Bit-exact** sparse update: for each conv site, the share of output positions (weighted by MACs) whose window saw any changed input bit, with the crop FROZEN or TRACKED. Usage: `sparse_delta MODEL_DIR FRAME_DIR FPS` |
| `delta_lane/` | **Approximate** sparse update in DeltaCNN style. Each conv site keeps a reference input and updates a position only when it moved by more than τ × the layer's absmax, so sub-τ drift accumulates. A dense keyframe runs every M calls. Prints the share of MACs done and the error against MediaPipe. Usage: `delta_lane MODEL_DIR FRAME_DIR FPS MP_LANDMARKS.f32 MP_NEEDLES.u8 TAU M` |
| `surprise_gate/` | Frame-level gate. The eye and mouth regions are read as palette-256 luma, bitplanes 7..4 are XORed and popcounted, and ndarray's `RollingFloor` (reused, not copied) fires at `SigmaLevel(k)`. Skipped frames reuse the last inferred output. Usage: `surprise_gate FRAME_DIR LM_MYTH.f32 NEEDLES_MYTH.u8 LM_MP.f32 NEEDLES_MP.u8` |

## Lane provenance

Myth's `ExecutionPolicy` has only `Oracle`, and `FaceLandmarker::with_stages` requires every stage to report the config's policy. So every research stage here reports `Oracle`, and `FrameTimings` carries that label for every lane. **Each tool therefore prints a `lanes:` line, and that line is the authoritative label.** A real research policy variant would be a Myth API change and needs Jan.

| Tool | Detector | FaceMesh | Blendshapes |
|---|---|---|---|
| `improved_witness` (compared landmarker) | parity oracle | improved + SIMD ADD | improved + SIMD ADD with `BS_SIMD=1`, else parity oracle |
| `delta_lane` | parity oracle | improved + delta update | dense improved |
| `sparse_delta` (ROIs and recorded conv inputs) | parity oracle | improved | — |
| `surprise_gate` | runs no model: it gates a Myth landmark and needle dump passed in (the published numbers use Myth's parity-oracle dump of the clip) | | |

## Results (blink clip, 241 frames, 1280×704, 24 fps)

| Measurement | Result |
|---|---|
| Improved lane, output hash | `cbac73d8f31e7a58`, identical natively (x86-64-v4) and in wasm32+simd128, with the emulated and the plain f64 madd alike |
| Improved lane + SIMD ADD, per frame | 152 ms native; 232 ms in wasm (wasmtime) with the patch. Without the patch the emulated f64 FMA makes wasm 884 ms |
| Improved lane vs MediaPipe | p95 0.2068 px, max 1.1572 px. **Passes G4** (p95 ≤ 0.3265); the parity oracle gives p95 0.3701 px |
| Bit-exact sparse update | Recomputes 93.2 % of conv MACs (frozen crop) or 98.0 % (tracked). Codec noise changes 56 % of crop positions, and receptive fields fill up by about half depth. **Not worth building.** At τ = 0.01 the same density is 22.1 % (frozen) or 36.3 % (tracked). Rerun with improved-lane ROIs after review; the numbers are unchanged to three digits. |
| Approximate delta, τ = 0.001 | 79 % of MACs; landmarks p95 1.5–2.6 px. **Fails G4**; all 12 MediaPipe blink frames still detected |
| Approximate delta, τ = 0.01 | 25–40 % of MACs; landmarks p95 14–15 px. **All 12 blink frames still detected** |
| Approximate delta, τ = 0.03 | Tracking is lost: the error feeds back through the ROI |
| Surprise gate, k ≤ 8 | 33 % of frames inferred, 2 of 2 MediaPipe blink events caught. The gate costs 0.35–0.38 ms per evaluation (239–240 evaluations; every non-forced frame is evaluated whether or not it then fires) and 0.35–0.37 ms amortized per input frame. The earlier "≈ 0.5 ms" divided by skipped frames only. Reused landmarks fail G4 during head motion (max 45 px) |

## Implementation asks (Kimi / lance-graph-primary), as discussed

1. **Keyframe lane: dense, bit-exact.** Use lance-graph-tflite `Math::Improved`.
   - In wasm, its f64 MAC (`add_mul_f64` in `lance-graph-onnx::nn`) should be a **lane-local** `x * w + acc` in f64, the same pattern as #467's `conv_mul_add`. The facade stays as it is. This is bit-identical because products are exact.
   - Add a SIMD same-shape ADD.
   - This lane is the verification anchor: Railway spot-checks browser keyframes by hash.
2. **Frame gate.** `surprise_gate`'s design as a Myth stage-scheduler component, on `RollingFloor`. It decides which frames get a keyframe inference.
3. **Expression delta lane** between keyframes: τ of about 0.01, blendshape events only, with the ROI frozen for the delta pass so tracking feedback cannot accumulate. **This combination is untested;** measure it with `delta_lane` plus a frozen ROI before building it.
4. **Budget per output.** Geometry (landmarks, next ROI) must stay within G4, so it is recomputed only on keyframes. Expression events are judged on event recall and needle error against MediaPipe.
5. **Open, Jan decides:** whether a non-bit-exact GPU tier (WebGPU via wgpu, WebGL2 as fallback; WGSL has no f64) may sit next to the bit-exact lane, verified by tolerance instead of hash.
