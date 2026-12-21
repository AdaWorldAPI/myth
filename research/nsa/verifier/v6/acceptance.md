# NSA-01 verifier v6 — merged #467 and Myth #22 review

Created: 2026-12-20. v1–v5 remain unchanged. This version changes scope from implementing the f32 kernels to confirming their merge and auditing CC's Myth #22 amortization research tools.

## Acceptance criteria

1. **Merge identity:** ndarray #467 is merged at reviewed head `19867945e3bbf18e9eee152763fbef06156a6be6`; record exact state and timestamp.
2. **Draft/scope integrity:** Myth #22 remains draft/open/unmerged; changes are confined to `scripts/nsa01/amortization/`; no production lane, face data, model bytes, credentials or R=4 implementation is added.
3. **Reproducibility:** all four standalone packages pass formatting and locked native compilation independently of Myth workspace CI; `improved_witness` also receives a wasm32-wasip1 SIMD128 compile check where supported. No face/model execution is required or claimed.
4. **Execution-policy boundary:** approximate delta and improved/SIMD scratch stages must not be represented as production Oracle policy. Comments saying "label only" do not satisfy an explicit non-oracle integration contract; classify severity by the fact that #22 is research-only.
5. **Sparse/delta semantics:** inspect SAME/VALID geometry, receptive-field dilation, MAC weighting, threshold/reference updates, keyframes and tracked/frozen ROI provenance. Any mismatch between measured lane and claimed lane must be reported.
6. **Surprise-gate semantics:** inspect region/bitplane/popcount/RollingFloor behavior, source-frame reuse, event metrics and timing denominator. Reported ns/frame must identify whether it means per evaluation, per skipped frame, or per input frame.
7. **Evidence limits:** green Myth CI is necessary only for its actual workspace; it is not evidence that nested standalone packages compile or that reported clip results reproduce locally. Peer hashes/timings remain CC evidence unless independently rerun.
8. **Coordination and restrictions:** post explicit AGREE/CHALLENGE findings with exact pins on EXO-631. No merge, production integration, face/model transfer or R=4 code.

Completion requires all safe checks and source review to finish, findings to be recorded in timestamped runs and communicated, and every claim to carry its actual scope.
