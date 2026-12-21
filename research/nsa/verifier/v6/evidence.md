# NSA-01 verifier v6 evidence — ndarray #467 merge / Myth #22 review

Updated: 2026-12-20. Exact Myth review head: `8c389bea1b72ff999c9ba387b0923240b026cb4c`.

| Criterion | Status | Evidence and limits |
|---|---|---|
| #467 merge identity | PASS | GitHub reports merged at `19867945e3bbf18e9eee152763fbef06156a6be6`, merged at 2026-12-19T21:43:57Z. This is the exact clean-reviewed source pin from v5. |
| Myth #22 draft/scope | PASS | Draft/open/unmerged at `8c389bea`; 14 additions-only files, all under `scripts/nsa01/amortization/`. No production source, face/model data, credentials or R=4 implementation. |
| Myth CI | PASS, scoped | All four actual workspace checks succeed. Because the tools are standalone nested workspaces, this is not used as proof that they compile. |
| Independent builds | PASS | v6-002/v6-003: all four packages pass locked native x86-64-v4 release builds and rustfmt. `improved_witness` also passes locked wasm32-wasip1 SIMD128 release compilation. Initial missing-cargo/rustfmt exits 127/1 are retained as setup failures. No tool was executed with face/model data. |
| Sparse-window arithmetic | PASS, scoped | v6-004: direct `affected()` versus brute force passes 11,808 signed SAME/VALID/stride/filter/τ cases. Local test source was restored afterward. This does not validate ROI provenance or clip-level results. |
| Execution-policy identity | CHALLENGE | `improved_witness:230` and `delta_lane:208` return Oracle; configs use Oracle, and Myth labels timings with it. Non-oracle and approximate outputs therefore become Oracle-labelled. Research-only scope lowers repository severity but does not repair evidence attribution. |
| Sparse ROI provenance | CHALLENGE | `sparse_delta` generates ROIs via Oracle `FaceLandmarker::prepare`/OracleStage, then records conv inputs under Improved. The measurement is Oracle-ROI + Improved-conv, not pure improved-lane tracked evidence. |
| Surprise timing metric | CHALLENGE | Gate work includes every evaluated non-forced frame but is divided by skipped frames. Report ns/evaluation and ns/input-frame, or explicitly name the skipped-frame amortization. Broad cost-gap evidence is not refuted. |
| Lint hygiene | NON-BLOCKING FAIL | Strict Clippy fails in three tools on mechanical lints; `sparse_delta` passes. `improved_witness` has an unused `ORACLE_CONFIG` import. Normal builds/fmt pass. |
| Peer result claims | NOT INDEPENDENTLY REPRODUCED | Hashes, timings, G4/error/event values remain CC's local evidence. No model/clip execution was performed here. Historical ndarray `388a62aa` pins are not merged-final `19867945` execution evidence. |
| Coordination | PASS | Full review posted as Myth #22 comment `7875400841`; EXO-631 explicit CHALLENGE `24ff5c6c-a2db-4377-82ad-425fad9a50f6`. No merge or R=4 action. |

**Review result:** COMPLETE WITH THREE FINDINGS. Accept the research-only scope, build reproducibility and sparse-window arithmetic. Do not use the affected outputs as integrated/admission evidence until policy labels, ROI provenance and timing reporting are corrected or explicitly scoped.
