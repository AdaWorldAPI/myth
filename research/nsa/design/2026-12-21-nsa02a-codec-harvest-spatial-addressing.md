# NSA-02 Amendment A — Native codec harvest and spatial addressing (2026-12-21)

Standing research draft. Owner: Kimi session. Evidence: verifier run v6-012
(`w4_harvest.py`, `harvest_audit.json`, codecview prototype frames). All
pins verified by direct read this session. Face-derived inputs stay local;
this document carries aggregates and source pins only. ns/µs only.

---

## 1. Source harvest — capability census

Classification: **public interface** (link and call today), **decoder
internals** (in the source tree, not exported), **instrumented build**
(patched decoder required), **reconstructed** (inferred from exported
evidence). Cost class: measured (v6-012 or CC) / derived / unknown.

### 1.1 FFmpeg / libavcodec (tag `n6.1.1`; CC's PyAV 19.1 bundles libavcodec 63)

| Capability | Class | Carrier | Notes |
|---|---|---|---|
| Motion vectors, per block, ±direction, quarter-pel | public | `AVMotionVector` side data via `AV_CODEC_FLAG2_EXPORT_MVS` | H.264 export site `h264dec.c:966-975` → `ff_print_debug_info2` (`mpegutils.c`); block shapes 16×16/16×8/8×16/8×8 only; sub-8×8 H.264 splits collapse to 8×8 entries |
| Reference direction (past/future) | public | `AVMotionVector.source` | `source = ±1` only |
| Reference-picture identity | **absent** | — | struct doc: "XXX: set exact relative ref frame reference instead of a +/- 1 'direction'" (`libavutil/motion_vector.h`); `flags` hard-zero ("XXX: does mb_type contain extra information…") |
| QP per block | absent for H.264 | `AV_FRAME_DATA_VIDEO_ENC_PARAMS` | codecview qp overlay is MPEG-2-only (`qp_table.c` ENOSYS otherwise) |
| Prediction partitions (intra/inter mode, sub-MB) | decoder internals | `mb_type` table exists in H.264Picture | passed into `ff_print_debug_info2` but only w/h reach the export; not addressable without patch |
| Coded residual / transform coefficients | decoder internals | H.264 dct coefficients in decode context | no public surface at any level |
| `extract_mvs` example / `codecview` filter | public | `doc/examples/extract_mvs.c`, `vf_codecview.c` | codecview draws MVs (p/b × forward/backward) and MPEG-2 blocks; prototype v6-012 |
| MV export cost | measured (CC) | — | +2,972 ns/frame over plain decode (libavcodec 61, clip 2) |

Export availability by codec in-tree (grep `AV_FRAME_DATA_MOTION_VECTORS`
producers, n6.1.1): H.264, MPEG-1/2/4, H.263 family, RV10/34, VC-1, H.261,
Snow via `ff_print_debug_info2`/`mpegpicture.c:180`. **HEVC/AV1: no export.**

### 1.2 YUView (`b666a90`) — what it actually uses

- H.264-family MVs: through FFmpeg side data (`AVMotionVectorWrapper`) —
  the same public surface as above; YUView adds no new decoder evidence.
- HEVC internals: **instrumented libde265** (`de265_internals_*`, header
  bundled in-tree at `externalHeader/libde265/de265_internals.h`; every
  function resolved optionally at load time, `decoderLibde265.cpp:183-210`).
  Surface: CTB layout + slice index, CB info (coding-block partition +
  mode bits), **PB info with exact `refPOC0/refPOC1` per prediction
  block**, intra directions (luma+chroma), TU info, and
  `SAVE_PREDICTION` / `SAVE_RESIDUAL` / `SAVE_TR_COEFF` whole-image planes.
- AV1 internals: **instrumented dav1d** (IENT fork). Bundled header
  `externalHeader/dav1d/dav1d.h` pins `Dav1dAnalyzerFlags`
  {export_prediction, export_prefilter, export_bitsperblk ("not
  implemented yet"), export_bitsused ("not implemented yet"),
  export_blkdata, export_invisible_frames}; `blockData.h` pins per-4×4
  `Av1Block` with the full BlockLevel (128→8) / BlockSize partition tree.
  Upstream dav1d (`cb287e9`) contains no analyzer API — patch-only.
- VVC: bundled vvdec external headers (public vvdec API; internals not
  harvested by YUView at this pin).
- Licensing: YUView GPL-3 (OpenSSL exception); safe bindings target
  libavcodec (LGPL) with dynamic linking; keep GPL filters out of any
  shipped artifact.

### 1.3 libde265 / dav1d upstream

- libde265 `4fb298e` (master) and tags v1.0.5/v1.0.8/v1.0.15: **no**
  `de265_internals` header anywhere → the stats API exists only in the
  IENT patch line. Cost of adoption: maintain a decoder patch fork, or
  re-apply a minimal stats patch to a pinned upstream. BSD-style? libde265
  is LGPL/GPL-2.1 dual? Check before shipping: **license open item**.
- dav1d upstream: BSD-2; patch re-application is feasible; IENT patch not
  publicly hosted at any reachable repo (clone attempts failed) → treat
  the bundled YUView headers as the spec and re-implement.

### 1.4 Rust bindings

- `ffmpeg-sys-next` (raw, builds/loads libavcodec): exposes
  `AV_FRAME_DATA_MOTION_VECTORS` side data fully; LGPL dynamic-link is
  research-clean. `ffmpeg-next` is maintenance-mode; a thin owned binding
  over sys-next is the lower-risk path for a resident Rust consumer.
- PyAV 19.1 (CC's stack): `frame.side_data[Type.MOTION_VECTORS]` yields
  objects with (source, w, h, src/dst, motion, scale); `flags` not exposed.
- No maintained Rust binding for libde265 stats or dav1d analyzer exists;
  first use would be hand-rolled FFI against the bundled headers.

### 1.5 Classification summary (availability × cost × licensing × target)

| Path | Native Rust | WASM/browser | License | Verdict |
|---|---|---|---|---|
| FFmpeg export_mvs (H.264/MPEG) | yes (sys-next FFI) | no (libavcodec can't ship to browser) | LGPL dyn-link OK | primary prerecorded path; CC already on it |
| libde265 instrumented (HEVC) | yes, patch fork | no | LGPL/GPL — verify | only source of exact refPOC + residual for HEVC |
| dav1d instrumented (AV1) | yes, patch fork (BSD-2 upstream) | no | BSD-2 | cleanest instrumented path; per-4×4 partitions + prediction planes |
| WebCodecs (browser decode) | n/a | yes | W3C/BSD impl. | **no MV/partition exposure** — decode only; must pair with separate evidence (LK6) |
| WebRTC | n/a | partial | — | encoded stream opaque; no MV access; application-level only |
| Hardware decoders (NVDEC/VideoToolbox/MediaCodec/VAAPI) | n/a | n/a | — | no MV/residual surfaces; skip |
| Hardware encoders (live camera) | Pi legacy MMAL: inline MVs (historical, community-documented); **rpicam-apps/libcamera main: verified absent** (`options.hpp` has `inline_headers` only) | — | — | live camera keeps LK6 path; no mandatory encode roundtrip (Amendment §6 honoured: none introduced) |
| Raw camera frames | yes | yes (getUserMedia) | — | LK6 + temporal prediction path — unchanged from NSA-01 |

## 2. Codec partitioning as spatial addressing (hypothesis H-SA)

Measured support (v6-012, four clips): 5,327–5,633 MV blocks/frame over
901,120 px — a ~160:1 address reduction the encoder already paid for.
16×16 blocks carry 69–80 % of the mass; 8×8 share rises 11.4 %→14.3 %
from blink to occlusion — **partition granularity tracks content
complexity**, i.e. the encoder adaptively allocates support exactly where
residual energy is hard to predict. That is the same signal LK6's
E_res reports, available before any pixel fold.

Correspondence investigated:

| Codec object | Relational reading | Resident carrier candidate |
|---|---|---|
| coding/prediction block | variable-sized spatial address | DR/DT64 `MapTable` keyed on (frame_version, blk addr); Mask-RISC presence plane at block raster |
| reference picture | sealed version | DT64 version stamp / `SchemaRev`-style sealing; the DPB *is* a version store |
| motion vector | positional relation (src_blk → dst_blk) | Quack relation R(dst, src, motion); fused select+fold answers "what moved here" without materializing a flow field |
| prediction mode | applicable execution law | guard column: inter → transport admissible; intra → abstention (transport abstention = Amendment §2 intra row) |
| residual evidence | selective refinement driver | missing for H.264 (no surface); HEVC/AV1 instrumented only — see §3 |
| MV absence (intra block) | transport abstention, **not zero motion** | presence plane bit; preserves Codec9 zero law (observed zero = a real zero vector export, counted separately in v6-012) |

Comparison against fixed 10×6 grid and 31×31 patches:
- Fixed grid: uniform cost, blind support size. LK patches: anatomy-driven,
  31×31 ≈ 961 px fixed. Codec partitions: content-adaptive, 8×8–16×16
  (64–256 px), already computed, aligned to the actual prediction
  semantics of the bitstream.
- **Where reuse wins:** transport (CC's mv+median), per-region agreement
  and escalation *support selection* — anywhere the question is "where did
  the encoder spend unpredictability".
- **Where it loses:** expression semantics — a smirk does not respect
  macroblock boundaries; landmark-anchored patches stay for L2 refinement.
  Verdict: codec partitions are an L0/L1 addressing structure, never the
  L2 owner. They do not replace the observation ladder; they shorten its
  L0→L1 leg.

Direct positional access with existing primitives: a block-raster presence
plane + `Cube::support`-style scatter-OR gives "which landmarks does this
block support" in the quack-01 pattern (witness-carried, no dense table);
`lower_sel` + terminal fold gives per-block aggregation; RollingFloor on
per-block residuals (HEVC/AV1) gives thresholds. No new mechanism needed
for the addressing layer itself.

## 3. Motion evidence vs residual evidence (four distinct residues)

| Quantity | Definition | Source | Status |
|---|---|---|---|
| codec prediction residual | coded transform coefficients of prediction error | HEVC: SAVE_TR_COEFF/SAVE_RESIDUAL (instrumented); AV1: recon − export_prediction; H.264: **no surface** | H.264 MISSING (data access); HEVC/AV1 DERIVED |
| reconstructed pixel difference | current recon vs reference recon at transported position | export MVs + decoded frames | available; costs one gather, no extra image |
| LK unexplained energy E_res | Et − bᵀA⁻¹b | five/six-fold LK6 (v6-009) | VERIFIED, 6.6 ns/px scalar |
| semantic prediction error | transported state vs neural reference | Myth reference + deviation overlay | consumer-side, NSA-02 §5 |

Relationship, empirical plan (not yet run — assigned, no CC duplication):
on the instrumented HEVC/AV1 path, rank per-block codec residual against
LK6 E_res on the same blocks; hypothesis: codec residual ⊂ (noise +
quantization + model error) while E_res adds brightness-constancy model
error — the two agree on "unpredictable" blocks and disagree exactly on
illumination (codec residual large under QP-driven texture change, E_res
small behind the unipolar gate). Smallest falsifier: on the lighting clip,
per-block codec residual does not rank above geometric clips once QP is
controlled — then codec residual is compression evidence, not perception
evidence, and must never gate escalation alone.

## 4. Reference-frame provenance audit (CC-facing)

Recoverable exactly today: pict_type, key flag, pts/dts, GOP boundary
positions, per-block direction and (HEVC instrumented) refPOC0/1.
Inferred (CC's fc91f32f method): which picture a B-frame vector references
— scored against landmark displacement, correct on the measured GOP
(I B₁ B₂ B₃ P pyramid, clip 6's re-keying included), but **it is
reconstruction, not decoder truth**: any export giving only ±1 cannot
distinguish B₂-forward-to-B₁ from B₂-forward-to-P without the pyramid
assumption. Unavailable generically: reference-list indices, weighted-pred
parameters, subpixel phase beyond quarter-pel grid.
**Challenge carried to CC:** label transported-reference semantics as
inferred-per-GOP-structure wherever they feed escalation; re-score the
pyramid reading on any clip whose GOP shape differs (open-GOP, more
B-layers, I-frames mid-stream) before generalizing.

## 5. YUView-inspired Myth debug view — specification (hand-back to CC)

Four independently switchable overlay layers, consuming resident
observations only (no new physical owner; each layer is a fold over an
existing carrier, drawn at presentation):

| Layer | Colour | Carrier (existing owner) |
|---|---|---|
| native decoder MVs | blue | AVMotionVector side data stream (per-frame, borrowed) |
| transported screen-space regions | green | CC's transport state (landmark × motion block) |
| deviation from neural reference | red | E_res / ordinal mass vs RollingFloor thresholds |
| selective refinement / reinference requests | yellow | escalation gate decisions (lid8/cons/MV-gate rules) |

Optional layers: partitions (HEVC/AV1 instrumented or H.264 w/h only),
refPOC identity (instrumented), prediction mode (instrumented),
motion-evidence presence (missing-MV share per neighbourhood — CC's (a)),
residual magnitude (instrumented), temporal prediction (prefetch vectors),
tracking uncertainty (RollingFloor σ level).

Prototype executed locally (v6-012): two frames of the rotation clip
rendered through FFmpeg codecview (`-flags2 +export_mvs -vf
codecview=mv=pf+bf+bb:mv_type=fp+bp`); artifacts
`codecview_mid.png`, `codecview_late.png` — **LOCAL ONLY, not published**
(face-derived imagery; see verifier/v6/runs/v6-012/PNGS-LOCAL-ONLY.md).
This is layer 1 only, research quality. Implementation hand-back: CC's
harness draws layers 2–4 from its own transport/gate state (it owns those
owners); a shared frame-indexed overlay PNG per clip at the same decimate
cadence as existing dumps keeps costs bounded and face data local.

## 6. Execution ladder (Amendment §7) — executable levels today

| Level | Content | Executable now? | Gap class |
|---|---|---|---|
| L0 | decoder metadata + spatial support (MVs, partitions, GOP) | yes for H.264 prerecorded (public); HEVC/AV1 instrumented | none for H.264; patch fork for HEVC/AV1 |
| L1 | prepared positional selection + motion transport | yes — CC measured (transport +0.03 % of inference cost class) | binding (Myth scheduler) — research wiring only so far |
| L2 | residual-driven selective refinement | LK6 E_res yes (v6-009); codec residual no (H.264) | missing data access (H.264); missing lowering (codec residual → gate) |
| L3 | regional temporal trajectories | partially — RollingFloor + curve prefetch (CC cfc19c8b) | missing primitives: positional signed moment folds (the ONE ndarray build item, v6-008) |
| L4 | selective neural reinference | yes — CC's gate family (cons/eye8/lid8/MV-gate) | calibration (per-region floors), CC-owned |
| L5 | versioned semantic world-model update | yes in substrate (DT64 sealing, Quack relations); not wired to perception | binding (glove layer), no new mechanism |

## 7. Falsifiers

1. H-SA falsifier: on clips where the face moves against a static
   background, codec partitions inside the face box carry no finer
   granularity than the fixed 10×6 grid (partition complexity concentrated
   off-face) → addressing win is background luck, adopt only off-face.
2. Residual falsifier: §3 ranking test fires (codec residual gates
   illumination) → codec residual barred from escalation.
3. Provenance falsifier: a GOP structure where pyramid scoring picks the
   wrong reference at >5 % of moving cells (measurable against
   instrumented refPOC on HEVC re-encodes of the same clips) → CC's
   transport must seal versions per-GOP, not per-assumption.
4. Ladder falsifier: L1 transport + L2 selective LK does not beat pure
   stride at matched rate on clip 6 (fast motion) — already fired on
   60b51f46 for MV-only; the composition falsifier stands open.

Research witnesses only; no merges; no new production dependencies.
