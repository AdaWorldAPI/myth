# v6-012 — NSA-02 Amendment A witness: native codec harvest audit (2026-12-21)

Scope: decoder source harvest + decoder-surface audit, executed locally with
the same stack CC uses (PyAV 19.1.0, libavcodec 63.24.100). Four of the eight
local clips (blink, rotation, speech, occlusion — fixture identities as in
v6-010). Aggregates only; face data local. Times: wall clock of the audit
pass (decode + export), 8.56–8.97 ms/frame single-thread Python — an audit
cost, not a production claim (CC's export delta of +2,972 ns/frame on
libavcodec 61 is the measured incremental cost of the MV materialization).

## Source pins (harvest)

| Source | Pin | What was read |
|---|---|---|
| YUView | `b666a90` (2026-11-19) | `AVMotionVectorWrapper`, `decoderLibde265.{h,cpp}`, bundled `externalHeader/libde265/de265_internals.h`, bundled `externalHeader/dav1d/{dav1d.h,blockData.h,picture.h}`, `decoderDav1d.{h,cpp}` |
| FFmpeg | tag `n6.1.1` (sparse, pinned by tag) | `libavcodec/mpegutils.c` (`ff_print_debug_info2`, `add_mb`), `libavcodec/h264dec.c` (export site), `libavcodec/decode.c` (`EXPORT_MVS` → `AV_CODEC_EXPORT_DATA_MVS`), `libavcodec/avcodec.h`, `libavutil/motion_vector.h`, `libavutil/frame.h`, `libavfilter/vf_codecview.c`, `libavfilter/qp_table.c`, `doc/examples/extract_mvs.c` |
| libde265 | `4fb298e` (2026-09-30), shallow master | upstream has **no** `de265_internals` API; `de265.h` checked at master and v1.0.5/v1.0.8/v1.0.15 tags — absent everywhere |
| dav1d | `cb287e9` (2026-12-16), shallow master | upstream has **no** analyzer API (history grep: only an unrelated hit) |
| rpicam-apps | `main` @ fetch 2026-12-21 | `core/options.hpp` (`inline_headers` only), `encoder/h264_encoder.cpp` — **no** inline MV option |
| Rust bindings | crates.io | `ffmpeg-next` (maintenance mode), `ffmpeg-sys-next` — side data reachable through their frame APIs |

## Measured on the local clips (PyAV, `flags2=+export_mvs`)

- MV counts 1.28–1.36 M per clip ≈ CC's posted 1.22–1.37 M — the audit
  reproduces CC's inventory population.
- GOP on all four: 1 I / 60 P / 180 B, 241 frames, matching CC.
- Block shapes (partition evidence in the export): 16×16 dominates
  (69–80%), 8×8 rises from 11.4 % (blink) to 14.3 % (occlusion), 16×8/8×16
  12–17 %. Partition granularity tracks content complexity.
- `source`: −1 (past) ≈ 60 %, +1 (future) ≈ 40 % — bidirectional evidence;
  quarter-pel everywhere (`motion_scale = 4`, 4/4 clips, 100 %).
- Truncation identity `src = dst + trunc(motion/scale)`: 0 violations in
  5.29 M vectors — the export is self-consistent with its documented law.
- `flags`: **unexposed by PyAV and hard-zero upstream** (`add_mb` sets
  `flags = 0` with the upstream comment "XXX: does mb_type contain extra
  information that could be exported here?") — partition mode, skip and
  intra are NOT in the export.
- Side data present per frame: `SEI_UNREGISTERED` + `MOTION_VECTORS` only.
  No `VIDEO_ENC_PARAMS` → no QP table on this path (qp overlay path in
  codecview is MPEG-2-only by source: `ff_qp_table_extract` returns
  ENOSYS unless type == MPEG2).

## Provenance audit (Amendment §4) — verdicts

- **Exact, no inference:** pict_type, key flag, pts/dts, GOP boundaries,
  MV (source direction, block support, src/dst, motion, scale) and its
  truncation law.
- **Unavailable via the generic export:** reference-picture identity. The
  struct's own doc admits it: "XXX: set exact relative ref frame reference
  instead of a +/- 1 'direction'" (`libavutil/motion_vector.h` @ n6.1.1).
  CC's B-pyramid reading (fc91f32f) is a scored inference against landmark
  displacement — it cannot generalize beyond the measured GOP structures by
  construction, and must stay labelled as such.
- **Exact only in instrumented builds:** per-PB reference POCs
  (`de265_internals_get_PB_info(refPOC0, refPOC1, ...)`, HEVC, IENT patch),
  AV1 block data + prediction planes (IENT dav1d fork analyzer flags:
  `export_prediction`, `export_prefilter`, `export_blkdata`, with
  `export_bitsperblk`/`export_bitsused` marked "Not implemented yet" in the
  bundled header), residual and transform coefficients
  (`DE265_INTERNALS_DECODER_PARAM_SAVE_{PREDICTION,RESIDUAL,TR_COEFF}`).
- **H.264 residual:** no public surface in FFmpeg (decoder-internal only);
  not in export_mvs (CC's ask 3 answered: none exists there).

## Artifacts

- `w4_harvest.py` (this witness), `harvest_audit.json` (per-clip aggregates),
  `codecview_mid.png` / `codecview_late.png` (two prototype overlay frames,
  rotation clip: blue-green codecview MV overlay = Amendment §5 layer 1) —
  **PNGs kept local only** (face-derived imagery), see PNGS-LOCAL-ONLY.md.

Research only; no merges; R=4 planning-only; face-derived inputs local.
