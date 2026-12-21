# Decoder motion/structure harvest: what each decoder actually exports (2026-12-21)

## Pinned revisions
| Source | Commit | Date |
|---|---|---|
| FFmpeg master | cc9c63d69236 | 2026-12-19 |
| FFmpeg n6.1.1 (4 files via raw.githubusercontent, in `n611/`) | tag | — |
| YUView | b666a90f8619 | 2026-11-19 |
| libde265 | 4fb298ec1af0 | 2026-09-30 |
| dav1d | cb287e947ecb | 2026-12-16 |
| ChristianFeldmann/libde265 `internal` / dav1d `master` (forks) | 26b3b253 / 0a7f2107 | 2018-10-07 / 2019-03-22 |
| nv-codec-headers / libva | f2053071 / ef55beca | 2026-10-24 / 2026-12-21 |
| crates: ffmpeg-next 9.1.0, ffmpeg-sys-next 9.1.1, rsmpeg 0.18.0, dav1d 0.12.1, rav1d 1.1.0, libde265-sys 0.1.1, openh264 0.9.10 | crates.io | — |

## 1. FFmpeg producers of `AV_FRAME_DATA_MOTION_VECTORS`
I searched every `*.c`/`*.h` file in the tree. Only two libavcodec sites write this side data.
- **`libavcodec/mpegutils.c:152-241` `ff_print_debug_info2`**
  - Called from `h264dec.c:1057`, and through `ff_print_debug_info` (`mpegvideo_dec.c:414`) from mpeg12dec, h263dec (H.263/MPEG-4 family), h261dec, rv10, rv34 and vc1dec.
  - It is gated by `AV_CODEC_EXPORT_DATA_MVS`, which `flags2=+export_mvs` sets (`decode.c:2155-2156`).
- **`snowdec.c:237-260,795`** is the second site.
- Filters also produce this side data from raw frames: `vf_mestimate.c:179` (software) and `vf_mestimate_d3d12.c:601` (D3D12 hardware motion estimation, quarter-pel, `:507`).
- **HEVC, VP8/VP9 and AV1 have no producer** (neither native nor libdav1d).

What `add_mb` exports (`mpegutils.c:34-51`):
- **Block size:** `w = IS_8X8||IS_8X16 ? 8 : 16`, so only 16×16, 16×8, 8×16 or 8×8. Sub-8×8 partitions are collapsed: the 8×8 branch reads one vector per quadrant (`:180-189`). **This contradicts our "16..4" note.**
- **Position:** `dst_x/dst_y` is the block centre (`mb_x*16+8`, `:217`), not its corner.
- **`source`:** `mb->source = direction ? 1 : -1`, where direction is the H.264 list flag (`MB_TYPE_L0`/`L1`, `:158-159`). For H.264, `source` therefore means "list 0 / list 1". It is not "past / future", and no reference index or POC is exported anywhere. `motion_vector.h:28` says: "XXX: set exact relative ref frame reference instead of a +/- 1".
- **Bi-prediction:** one entry per list used (`:177-179`).
- **Intra blocks:** no entry, because they have no list flag.
- **Skip blocks:** exported but indistinguishable from coded blocks. P_SKIP gets `16x16|P0L0|SKIP` (`h264_mvpred.h:970`), and B_SKIP/direct gets derived L0/L1 flags (`:962-968`).
- **`flags`:** always 0 (`:49`).
- **Sub-pel:** `scale = 1 << (1+quarter_sample)`. H.264 passes 1, so scale is 4. Other mpegvideo codecs use `s->quarter_sample`: 2 (half-pel) unless MPEG-4 qpel (`mpegvideo_dec.c:418`).
- **`src`:** `src = dst + motion/scale`, a truncating C division (`:46`).

**Snow** writes `source = -1 - bn->ref`, which is a real reference index, with `motion_scale = 8` (`snowdec.c:253,258`).

## 2. Other exported decoder data
- **Per-macroblock QP is exported** as `AV_FRAME_DATA_VIDEO_ENC_PARAMS` when `export_side_data=+venc_params` is set (`options_table.h:98`):
  - H.264: `h264_export_enc_params` gives 16×16 blocks with `delta_qp = qscale_table - init_qp` (`h264dec.c:911-943`; also present in n6.1.1 at `:835-867`).
  - MPEG-1/2 family: `mpegvideo_dec.c:421-450`.
  - VP9: segment-level QP over real block sizes, filled only when segmentation is enabled (`vp9.c:1539-1584`, `vp9block.c:1294-1299`). This also gives VP9 partition shapes.
- **Prediction mode, partition type and residuals are never exported.** `FF_DEBUG_MB_TYPE`/`FF_DEBUG_QP` only print text to the log (`mpegutils.c:243-298`, "TODO: export all the following").
- **`codecview`** (`vf_codecview.c`) draws three things:
  - MVs filtered by `source` sign and picture type (`:290-323`);
  - QP into the chroma planes through `ff_qp_table_extract` (`:228-258`);
  - `block=1` rectangles from `VIDEO_ENC_PARAMS` (`:260-288`).
- **`qp_table.c`** accepts MPEG2 **and H264** at master (`:43-46`), but MPEG2 only at n6.1.1 (`n611/qp_table.c:43`).
- **`extract_mvs.c`** opens the decoder with `flags2 +export_mvs` (`:117`) and prints every field of `AVMotionVector` (`:72-76`).

## 3. YUView
- **FFmpeg path** (`decoderFFmpeg.cpp:281-307`, option at `:482`):
  - It sets `+export_mvs` and reads only `AVMotionVector`: block = `dst - w/2`, vector = `dst - src` in integer pel, split by `source < 0`.
  - It reads no partitions, QP or residual.
- **libde265 path** (`decoderLibde265.cpp:183-226`) needs a modified library:
  - The internals functions are resolved as optional symbols: `de265_internals_get_{CTB_Info_Layout, CTB_sliceIdx, CB_Info_Layout, CB_info, PB_Info_layout, PB_info, IntraDir_Info_layout, intraDir_info, TUInfo_Info_layout, TUInfo_info, image_plane}` plus `de265_internals_set_parameter_bool`.
  - It looks for a library named `libde265-internals` (`:1002-1005`).
  - `PB_info` returns `refPOC0/1` and two motion vectors per prediction block (`:563-569`). YUView sets `iPOC = 0` with "TODO: How do we get the POC in here?" (`:540-541`), so the stored value is the absolute reference POC.
  - The CB info word packs size, part mode and prediction mode (intra/inter/skip) (`de265_internals.h:82-96`).
  - Prediction, residual and transform-coefficient planes come from `SAVE_PREDICTION/RESIDUAL/TR_COEFF` (`:61-65`).
- **dav1d path** needs a modified library (`libdav1d-internals`, `decoderDav1d.cpp:552-566`):
  - It calls `dav1d_default_analyzer_flags` and `dav1d_set_analyzer_flags` (`:209-211`, `:257-280`) and reads `Dav1dPicture.blk_data`, `pred` and `pre_lpf` (bundled `picture.h:93-100`).
  - Each per-4×4 `Av1Block` carries `bl/bs/bp`, `intra`, `skip`, `ref[2]` (reference-frame slot, not POC), `mv[2]`, `comp_type` and more (`blockData.h:195-212`).
  - YUView renders these vectors with scale 4 (`:731`), but dav1d luma vectors are 1/8-pel (`recon_tmpl.c:965`, `mvx >> (3 + ss_hor)`). This looks like a display-scale error. **UNVERIFIED** for the fork's actual units.
- **HM/VTM:** YUView uses IENT library wrappers (`libHMDEC_get_internal_info`, `libHMDecoder.h:321`; `libVTMDec_get_internal_info`, `libVTMDecoder.h:270`). Whether upstream HM/VTM ship these is **UNVERIFIED**; forks exist at ChristianFeldmann/libHM and libVTM.
- **VVdec:** no statistics code was found in `decoderVVDec.cpp`.

## 4. libde265 upstream (4fb298e)
- `internals` does not occur in any `.h/.cc/.c/.txt/.am` file.
- Only `de265.h` and the version header are installed (`libde265/CMakeLists.txt:78-81`).
- `visualize.h:36-44` exports `draw_CB_grid`, `draw_PB_grid`, `draw_Motion`, `draw_QuantPY` and similar with `LIBDE265_API`. These only rasterise into a caller-supplied buffer, and the header is not installed.
- The real data is in the C++ internals `de265_image::get_mv_info()`, which returns `PBMotion{predFlag[2], refIdx[2], mv[2]}` (`motion.h:37-42`, used at `visualize.cc:295`). Getting at it means compiling against internal headers or patching.
- The internals API exists only on the fork branch ChristianFeldmann/libde265 `internal` (26b3b25, 2018), which contains `de265_internals.{h,cc}`.

## 5. dav1d upstream (cb287e9)
- `include/dav1d/*` has no analyzer API, block data or MVs. The only "motion" hits are the warped/global motion parameters in `headers.h:90-106,433`.
- `Dav1dPicture` has only `reserved[4]` slots (`picture.h:94`).
- The internal `Av1Block` (`src/levels.h:262-295`) has a different layout from the fork's header (no `bl/bs/bp`), so YUView's header is not ABI-compatible with upstream.
- To get this data you would need a patch that copies the block data (with `mv` in 1/8-pel) and the `refidx` → frame mapping from the frame header into a new public struct.
- The fork exists: ChristianFeldmann/dav1d `master` 0a7f210 (2019) has `Dav1dAnalyzerFlags` (`dav1d.h:71-78`) and `blk_data` (`picture.h:97`), but it is about 7 years stale.

## 6. Rust crates
I read the source of each crate and searched all its `.rs` files.
| Crate | What it exposes |
|---|---|
| ffmpeg-sys-next 9.1.1 | `motion_vector.h` bindgen'd (`build.rs:1828`), so the raw `AVMotionVector` struct is available |
| ffmpeg-next 9.1.0 ("maintenance mode", README:7) | `Type::MotionVectors` and `Type::VIDEO_ENC_PARAMS` plus `SideData::data() -> &[u8]` (`side_data.rs:21,317`); no typed struct, you cast yourself |
| rsmpeg 0.18.0 | `unsafe as_motion_vectors() -> &[AVMotionVector]` (`frame.rs:360`) |
| ffmpeg-the-third 6.0.0 | same shape as ffmpeg-next |
| dav1d 0.12.1, rav1d 1.1.0, openh264 0.9.10, libde265-sys 0.1.1 | no MV, block or internals symbols |

## 7. Licensing
- **FFmpeg** is LGPL-2.1+ by default; GPL parts need `--enable-gpl` (`LICENSE.md:3-11`). `mpegutils.c`, `h264dec.c` and `motion_vector.h` are LGPL, so dynamic linking is fine for closed code.
  - `qp_table.c` carries a GPL-2+ header (`:4-6`) but is linked into the LGPL `codecview` (`libavfilter/Makefile:238`). Its legal effect is **UNVERIFIED**; don't copy it.
  - `extract_mvs.c` is MIT, so it is safe to copy.
- **libde265** is **LGPL-3+** for the library and MIT for the sample apps (`COPYING:1-2`). Modifying it means publishing the patched library under LGPL and keeping it relinkable.
- **YUView** is GPL-3 with an OpenSSL exception. Study it, don't copy code into non-GPL work.
- **dav1d** and **rav1d** are BSD-2: patching or copying is fine with attribution.
- **Crates:** the ffmpeg-next family is WTFPL, rsmpeg is MIT, but the libav* libraries underneath stay LGPL/GPL.

## 8. Live input (encoder side)
- **NVENC** (`nvEncodeAPI.h`):
  - Motion-estimation-only mode: `NvEncRunMotionEstimationOnly` (`:4486`).
  - It returns `NV_ENC_H264_MV_DATA` with `mv[4]` (quarter-pel), `mbType`, `partitionType` and `mbCost` (`:1508-1524`), and an HEVC equivalent with CU size and part mode (`:1529-1538`).
  - Block-level output stats are available via `enableOutputStats` (`:2281`).
- **VA-API:** `VAEntrypointFEI` returns `VAEncFEIMVBufferType` and MB-mode buffers; `VAEntrypointStats` returns `VAStatsMVBufferType` (`va.h:571-604`). Current driver support is **UNVERIFIED**.
- **D3D12:** FFmpeg's `mestimate_d3d12` filter exports `AVMotionVector` today (`vf_mestimate_d3d12.c:489-601`).
- **FFmpeg's encoder wrappers** (`nvenc*`, `vaapi_enc*`, `qsvenc*`, `videotoolboxenc*`) export no MVs; a search found no matching code.
- **WebCodecs and WebRTC Encoded Transform** contain no "motion vector" text.
  - `EncodedVideoChunk` and `RTCEncodedVideoFrame.data` are opaque bytes, so MVs are only available by parsing the bitstream yourself (e.g. a WASM decoder).
- **VideoToolbox:** **UNVERIFIED**, not checked.

## Capability matrix
S = stock decoder export · M = requires a modified/instrumented decoder · I = internal data, not exported · — = not available
| Codec (decoder) | MV | Reference index / POC | Partition | Prediction mode | Residual |
|---|---|---|---|---|---|
| H.264 (FFmpeg) | S (≥8×8, ¼-pel) | — (L0/L1 only) | S partial (w/h); I sub-8×8 | I (intra = no MV) | I |
| MPEG-1/2/4, H.263, H.261, VC-1, RV (FFmpeg) | S (½ or ¼-pel) | — | S partial | I | I |
| Snow (FFmpeg) | S (⅛-pel) | S (ref index) | S (w/h) | I | I |
| VP9 (FFmpeg) | — | — | S, only if segmentation (venc_params) | — | — |
| HEVC (FFmpeg / libde265) | — / M | — / M (POC) | — / M | — / M | — / M (residual and coefficient planes) |
| AV1 (dav1d) | M (⅛-pel) | M (ref slot) | M | M | M (prediction plane; recon − pred) |
| QP | S for H.264, MPEG-2, VP9 (venc_params) | | | | |

## Peer claims (v6-012 / NSA-02a)
**Hold:**
- `flags` is always 0, and partition mode, skip and intra are not in the export.
- Sub-8×8 partitions collapse to 8×8 entries.
- The truncation law `src = dst + trunc(motion/scale)` holds.
- No HEVC or AV1 export.
- YUView's libde265 and dav1d paths need instrumented builds, and the function names are as cited.
- dav1d upstream has no analyzer API.
- The H.264 export site is at n6.1.1 `h264dec.c:969-975`, three lines off their cited `966`.
- ffmpeg-next is in maintenance mode.
- YUView is GPL-3 with an OpenSSL exception.
- The bundled-header descriptions are correct.

**Do not hold:**
- "QP per block absent for H.264." Wrong: per-macroblock QP is exported via `venc_params` (n6.1.1 `h264dec.c:835-867`). Their audit most likely did not set the flag, but that cause is **UNVERIFIED**.
- "codecview qp is MPEG-2-only." True at n6.1.1 only; master also accepts H.264.
- "`source` ±1 = past/future." For H.264 it is the list index (L0/L1), not a temporal direction.
- "Snow via `ff_print_debug_info2`." Wrong: Snow has its own producer and exports a reference index.
- "IENT patches not publicly hosted." Wrong: ChristianFeldmann/libde265 `internal` and ChristianFeldmann/dav1d exist publicly (stale). IENT/dav1d needed authentication.
- "libde265 LGPL/GPL-2.1 dual?" Resolved: it is LGPL-3+.
- `mpegpicture.c:180` was not checked: at master the motion-vector table allocation is at `mpegvideo.c:335-346`. **UNVERIFIED** at n6.1.1.
- PyAV not exposing `flags`: **UNVERIFIED**, since I did not read PyAV's source.

## Relation to the existing H.267 / H.268 plans (added after the harvest)
The harvest did not consult these; they already existed in ndarray and lance-graph.
- **H.267** (`ndarray/.claude/knowledge/pr-x12-h266-h267-standards-landscape.md`): not finalized (projected 2028), so there is no decoder to harvest. The harvest did not cover H.266/VVC decoder export beyond noting that YUView's VVdec path has no statistics code.
- **H.268** is the internal codename for the PR-X12 scene codec, never an ITU designation (`pr-x12-h268-morton-wgpu-synergies.md`). Its motion is part of our own stream, so exported decoder vectors matter only for ingesting existing video.
- cc-007 runs the sprite-replay plan's deferred independent-motion test.
