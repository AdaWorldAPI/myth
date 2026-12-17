# Face Landmarker G4 numerical admission (EXO-640)

This directory holds only the harness. The face images and the references
are derived from them, so they are never committed.

| Part | Where | What it does |
| --- | --- | --- |
| Reference generator, IMAGE mode | `reference.py image` | Selects single-face WIDER FACE validation images, decodes each once with Pillow, and runs MediaPipe 1.4.0 `FaceDetector` and `FaceLandmarker` (IMAGE mode, blendshapes on) on those pixels. It writes `NNNN.ppm` and `references.json` to a directory outside the repository. |
| Reference generator, VIDEO mode | `reference.py video` | Turns the first single-face images into short clips and runs MediaPipe's `FaceLandmarker` in VIDEO mode on them, one fresh instance per clip. It writes `video/<clip>/<frame>.ppm` and `video_references.json`. |
| Licensed fixtures | `fixtures.py sfhq-t2i`, `fixtures.py commons` | Builds an image directory with a `manifest.json` that records each image's source, licence and SHA-256. `reference.py` reads such a directory in place of a WIDER root. |
| Comparison | `crates/myth_face_landmarker/tests/admission.rs` (two ignored tests) | Runs Myth on the same pixels, after checking their SHA-256, and prints the aggregate metrics below. It can also write them as JSON. |

WIDER FACE is licensed for non-commercial research, so it serves only as a
proof of concept. The licensed fixtures below run through the same harness.

## Licensed fixtures

| Source | Licence | Status |
| --- | --- | --- |
| **SFHQ-T2I, SDXL images** (`fixtures.py sfhq-t2i`) | Dataset: MIT, per its Kaggle page (`selfishgene/sfhq-t2i-synthetic-faces-from-text-2-image-models`). Generator: SDXL 1.0, CreativeML Open RAIL++-M, which says "Licensor claims no rights in the Output". These are synthetic faces, not real people. | Measured below: 69 images and 8 clips, from the mirror's `tiny-sample.zip`. |
| SFHQ-T2I, FLUX.1 images | Dataset: MIT. FLUX.1-dev and FLUX.1-pro output terms are not yet read (the FLUX.1-dev licence page is gated). | Excluded until those terms are read. |
| **Wikimedia Commons** (`fixtures.py commons`) | Per file: CC0, public domain, CC BY or CC BY-SA, read from extmetadata, with author and page recorded. These are photographs of real people: the copyright is licensed, personality rights are not. | Fetcher works, but not measured yet. Commons rate-limited this container's shared egress (429, then a 600 s wait), and the default CC0 query mostly returns paintings. |
| Microsoft Face Synthetics, DigiFace-1M | Research Use of Data Agreement: non-commercial only. | Rejected. |
| SFHQ parts 1–4 | MIT/CC0 on Kaggle, but generated with StyleGAN2, which was trained on FFHQ (CC BY-NC-SA). | Not used. |

## Reproduce

```sh
# venv with mediapipe==1.4.0 and pillow; MediaPipe needs libEGL.so.1 and libGLESv2.so.2
python -I tests/fixtures/face-g4-admission/reference.py image \
    <WIDER root with WIDER_val/images and wider_face_split> \
    face_landmarker.task face_detector.tflite <out dir> --limit 100
python -I tests/fixtures/face-g4-admission/reference.py video \
    <WIDER root> face_landmarker.task <out dir> --clips 8

# or, licensed fixtures instead of WIDER (SOURCE = the fixture directory):
python -I tests/fixtures/face-g4-admission/fixtures.py sfhq-t2i \
    tiny-sample.zip <fixture dir> --generators SDXL
python -I tests/fixtures/face-g4-admission/reference.py image <fixture dir> ...

MYTH_FACE_MODELS=<bundle members> MYTH_FACE_G4_DIR=<out dir> \
MYTH_FACE_G4_METRICS=<metrics.json> MYTH_FACE_G4_VIDEO_METRICS=<video_metrics.json> \
cargo test --release -p myth_face_landmarker --features lance-graph \
    --test admission -- --include-ignored --nocapture
```

`reference.py` refuses any bundle other than the pinned one:
`face_landmarker.task` `64184e22…bc9ff` and `face_detector.tflite` `b4578f35…0152f`.

## Selection

The first 100 validation images in sorted filename order that meet all of these:

- exactly one annotated face;
- shorter face side at least 100 px;
- the annotation flags say: sharp, normal illumination, no occlusion, typical pose, valid.

The VIDEO clips use the first 8 of these images in which MediaPipe finds a face
on the clip's first frame.

## First run: Myth oracle lane against MediaPipe 1.4.0

Run on Linux x86-64. Myth used the `oracle` lane: lance-graph-tflite with
`BUILTIN_REF` parity. MediaPipe ran its own CPU path (XNNPACK). The two
executors reassociate floats differently, so the residue below is expected
float noise, not a difference in the pipeline.

**Presence:** both found a face on 90 images and neither did on 10. There
were no disagreements in either direction.

| Metric (90 faces) | Mean | Median | p95 | Max |
| --- | --- | --- | --- | --- |
| Detection IoU, after MediaPipe's pixel conversion | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| Detection IoU, raw float box | 0.9838 | 0.9896 | 0.9964 | 0.9973 |
| Detection score, absolute error | 0.000023 | 0.00000006 | 0.00017 | 0.00043 |
| Detection keypoints (6 per face), px | 0.024 | 0.00007 | 0.148 | 0.458 |
| Landmarks (478 per face), px | 0.018 | 0.0018 | 0.103 | 0.595 |
| Landmark NME per face (inter-ocular distance 33–263) | 0.00010 | 0.000013 | 0.00055 | 0.00085 |
| Iris (468–477), px | 0.021 | 0.0015 | 0.133 | 0.595 |
| Eye contour / eyelids (32 points), px | 0.016 | 0.0012 | 0.092 | 0.311 |
| Eyelid aperture (159–145, 386–374), absolute error, px | 0.008 | 0.0006 | 0.049 | 0.092 |
| Landmark depth, absolute error, px | 0.018 | 0.0014 | 0.105 | 1.262 |
| Blendshapes (52 channels), absolute error | 0.0002 | 0.0000 | 0.0007 | 0.0346 |

The largest blendshape errors are `eyeLookOutLeft` (max 0.035),
`browDownLeft`, `browOuterUpLeft` and `mouthStretchRight` (max 0.011 each).
Every channel's mean is below 0.001.

**Detection boxes.** MediaPipe's task API reports the box in whole pixels.
On this corpus it truncates origin and size, and clamps a negative origin
to 0. After the same conversion, 88 of 90 boxes are identical; the other 2
are one pixel off at a truncation boundary.

The raw float IoU is lower for two reasons:

- the rounding itself;
- one face that extends 128 px past the left edge of the image. Myth reports
  the box unclamped; the task API clamps it (raw IoU 0.603). That face's
  keypoints still agree to under half a pixel.

The keypoints are compared as floats, so they carry no rounding.

### Time from observation to result

All times are medians over the 90 faces.

| | Preprocess | Detection | Landmarks | Blendshapes | Total |
| --- | --- | --- | --- | --- | --- |
| Myth `oracle`, native, one thread | 2,076,236 ns | 45,641,479 ns | 223,879,246 ns | 28,841,389 ns | 300,682,487 ns |
| MediaPipe 1.4.0, XNNPACK | | | | | 12,384,102 ns |

The browser witness (G3, wasm in a web worker, headless Chromium, `oracle`)
logs observation-to-presentation per frame. A tracked frame takes about
410,000,000 ns:

- capture to send: about 2,500,000 ns;
- worker round trip: about 350,000,000 ns, of which the landmarker is about 310,000,000 ns;
- presentation: about 60,000,000 ns.

The first frame also runs the detector and takes 751,700,000 ns.

The `oracle` lane is an evidence lane, not production (EXO-630). G4 measures
its accuracy. Its speed is not a production figure.

## VIDEO mode: tracking, loss, re-detection and smoothing

### Clips

Each clip is 41 frames on a 480 × 360 canvas, 33 ms apart, built from one
photograph:

- **Motion, frames 0–29.** A window around the face moves along a smooth
  closed path: ±60 px sideways, ±30 px vertically, ±10° roll, ±12 % zoom.
  Pillow resamples it bilinearly.
- **Blank, frames 30–32.** Uniform grey; the face is gone.
- **Return, frames 33–40.** The face comes back further along the same path.

MediaPipe takes timestamps in whole milliseconds. Myth gets the same instants
in nanoseconds, so the smoothing filters see identical time steps.

### Results: 8 clips, 328 frames

**Presence** agrees on all 328 frames.

**Detector schedule.** In every clip, Myth's detector ran on frames 0, 31, 32
and 33, and on no other frame. Frame 30 still tracks, and finds no face.
Frames 31 and 32 detect nothing. Frame 33 re-detects the face.

| Landmark error against MediaPipe, px | Mean | Median | p95 | Max |
| --- | --- | --- | --- | --- |
| First frame (detector, no history) | 0.0012 | 0.0008 | 0.0035 | 0.018 |
| Tracked frames 1–29 | 0.054 | 0.021 | 0.211 | 2.323 |
| After the return, frames 33–40 | 0.024 | 0.010 | 0.108 | 1.531 |
| Iris, all frames | 0.040 | 0.015 | 0.170 | 0.542 |
| Eye contour / eyelids, all frames | 0.035 | 0.013 | 0.149 | 0.768 |
| Blendshapes, absolute error, all frames | 0.0016 | 0.0001 | 0.0069 | 0.188 |

**Why tracked frames differ more.** A frame from the detector matches
MediaPipe as closely as IMAGE mode does: frames 0 and 33 are within
0.0004–0.02 px in every clip. Smoothing is reproduced as well. On frame 1
it moves the landmarks by about 1.2 px, and the gap to MediaPipe is only
0.002–0.014 px.

Once tracking takes over, each frame's crop comes from the previous frame's
landmarks. Small float differences between the two executors therefore feed
back from frame to frame. The gap wanders over the clip and falls back to
float level at every re-detection.

To measure how sensitive that loop is, the test runs a second Myth on the
same clip with only the first frame made one level brighter:

| Myth against Myth with frame 0 one level brighter, px | Mean | Median | p95 | Max |
| --- | --- | --- | --- | --- |
| First frame | 0.199 | 0.079 | 0.760 | 3.741 |
| Tracked frames 1–29 | 0.068 | 0.027 | 0.285 | 2.266 |
| After the return | 0 | 0 | 0 | 0 |

- **Tracked frames.** Myth's own response to a one-level input change is
  as large as its whole difference to MediaPipe.
- **After the return.** The twin is bit-identical to the original. Losing
  the face cleared all tracking and smoothing state.

### Time

| | Median |
| --- | --- |
| Myth `oracle`, tracked frame, native | 252,501,480 ns |
| MediaPipe VIDEO mode, per frame | 8,563,426 ns |

### What the test checks

- presence agrees on every frame;
- the detector runs exactly when the previous frame left no face to track
  (on these clips, the frames listed above);
- after the return, Myth and its twin are identical wherever they share a
  detector history;
- every frame whose face comes from that frame's detector (frame 0, the
  return, any re-detection) stays below 0.05 px;
- the p95 over every tracked frame, after the return included, is at most
  1.25 times Myth's own one-level sensitivity;
- the maximum over every tracked frame is at most 2 times that sensitivity;
- every blendshape error stays below 0.5.

**The sensitivity yardstick** is the twin's divergence on the opening motion,
counted only on frames where the twin shares Myth's detector history since
their last joint detector run. Frames where the control flow diverged, and
frames where Myth and the twin disagree on presence, are counted and
reported separately; they are not asserted to be zero, since a one-level
change can legitimately flip a marginal frame. On both fixture sets so far,
both counts are 0.

**Per G3 segment** (the frames from one detector run to the next), the test
also prints p95 and max for Myth against MediaPipe and for the twin. The
twin's divergence does not decay within a segment, so the effective sample
size is closer to the number of segments than to the number of frames.

The tracked-frame bounds are relative, so they carry over to any fixture
set. First runs, as a ratio to the sensitivity (p95, max): WIDER 0.66, 1.03;
SFHQ-T2I SDXL 0.63, 1.22.

**Closed-eye lid contrast** (`oracle_lane.rs`,
`blendshape_stage_keeps_the_closed_eye_lid_contrast`, runs in CI). The
committed `blendshape-v2-oracle` corpus holds one closed-eye mesh twice:
row 65 with a coarse lid and row 66 with a refined lid. For every
coefficient whose reference response, row 66 − row 65 in u8 needles
(`round_ties_even(255 · score)`), exceeds 2 codes, a Blendshape stage must
keep the sign and stay within 2 codes. That is 19 coefficients, for example
coefficient 9 at +189 and coefficient 1 at −74.

The oracle lane passes all 19. A control with scores scaled by 0.1 fails all
19. The check comes from lance-graph #2424 (EXO-631), where both coded
Blendshape paths collapse this response; it is the first gate a coded lane
has to pass.

## Licensed run: SFHQ-T2I, SDXL images

These are the 69 SDXL images of the SFHQ-T2I tiny sample, all 1024 × 1024.

### IMAGE mode

**Presence:** both find a face on 68 images and neither on 1. There are no
disagreements. All 68 detection boxes are identical after MediaPipe's
pixel conversion.

| Metric (68 faces) | Mean | Median | p95 | Max |
| --- | --- | --- | --- | --- |
| Detection score, absolute error | 0.00000007 | 0.00000006 | 0.00000024 | 0.00000036 |
| Detection keypoints, px | 0.00007 | 0.00006 | 0.00015 | 0.00026 |
| Landmarks (478), px | 0.0038 | 0.0022 | 0.0132 | 0.0756 |
| Iris, px | 0.0028 | 0.0016 | 0.0096 | 0.0298 |
| Eyelids (32 points), px | 0.0023 | 0.0013 | 0.0081 | 0.0325 |
| Eyelid aperture, px | 0.0012 | 0.0007 | 0.0036 | 0.0076 |
| Depth, px | 0.0033 | 0.0017 | 0.0114 | 0.0536 |
| Blendshapes, absolute error | 0.00002 | 0.000002 | 0.00013 | 0.0009 |

Agreement is about an order of magnitude closer than on WIDER: these are
large, sharp, frontal faces.

| Median time | |
| --- | --- |
| Myth `oracle`, total | 532,166,897 ns |
| MediaPipe | 14,882,487 ns |

The images are 1024 × 1024, so the preprocessing crops are larger than on WIDER.

### VIDEO mode: 8 clips, 328 frames

**Presence** agrees on all 328 frames.

**Detector schedule.** In clip 00 the face is lost again on return frames
34 and 35, by both MediaPipe and Myth. The detector re-runs on exactly those
frames, as the schedule rule requires.

| Landmark error against MediaPipe, px | Median | p95 | Max |
| --- | --- | --- | --- |
| First frame | 0.0008 | 0.0032 | 0.0061 |
| Tracked frames | 0.017 | 0.422 | 4.647 |
| After the return | 0.0074 | 0.069 | 0.518 |
| Blendshapes, absolute error | 0.00007 | 0.0064 | 0.261 |

| Myth against its one-level-brighter twin, px | Median | p95 | Max |
| --- | --- | --- | --- |
| Tracked frames | 0.023 | 0.544 | 3.823 |
| After the return | 0 | 0 | 0 |

As on WIDER, the tracked-frame differences to MediaPipe stay within Myth's
own sensitivity to a one-level change of the first frame. After the face
returns, Myth and its twin are identical again.

## Not yet covered

- **u8 / Codec9 substrate.** It is consumed once EXO-631 admits it in
  lance-graph. It then runs through this same harness as a new
  `ExecutionPolicy`, measured against the same references.
- **More licensed fixtures:**
  - Wikimedia Commons photographs, once the rate limit allows and the query
    is tuned to photographs;
  - the FLUX.1 SFHQ-T2I images, once their output terms are read;
  - the larger SFHQ-T2I samples;
  - real camera footage in place of the synthetic clips.
- **LIVE_STREAM mode.** Latest-wins dropping depends on wall-clock arrival, so
  it is covered by G3's tests, not by references.
