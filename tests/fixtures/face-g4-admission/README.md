# Face Landmarker G4 numerical admission (EXO-640)

This directory holds only the harness. The face images and the references
are derived from them, so they are never committed.

| Part | Where | What it does |
| --- | --- | --- |
| Reference generator, IMAGE mode | `reference.py image` | Selects single-face WIDER FACE validation images, decodes each once with Pillow, and runs MediaPipe 1.4.0 `FaceDetector` and `FaceLandmarker` (IMAGE mode, blendshapes on) on those pixels. It writes `NNNN.ppm` and `references.json` to a directory outside the repository. |
| Reference generator, VIDEO mode | `reference.py video` | Turns the first single-face images into short clips and runs MediaPipe's `FaceLandmarker` in VIDEO mode on them, one fresh instance per clip. It writes `video/<clip>/<frame>.ppm` and `video_references.json`. |
| Comparison | `crates/myth_face_landmarker/tests/admission.rs` (two ignored tests) | Runs Myth on the same pixels, after checking their SHA-256, and prints the aggregate metrics below. It can also write them as JSON. |

WIDER FACE is licensed for non-commercial research. This is a proof of
concept on that basis. For production admission, licensed or synthetic
fixtures replace it, and the harness stays the same.

## Reproduce

```sh
# venv with mediapipe==1.4.0 and pillow; MediaPipe needs libEGL.so.1 and libGLESv2.so.2
python -I tests/fixtures/face-g4-admission/reference.py image \
    <WIDER root with WIDER_val/images and wider_face_split> \
    face_landmarker.task face_detector.tflite <out dir> --limit 100
python -I tests/fixtures/face-g4-admission/reference.py video \
    <WIDER root> face_landmarker.task <out dir> --clips 8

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
- the detector runs exactly on the frames listed above;
- after the return, Myth and its twin are identical;
- first-frame landmark error stays below 0.05 px;
- tracked-frame p95 stays below 0.45 px;
- every landmark error stays below 5 px;
- every blendshape error stays below 0.4.

These bounds are about twice the first run's values.

## Not yet covered

- **u8 / Codec9 substrate.** It is consumed once EXO-631 admits it in
  lance-graph. It then runs through this same harness as a new
  `ExecutionPolicy`, measured against the same references.
- **Production fixtures.** Licensed or synthetic faces replace WIDER FACE.
  Real camera footage replaces the synthetic clips.
- **LIVE_STREAM mode.** Latest-wins dropping depends on wall-clock arrival, so
  it is covered by G3's tests, not by references.
