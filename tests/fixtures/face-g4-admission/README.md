# Face Landmarker G4 numerical admission (EXO-640)

This directory holds only the harness. The face images and the references
are derived from them, so they are never committed.

| Part | Where | What it does |
| --- | --- | --- |
| Reference generator | `reference.py` | Selects single-face WIDER FACE validation images, decodes each once with Pillow, and runs MediaPipe 1.4.0 `FaceDetector` and `FaceLandmarker` (IMAGE mode, blendshapes on) on those pixels. It writes `NNNN.ppm` and `references.json` to a directory outside the repository. |
| Comparison | `crates/myth_face_landmarker/tests/admission.rs` (ignored) | Runs Myth on the same pixels, after checking their SHA-256, and prints the aggregate metrics below. It can also write them as JSON. |

WIDER FACE is licensed for non-commercial research. This is a proof of
concept on that basis. For production admission, licensed or synthetic
fixtures replace it, and the harness stays the same.

## Reproduce

```sh
# venv with mediapipe==1.4.0 and pillow; MediaPipe needs libEGL.so.1 and libGLESv2.so.2
python -I tests/fixtures/face-g4-admission/reference.py \
    <WIDER root with WIDER_val/images and wider_face_split> \
    face_landmarker.task face_detector.tflite <out dir> --limit 100

MYTH_FACE_MODELS=<bundle members> MYTH_FACE_G4_DIR=<out dir> \
MYTH_FACE_G4_METRICS=<metrics.json> \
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

## Not yet covered

- **u8 / Codec9 substrate.** It is consumed once EXO-631 admits it in
  lance-graph. It then runs through this same harness as a new
  `ExecutionPolicy`, measured against the same references.
- **Production fixtures.** Licensed or synthetic faces replace WIDER FACE.
- **Stream mode.** References for VIDEO mode, tracking and smoothing, against
  MediaPipe in VIDEO mode.
