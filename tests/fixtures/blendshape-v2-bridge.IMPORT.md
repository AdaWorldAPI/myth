# Import receipt: `blendshape-v2-bridge/`

This receipt sits outside the preserved directory on purpose. Every file inside
`blendshape-v2-bridge/` is the original byte sequence from the supplied archive.
Nothing there has been edited, renamed or re-serialized.

Coordination: EXO-628 (D-MYTH-FACE-0), gate G0 (asset provenance).

## What it is

This is a reference artifact for Google MediaPipe **Blendshape V2**, from Face
Landmarker float16 v1. The model takes 146 selected facial landmarks (x, y) and
returns 52 expression scores. The artifact contains:

- the original TFLite model
- a reversible FP16 and an FP32 SafeTensors conversion of it
- an independent NumPy forward pass (`predict.py`)
- the LiteRT cross-check (`check.py`) and its recorded results
- the numerical fixtures (`golden.json`, `closed_eyes.json`)

Myth uses it as a test oracle and fixture. It is not runtime code, and nothing
in the Myth build or the gallery loads it.

## Archive

| Property | Value |
| --- | --- |
| Archive name as supplied | `Blendshape-Bridge.zip` (top-level directory `Blendshape-Bridge/`) |
| Archive SHA-256 | `a8c6aeb2255913dbf03131cd3c52dc471ae82895c102d82359732720c3075a6a` |
| Archive size | 2,748,262 bytes |
| Members | 14 files, including the manifest `SHA256SUMS` |
| Manifest check | `sha256sum -c SHA256SUMS`: 13 of 13 OK, both before and after import |

The import flattens only the archive's top-level directory name. All 14 file
names and bytes are unchanged. `.gitattributes` marks the directory
`-text -whitespace`, so Git does not convert line endings, and the pinned hashes
still match after checkout.

## Independent upstream check

The README says the TFLite file is the `face_blendshapes.tflite` member of
Google's Face Landmarker bundle. That claim was checked against a fresh download:

```text
$ curl -sSfL -o face_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
$ sha256sum face_landmarker.task
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  face_landmarker.task
$ unzip face_landmarker.task && sha256sum face_blendshapes.tflite
4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082  face_blendshapes.tflite
```

That hash equals the bundled `face_blendshapes.tflite` and the `SOURCE_SHA` that
`bridge.py` pins. The model is therefore Google's unmodified file. (Download
date: 2026-12-14. The member's ZIP timestamp is 2023-05-03.)

## Reproduction of the recorded oracle

The LiteRT oracle was run again on a separate host:

```text
host:     Linux x86-64, Python 3.13.18 (the recorded run used Python 3.12.16)
packages: numpy 2.3.5, safetensors 0.8.0, ai-edge-litert 2.4.1,
          tflite 2.18.0, flatbuffers 26.12.11 (from requirements.txt)
command:  python check.py          (run from a copy of the directory)
exit:     0
```

The JSON printed by `check.py` is identical, value for value, to the stored
`results.json`:

- Both SafeTensors files restore a TFLite file byte-identical to the original.
- 67 inputs × 52 outputs were compared for each storage variant.
- The largest absolute difference between NumPy and LiteRT `BUILTIN_REF` is
  `3.874301910400391e-06`. The mean is `3.0563148811779683e-07`. The worst
  case is input 41, channel `mouthDimpleRight`.
- LiteRT against the published example: `1.7285346984863281e-06`.
- Closed-eye blink scores (left, right): coarse lids `0.02346, 0.01918`;
  refined lids `0.76395, 0.59091`.
- The negative control passes: a copy with the graph metadata stripped refuses
  to restore.

What this shows: the recorded numerical evidence reproduces exactly, with an
independent LiteRT interpreter, a different Python version and a different host.
What it does not show: any Rust, WASM or SIMD parity. That is gate G1/G2 work and
belongs in a separate change.

## Licensing review

- `face_blendshapes.tflite`: Google LLC, MediaPipe, Apache-2.0. Redistributed
  unmodified, with `LICENSE` (Apache-2.0 text) and `NOTICE` kept beside it.
- `*.safetensors`: derived from the model above (renamed tensors, reshaped 1×1
  filters, exact FP16→FP32 widening). The conversion is described in `NOTICE`,
  as Apache-2.0 §4(b) requires.
- Numerical fixtures: values from MediaPipe test data, as packaged by Hugo
  Cornellier's `face_detection_tflite` (Apache-2.0). They are credited in
  `NOTICE`. They contain landmark coordinates only, and no image data.
- Myth itself is `MIT OR Apache-2.0`. Shipping a third-party Apache-2.0 file
  with its own license and notice is compatible with that. These files are not
  relicensed under MIT.

## Placement

The proposed location was `examples/assets/face/Blendshape-Bridge/`. It was not
used. `xtask` copies every Git-tracked file under `examples/assets/` into a
release gallery build (`copy_release_assets`), and
`scripts/check-gallery.mjs --full` requires that exact set. Placing the oracle
there would publish the model and Python tooling on the gallery site.
`tests/fixtures/` is the repository's existing home for SHA-256-identified
conformance inputs (`mgs-1.0-fc`, `sog-v2`), and nothing in Myth's build reads
it implicitly.
