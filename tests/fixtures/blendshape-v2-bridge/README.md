# MediaPipe expression weights in TFLite and SafeTensors

This is a tested, reversible conversion of one specific model, Google's **Blendshape V2** from Face Landmarker float16 v1. The input is a set of facial coordinates. The output is 52 scores, including separate cheek, eyelid and mouth controls. A camera application still needs detection and landmark tracking upstream and an avatar or portrait renderer downstream.

## Try it locally

The scores-only example needs Python, NumPy and safetensors. The following commands run the supplied example from this folder. Use a virtual environment of your choice.

```sh
python -m pip install numpy safetensors
python predict.py
```

For your own data, pass a JSON array with 478 rows of pixel coordinates, either [x, y] or [x, y, z]. The model only uses x and y. A preselected array of 146 [x, y] rows in the order listed in golden.json also works.

```sh
python predict.py points.json --weights face_blendshapes_fp32.safetensors
```

If MediaPipe gives normalized coordinates, multiply x by the original width and y by the original height. Scaling both axes by the same number is fine. Stretching a rectangular image into a square changes the geometry. The older 468-point mesh alone is missing the iris positions. For a separate mesh and iris model, see the packing example in check.py. Eye order and refined eyelid positions matter.

## Reproduce the conversion

The full test was run on Linux x86-64 with Python 3.12.16. The requirements file pins that environment's directly used packages. Device builds and Pi performance were not tested.

```sh
python -m pip install -r requirements.txt
python bridge.py pack face_blendshapes.tflite demo.safetensors
python bridge.py pack face_blendshapes.tflite demo-half.safetensors --fp16
python bridge.py restore demo.safetensors demo.tflite
python check.py
```

Choose new file names on repeated runs. The converter refuses to overwrite an existing output. The original model is included so the comparison runs offline once the dependencies are present.

## What survives the round trip

The source file is 955,312 bytes. Its SHA-256 is `4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082`. The two checkpoints contain 47 named parameter tensors with 450,520 values. The FP16 version preserves the original storage precision. The FP32 version widens those same numbers exactly and adds no training precision.

Each checkpoint stores the original TFLite FlatBuffer with all 47 parameter regions zeroed. This compressed template lives in a custom string metadata field called `mediapipe.tflite.masked_graph.zlib.base64`. It retains the operator graph, non-learned constants and layout. The template hash is pinned in bridge.py. Restoring fills the empty regions from the named tensors, checks exact FP16 representability and requires the original SHA-256. A metadata-stripping resave loses the ability to restore. The converter intentionally rejects unrelated models and edited weights.

The standard SafeTensors reader can load the tensors without using that metadata. The independent forward pass in predict.py uses only the tensors. The 19 TFLite 1×1 convolution filters map from [output, 1, 1, input] to [output, input] matrices. The embedding and four MLP-Mixer blocks use names under `blendshapes.` following ComfyUI's FaceBlendshapes module. The checkpoint contains only this expression subnetwork. It cannot replace a full ComfyUI face detection checkpoint or the separate LivePortrait motion network.

## Verification

The stored run in results.json covers one MediaPipe reference input, 64 deterministic perturbations of that input, and two ways of packing the same closed-eye landmark fixture. This is a numerical test over two source fixtures. It does not measure tracking accuracy in a population. Both storage variants run with float32 arithmetic in the independent NumPy implementation.

| Check | Result |
| --- | --- |
| TFLite restored from each checkpoint | Byte-identical to source |
| Outputs checked per checkpoint | 67 × 52 = 3,484 |
| Largest absolute difference against LiteRT CPU reference | 0.000003875 or less |
| Largest LiteRT difference against the published example | 0.000001729 or less |
| Eye blink scores with coarse lids, left and right | 0.0235 and 0.0192 |
| Eye blink scores with refined lids, left and right | 0.7640 and 0.5909 |

The checker regenerates both sets of tensors, reconstructs the model, runs the LiteRT reference interpreter, and checks the independent predictions. A negative test removes the graph metadata and verifies that restoration fails. Floating-point results may vary slightly across platforms.

## Sources and attribution

- [Google MediaPipe Face Landmarker bundle](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) contains face_blendshapes.tflite. The included original bytes come from the [models-v2 distribution](https://github.com/hugocornellier/face_detection_tflite/blob/models-v2/assets/models/face_blendshapes.tflite) and match the [publisher's pinned SHA-256](https://github.com/hugocornellier/face_detection_tflite/blob/b21edf4cb60c5a2dac627d33839a467396df2326/lib/src/model_loading/face_detection_tflite_model_manifest.dart).
- [Package release history](https://pub.dev/packages/face_detection_tflite/changelog) records that version 6.6.0 added Blendshape V2 in full mode. The linked version 3.1.0 covers earlier landmark extraction.
- [Reference packed values](https://github.com/hugocornellier/face_detection_tflite/blob/b21edf4cb60c5a2dac627d33839a467396df2326/example/integration_test/blendshapes_golden_data.dart), [closed-eye data](https://github.com/hugocornellier/face_detection_tflite/blob/b21edf4cb60c5a2dac627d33839a467396df2326/example/integration_test/blendshapes_closed_eye_data.dart) and [input routing](https://github.com/hugocornellier/face_detection_tflite/blob/b21edf4cb60c5a2dac627d33839a467396df2326/lib/src/shared/blendshape_input.dart) are from Hugo Cornellier's project. The JSON files preserve the numerical fixture values.
- [MediaPipe channel order](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc) and [ComfyUI architecture reference](https://github.com/Comfy-Org/ComfyUI/blob/e397b0e0dc042f392df32aa03f6ae94638980bd2/comfy_extras/mediapipe/face_landmarker.py) describe the corresponding inputs and network. No ComfyUI runtime or PyTorch checkpoint was executed in these tests.
- See LICENSE and NOTICE for the Apache 2.0 terms and source notices.
