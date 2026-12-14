# Blendshape V2 differential corpus (EXO-628, G1)

These files are derived evidence. They are not part of the preserved artifact in
`../blendshape-v2-bridge/`, which stays byte-for-byte unchanged.
`generate.py` reads that directory and never writes to it.

| File | SHA-256 | Content |
| --- | --- | --- |
| `inputs_67x146x2.f32` | `6d84a57a3ab1def4441eff68eb63c3fb2991adaedffa01001f38d0936d006681` | The 67 inputs that `check.py` uses: the published fixture, 64 perturbations with seed 2026 and σ = 3 px, closed-eye coarse, closed-eye refined |
| `litert_67x52.f32` | `10a0482e8be29e39a4bf3a2ae67efd9e68baaaa0a921c75f41c58a3a101e7972` | Oracle A: LiteRT 2.4.1 CPU `BUILTIN_REF` |
| `numpy_67x52.f32` | `37ea22dc33d4284a308a29f903c85a382c6bef6a64320e23df54531b2893cf3d` | Oracle B: the supplied `predict.py`, with nominal ε = 1e-6 and a plain sigmoid |

All three files are little-endian f32 and row-major. To regenerate them, using the
pinned packages in `../blendshape-v2-bridge/requirements.txt`:

```sh
python -I tests/fixtures/blendshape-v2-oracle/generate.py
```

Run on Linux x86-64 with Python 3.13.18, this reproduced all three hashes above
exactly on two separate runs.

## Normalization epsilon: the stored value is not 1e-6

| Property | Value |
| --- | --- |
| Tensor | 61, `model_1/GhumMarkerPoserMlpMixerGeneral/MLPMixer/MixerBlock_0/layer_norm1/batchnorm/add/y` |
| Buffer | 62. The FP16 payload is at byte offset 3792 of `face_blendshapes.tflite` (`4f36dded…2d2082`) |
| Stored type and bits | FLOAT16, `0x0011` (subnormal: 17 × 2⁻²⁴) |
| Exact FP32 value | `1.0132789611816406e-6` |
| Nominal value | `1e-6` (as used by `predict.py`) |
| Consumers | One DEQUANTIZE (op 25) feeds the 8 ADD ops 26, 46, 64, 84, 102, 122, 140 and 160. These are all 8 norms of **this** model. This is not a claim about other TFLite models. |
| Extraction | `tflite.Model…Tensors(61)` buffer vector start, checked by `myth_face_oracle::ModelConstants::from_tflite` |

The output effect over the whole corpus, measured by the Rust scalar oracle against LiteRT:

| ε used | Max absolute error | Mean absolute error |
| --- | --- | --- |
| Stored FP16 value | 1.3113e-6 | 9.05e-8 |
| Nominal 1e-6 | 4.9472e-6 | 2.91e-7 |

The radius scale constant (tensor 58) is also FP16, with bits `0x3800`. It equals
0.5 exactly.

## LOGISTIC

LiteRT's reference `Logistic` saturates above 16.619047 and returns `exp(x)` below −9.
This model's head logits reach about −15.9 on the corpus, so the lower branch is used.
The oracle applies these cutoffs. At x = −15.9 the two forms give bit-identical
results (`logistic_uses_the_litert_reference_cutoffs`). The 1.31e-6 corpus
result above was measured with the cutoffs applied.
