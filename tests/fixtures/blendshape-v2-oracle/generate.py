"""Regenerate the Blendshape V2 differential corpus used by crates/myth_face_oracle.

Reads the immutable reference artifact in ../blendshape-v2-bridge/ (never writes to it)
and writes little-endian f32 arrays next to this script:

  inputs_67x146x2.f32  the 67 inputs check.py uses (published fixture, 64 seeded
                       perturbations, closed-eye coarse, closed-eye refined)
  litert_67x52.f32     LiteRT CPU BUILTIN_REF outputs  (independent oracle A)
  numpy_67x52.f32      supplied predict.py outputs, nominal eps 1e-6 (oracle B)

Requires the pinned packages in ../blendshape-v2-bridge/requirements.txt.
Run:  python -I tests/fixtures/blendshape-v2-oracle/generate.py
"""
import hashlib
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the immutable artifact directory
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent / "blendshape-v2-bridge"
sys.path.insert(0, str(BRIDGE))
import check  # noqa: E402  (supplied artifact, unmodified)
import predict  # noqa: E402

raw = (BRIDGE / "face_blendshapes.tflite").read_bytes()
assert hashlib.sha256(raw).hexdigest() == check.SOURCE_SHA
lite = check.reference(raw)
sample = np.array(predict.INPUT["input"], np.float32).reshape(146, 2)
rng = np.random.default_rng(2026)  # identical to check.py
probes = [sample] + [(sample + rng.normal(0, 3.0, sample.shape)).astype(np.float32) for _ in range(64)]
probes.extend(check.closed_eye_inputs())
weights = predict.read_weights(BRIDGE / "face_blendshapes_fp16.safetensors")
out = {
    "inputs_67x146x2.f32": np.stack(probes),
    "litert_67x52.f32": np.stack([lite(x) for x in probes]),
    "numpy_67x52.f32": np.stack([predict.forward(x, weights) for x in probes]),
}
for name, arr in out.items():
    data = arr.astype("<f4").tobytes()
    (HERE / name).write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), name)
