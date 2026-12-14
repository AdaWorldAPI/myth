"""MediaPipe Blendshape V2 only. Convert the verified v1 TFLite asset in either direction."""
import argparse
import base64
import hashlib
from pathlib import Path
import zlib

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import tflite

SOURCE_SHA = "4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082"
GRAPH_SHA = "3a00411d31938df29270066dbbe5717ed5fe9325eba93970d88ef9f2817ffd86"
SIZE = 955312
TEMPLATE = "mediapipe.tflite.masked_graph.zlib.base64"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def weight_map():
    """TFLite tensor index -> name relative to the FaceBlendshapes module."""
    names = {9: "token_reduce.bias", 24: "token_reduce.weight",
             10: "token_embed.bias", 25: "token_embed.weight",
             19: "head.bias", 44: "head.weight", 49: "cls_token"}
    for i in range(4):
        prefix = f"blocks.{i}."
        names[57 - 2*i] = prefix + "ln1.weight"
        names[56 - 2*i] = prefix + "ln2.weight"
        for j, branch in enumerate(["token_mlp1", "token_mlp2", "channel_mlp1", "channel_mlp2"]):
            names[26 + 4*i + j] = prefix + branch + ".weight"
            bias = (1 if j % 2 == 0 else 11) + 2*i + j//2
            names[bias] = prefix + branch + ".bias"
    return {i: "blendshapes." + key for i, key in sorted(names.items())}


def slots(raw):
    """Return writable FP16 aliases of the original parameter buffers."""
    model = tflite.Model.GetRootAsModel(raw, 0)
    graph = model.Subgraphs(0)
    result = {}
    for i, name in weight_map().items():
        tensor = graph.Tensors(i)
        require(tensor.Type() == tflite.TensorType.FLOAT16, f"Unexpected type at {i}")
        view = model.Buffers(tensor.Buffer()).DataAsNumpy().view("<f2")
        shape = tuple(tensor.ShapeAsNumpy())
        if name.endswith("cls_token"):
            shape = (1, 1, 64)
        elif len(shape) == 4:
            # TFLite OHWI 1x1 convolutions become (out, in) matrix weights.
            require(shape[1:3] == (1, 1), f"Unexpected filter at {i}")
            shape = (shape[0], shape[3])
        result[name] = view.reshape(shape)
    require(len(result) == 47 and sum(a.size for a in result.values()) == 450520,
            "Incomplete weight mapping")
    return result


def pack(src, dest, fp16=False):
    raw = bytearray(Path(src).read_bytes())
    require(sha(raw) == SOURCE_SHA, "Expected the original MediaPipe float16 v1 blendshape model")
    weights = {}
    for key, view in slots(raw).items():
        weights[key] = view.astype(np.float16 if fp16 else np.float32, copy=True)
        view.fill(0)
    require(sha(raw) == GRAPH_SHA, "Model skeleton did not match")
    metadata = {
        "source_sha256": SOURCE_SHA,
        "license": "Apache-2.0",
        "model": "Google MediaPipe Blendshape V2, face_landmarker float16/1",
        "change": "47 renamed state tensors, reshaped filters, optional FP16 to FP32 widening",
        TEMPLATE: base64.b64encode(zlib.compress(raw, 9)).decode("ascii"),
    }
    save_file(weights, str(dest), metadata=metadata)


def unpack(src, dest):
    """Reconstruct only the pinned model. No arbitrary graph execution or implicit rounding."""
    with safe_open(str(src), framework="numpy") as f:
        meta = f.metadata() or {}
        require(TEMPLATE in meta, "Graph metadata missing. Plain weights need an external template.")
        compressed = base64.b64decode(meta[TEMPLATE], validate=True)
        dec = zlib.decompressobj()
        raw = bytearray(dec.decompress(compressed, SIZE + 1))
        require(len(raw) == SIZE and dec.eof and not dec.unused_data and sha(raw) == GRAPH_SHA,
                "Unrecognized model template")
        targets = slots(raw)
        require(set(f.keys()) == set(targets), "Unexpected tensor names")
        for key, target in targets.items():
            value = f.get_tensor(key)
            require(value.dtype in (np.float32, np.float16) and value.shape == target.shape,
                    "Invalid shape or dtype for " + key)
            target[...] = value
            require(np.array_equal(target, value), "Lossy FP16 conversion for " + key)
        require(sha(raw) == SOURCE_SHA, "Weights changed. Refusing to report a lossless restore.")
        Path(dest).write_bytes(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=["pack", "restore"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fp16", action="store_true", help="Keep the original FP16 storage when packing")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if args.direction == "pack":
        pack(args.input, args.output, args.fp16)
    else:
        if args.fp16:
            parser.error("--fp16 only applies to pack")
        unpack(args.input, args.output)
    print(sha(args.output.read_bytes()), args.output)


if __name__ == "__main__":
    main()
