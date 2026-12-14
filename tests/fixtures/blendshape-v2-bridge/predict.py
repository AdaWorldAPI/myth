"""Score one frame of MediaPipe landmarks locally, without running a LiteRT interpreter."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "golden.json").read_text())
NAMES = INPUT["output_names"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_weights(path):
    # This path only reads tensors, it never reads the graph metadata.
    return {key.removeprefix("blendshapes."): a.astype(np.float32)
            for key, a in load_file(str(path)).items()}


def forward(landmarks, w):
    """Float32 execution of the four MLP-Mixer blocks with a [146,2] pixel-space input."""
    def linear(x, layer):
        return x @ w[layer + ".weight"].T + w[layer + ".bias"]

    def norm(x, layer):
        y = x - x.mean(axis=-1, keepdims=True)
        return (y / np.sqrt((y*y).mean(axis=-1, keepdims=True) + np.float32(1e-6))) * w[layer + ".weight"]

    def mix(x, layer):
        return linear(np.maximum(linear(x, layer + "1"), np.float32(0)), layer + "2")

    centered = np.asarray(landmarks, dtype=np.float32).reshape(146, 2)
    centered = centered - centered.mean(axis=0)
    radius = np.sqrt((centered * centered).sum(axis=1)).mean()
    require(np.isfinite(radius) and radius > 1e-8, "Degenerate face")
    x = linear((centered / radius * np.float32(0.5)).T, "token_reduce").T
    x = np.concatenate([w["cls_token"][0], linear(x, "token_embed")], axis=0)
    for i in range(4):
        base = f"blocks.{i}."
        x = x + mix(norm(x, base + "ln1").T, base + "token_mlp").T
        x = x + mix(norm(x, base + "ln2"), base + "channel_mlp")
    logits = linear(x[0], "head")
    return 1 / (1 + np.exp(-logits))


def pack_478(pixel_xy):
    """MediaPipe Face Landmarker slots in the original frame, using x and y only."""
    a = np.asarray(pixel_xy, dtype=np.float32)
    require(a.shape in ((478, 2), (478, 3)), "Expected a 478-point mesh")
    return a[INPUT["landmark_indices"], :2].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path, nargs="?", help="JSON array of 478 or 146 pixel coordinates")
    parser.add_argument("--weights", type=Path, default=HERE / "face_blendshapes_fp16.safetensors")
    args = parser.parse_args()
    if args.points is None:
        coords = np.array(INPUT["input"], dtype=np.float32).reshape(146, 2)
    else:
        coords = np.asarray(json.loads(args.points.read_text()), dtype=np.float32)
        if coords.shape != (146, 2):
            coords = pack_478(coords)
    out = forward(coords, read_weights(args.weights))
    print(json.dumps(dict(zip(NAMES, out.tolist())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
