"""Cross-check a NumPy implementation reading the weights against the LiteRT CPU reference."""
import json
from pathlib import Path
import tempfile

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from safetensors.numpy import load_file, save_file

from bridge import SOURCE_SHA, pack, require, sha, unpack
from predict import NAMES, INPUT, forward, pack_478, read_weights

HERE = Path(__file__).resolve().parent
MODEL = HERE / "face_blendshapes.tflite"


def closed_eye_inputs():
    """Rebuild the Flutter package's virtual 478 slots, with and without lid refinement."""
    f = json.loads((HERE / "closed_eyes.json").read_text())
    base = np.array(f["mesh"], np.float32).reshape(468, 2)
    iris = np.array(f["iris"], np.float32).reshape(152, 2)
    virtual = np.vstack((base, iris[71:76], iris[147:152]))
    coarse = pack_478(virtual)
    for index, src in f["eyelid_indices"].items():
        virtual[int(index)] = iris[src]
    return coarse, pack_478(virtual)


def reference(raw):
    interp = Interpreter(model_content=raw, num_threads=1,
                         experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    def infer(points):
        interp.set_tensor(inp["index"], np.asarray(points, np.float32).reshape(1, 146, 2))
        interp.invoke()
        return interp.get_tensor(out["index"]).reshape(52)
    return infer


def err(a, b):
    return float(np.max(np.abs(a-b)))


def main():
    raw = MODEL.read_bytes()
    require(sha(raw) == SOURCE_SHA, "Original asset hash mismatch")
    lite = reference(raw)
    sample = np.array(INPUT["input"], dtype=np.float32).reshape(146, 2)
    expected = np.array(INPUT["expected"], dtype=np.float32)
    require(len(NAMES) == 52 and len(INPUT["landmark_indices"]) == 146, "Bad fixture")
    # These are numeric stress inputs only. They are not 64 real portraits.
    rng = np.random.default_rng(2026)
    probes = [sample] + [(sample + rng.normal(0, 3.0, sample.shape)).astype(np.float32)
                         for _ in range(64)]
    probes.extend(closed_eye_inputs())
    ref = np.stack([lite(x) for x in probes])
    blink = [NAMES.index(key) for key in ("eyeBlinkLeft", "eyeBlinkRight")]
    require(np.max(ref[-2, blink]) < 0.4 and np.min(ref[-1, blink]) > 0.4,
            "Eyelid regression did not reproduce")
    report = {"source_sha256": SOURCE_SHA, "source_bytes": len(raw), "source_fixtures": 2, "input_count": len(probes),
              "closed_eye_blink_L_R": {"coarse": ref[-2, blink].tolist(),
                                     "refined": ref[-1, blink].tolist()},
              "perturbations": 64, "seed": 2026, "outputs_each": 52,
              "litert_vs_published_max_abs": err(ref[0], expected),
              "readout": "NumPy float32 vs LiteRT CPU BUILTIN_REF", "results": {}}
    require(report["litert_vs_published_max_abs"] < 1e-4, "Reference fixture failed")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for kind in ("fp16", "fp32"):
            given = HERE / f"face_blendshapes_{kind}.safetensors"
            rebuilt = tmp / f"{kind}.safetensors"
            restored = tmp / f"{kind}.tflite"
            pack(MODEL, rebuilt, fp16=kind == "fp16")
            data = read_weights(given)
            regen = read_weights(rebuilt)
            require(data.keys() == regen.keys() and all(np.array_equal(a, regen[k])
                                                        for k, a in data.items()), "Repack changed weights")
            unpack(given, restored)
            require(restored.read_bytes() == raw, "Round trip mismatch")
            require(np.array_equal(reference(restored.read_bytes())(sample), ref[0]), "Restore output mismatch")
            preds = np.stack([forward(x, data) for x in probes])
            diff = np.abs(preds-ref)
            require(np.isfinite(preds).all() and (preds >= 0).all() and (preds <= 1).all(), "Bad outputs")
            worst = np.unravel_index(diff.argmax(), diff.shape)
            report["results"][kind] = {
                "weights_bytes": given.stat().st_size, "weights_file_sha256": sha(given.read_bytes()),
                "restored_sha256": sha(restored.read_bytes()), "byte_identical": True,
                "refined_blink_L_R": preds[-1, blink].tolist(),
                "named_tensors": len(data), "parameters": sum(a.size for a in data.values()),
                "fixture_vs_litert_max_abs": err(preds[0], ref[0]),
                "fixture_vs_published_max_abs": err(preds[0], expected),
                "all_vs_litert_max_abs": float(diff.max()),
                "all_vs_litert_mean_abs": float(diff.mean()),
                "worst_input": int(worst[0]), "worst_channel": NAMES[worst[1]]}
            # Negative control. A plain state dict with graph metadata stripped cannot restore.
            only_weights = tmp / "weights_only.safetensors"
            save_file(load_file(str(given)), str(only_weights))
            try:
                unpack(only_weights, tmp / "missing.tflite")
            except ValueError as exc:
                require("metadata missing" in str(exc), "Unexpected failure mode")
            else:
                raise RuntimeError("Stripped metadata check failed")
    print(json.dumps(report, indent=2))
    require(all(v["all_vs_litert_max_abs"] < 1e-4 for v in report["results"].values()),
            "Numerical comparison failed")


if __name__ == "__main__":
    main()
