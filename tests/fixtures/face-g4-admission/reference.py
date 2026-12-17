"""Independent MediaPipe references for the Face Landmarker G4 admission (EXO-640).

Selects single-face images from a local WIDER FACE validation set, decodes each once
with Pillow, and hands the same RGB pixels to

  * MediaPipe FaceDetector  (the bundle's face_detector.tflite), and
  * MediaPipe FaceLandmarker (the whole face_landmarker.task, IMAGE mode, blendshapes on).

It writes, into OUT (never into the repository):

  <id>.ppm          the decoded RGB pixels (P6) Myth reads
  references.json   per image: WIDER box, MediaPipe detection, 478 landmarks,
                    52 blendshape scores, and MediaPipe's own wall time

WIDER FACE is licensed for non-commercial research only. The images, the PPM copies
and the references are face-derived data: keep them out of git. Only this script,
the Rust comparison and aggregate metrics are committed.

Run with the venv that has mediapipe==1.4.0 and pillow:

  python -I reference.py WIDER_ROOT TASK_FILE DETECTOR_TFLITE OUT [--limit N]

WIDER_ROOT holds WIDER_val/images/ and wider_face_split/wider_face_val_bbx_gt.txt.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from PIL import Image

TASK_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
DETECTOR_SHA256 = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def single_face_images(gt: Path, min_face_px: int):
    """WIDER val entries with exactly one annotated face that is large, sharp,
    unoccluded, typical pose, normal illumination and valid."""
    lines = gt.read_text().split("\n")
    i = 0
    while i < len(lines) and lines[i].strip():
        name = lines[i].strip()
        n = int(lines[i + 1])
        rows = [lines[i + 2 + k].split() for k in range(max(n, 1))]
        i += 2 + max(n, 1)
        if n != 1:
            continue
        x, y, w, h, blur, _expr, illum, invalid, occl, pose = map(int, rows[0][:10])
        if (
            blur == 0
            and illum == 0
            and invalid == 0
            and occl == 0
            and pose == 0
            and min(w, h) >= min_face_px
        ):
            yield name, (x, y, w, h)


def write_ppm(p: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    p.write_bytes(b"P6\n%d %d\n255\n" % (w, h) + rgb.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wider_root", type=Path)
    ap.add_argument("task", type=Path)
    ap.add_argument("detector", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--min-face-px", type=int, default=100)
    a = ap.parse_args()

    assert sha256(a.task) == TASK_SHA256, (
        "face_landmarker.task is not the pinned bundle"
    )
    assert sha256(a.detector) == DETECTOR_SHA256, (
        "face_detector.tflite is not the pinned member"
    )
    a.out.mkdir(parents=True, exist_ok=True)

    landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(a.task)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=True,
        )
    )
    # The landmarker's inner detector graph uses NMS threshold 0.5
    # (FaceDetectorGraphOptions default); the FaceDetector task defaults to 0.3.
    detector = vision.FaceDetector.create_from_options(
        vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(a.detector)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=0.5,
            min_suppression_threshold=0.5,
        )
    )

    gt = a.wider_root / "wider_face_split" / "wider_face_val_bbx_gt.txt"
    images = a.wider_root / "WIDER_val" / "images"
    entries = []
    for name, box in sorted(single_face_images(gt, a.min_face_px)):
        if len(entries) == a.limit:
            break
        rgb = np.asarray(Image.open(images / name).convert("RGB"), dtype=np.uint8)
        rgb = np.ascontiguousarray(rgb)
        h, w, _ = rgb.shape
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        t0 = time.perf_counter_ns()
        lm = landmarker.detect(image)
        t1 = time.perf_counter_ns()
        dets = detector.detect(image).detections
        t2 = time.perf_counter_ns()

        ident = f"{len(entries):04d}"
        write_ppm(a.out / f"{ident}.ppm", rgb)
        e = {
            "id": ident,
            "source": name,
            "width": w,
            "height": h,
            "pixels_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "wider_box_px": list(box),
            "mediapipe_landmarker_ns": t1 - t0,
            "mediapipe_detector_ns": t2 - t1,
            "detection": None,
            "landmarks": None,
            "blendshapes": None,
        }
        if dets:
            d = max(dets, key=lambda d: d.categories[0].score)
            b = d.bounding_box
            e["detection"] = {
                "score": d.categories[0].score,
                # FaceDetector reports an integer pixel box (rounded by the task API).
                "box_px": [b.origin_x, b.origin_y, b.width, b.height],
                "keypoints": [[k.x, k.y] for k in d.keypoints],
                "count": len(dets),
            }
        if lm.face_landmarks:
            e["landmarks"] = [[p.x, p.y, p.z] for p in lm.face_landmarks[0]]
            e["blendshapes"] = {
                c.category_name: c.score for c in lm.face_blendshapes[0]
            }
        entries.append(e)
        print(
            ident,
            name,
            "det" if dets else "-",
            "lm" if lm.face_landmarks else "-",
            flush=True,
        )

    (a.out / "references.json").write_text(
        json.dumps(
            {
                "mediapipe": mp.__version__,
                "task_sha256": TASK_SHA256,
                "detector_sha256": DETECTOR_SHA256,
                "selection": {"limit": a.limit, "min_face_px": a.min_face_px},
                "images": entries,
            }
        )
    )


if __name__ == "__main__":
    main()
