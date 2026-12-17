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

VIDEO mode (``video``): the first single-face images MediaPipe finds a face in
become short synthetic clips. A window around the face moves along a smooth
path (shift, roll, zoom; bilinear resampling by Pillow), the face then
disappears for a few blank frames and comes back. MediaPipe's FaceLandmarker
runs in VIDEO mode, one fresh instance per clip, frames 33 ms apart. It writes

  video/<clip>/<frame>.ppm  the frames Myth reads
  video_references.json     per frame: timestamp, 478 landmarks (smoothed, as
                            MediaPipe returns them), 52 blendshapes, wall time

Run with the venv that has mediapipe==1.4.0 and pillow:

  python -I reference.py image SOURCE TASK_FILE DETECTOR_TFLITE OUT [--limit N]
  python -I reference.py video SOURCE TASK_FILE OUT [--clips N]

SOURCE is either a WIDER FACE root (WIDER_val/images/ and
wider_face_split/wider_face_val_bbx_gt.txt; single-face selection as below) or
a licensed fixture directory written by fixtures.py (its manifest.json lists
the images in order, with their licences; every image is a candidate).
"""

import argparse
import hashlib
import json
import math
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


def candidates(source: Path, min_face_px: int):
    """(name, path, face box or None, licence or None), in a fixed order."""
    manifest = source / "manifest.json"
    if manifest.exists():
        for e in json.loads(manifest.read_text())["images"]:
            path = source / e["file"]
            assert sha256(path) == e["sha256"], f"{path} differs from its manifest"
            yield e["file"], path, None, e.get("licence")
        return
    gt = source / "wider_face_split" / "wider_face_val_bbx_gt.txt"
    images = source / "WIDER_val" / "images"
    for name, box in sorted(single_face_images(gt, min_face_px)):
        yield name, images / name, box, None


def write_ppm(p: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    p.write_bytes(b"P6\n%d %d\n255\n" % (w, h) + rgb.tobytes())


def check_task(task: Path) -> None:
    assert sha256(task) == TASK_SHA256, "face_landmarker.task is not the pinned bundle"


def landmarker_options(task: Path, mode) -> vision.FaceLandmarkerOptions:
    return vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(task)),
        running_mode=mode,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
    )


def face_result(lm) -> dict:
    if not lm.face_landmarks:
        return {"landmarks": None, "blendshapes": None}
    return {
        "landmarks": [[p.x, p.y, p.z] for p in lm.face_landmarks[0]],
        "blendshapes": {c.category_name: c.score for c in lm.face_blendshapes[0]},
    }


def image_refs(a) -> None:
    check_task(a.task)
    assert sha256(a.detector) == DETECTOR_SHA256, (
        "face_detector.tflite is not the pinned member"
    )
    a.out.mkdir(parents=True, exist_ok=True)

    landmarker = vision.FaceLandmarker.create_from_options(
        landmarker_options(a.task, vision.RunningMode.IMAGE)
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

    entries = []
    for name, path, box, licence in candidates(a.source, a.min_face_px):
        if len(entries) == a.limit:
            break
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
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
            "wider_box_px": list(box) if box else None,
            "licence": licence,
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
        e.update(face_result(lm))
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
                "selection": {
                    "source": a.source.name,
                    "limit": a.limit,
                    "min_face_px": a.min_face_px,
                },
                "images": entries,
            }
        )
    )


# VIDEO clips: canvas, frame step, and the shape of each clip.
CANVAS = (480, 360)
FRAME_MS = 33
MOTION_FRAMES = 30
BLANK_FRAMES = 3
RETURN_FRAMES = 8


def clip_frame(src: Image.Image, face: tuple, k: int, total: int) -> np.ndarray:
    """Frame k of a clip: the canvas shows src around the face, shifted, rolled
    and zoomed along a smooth closed path (Pillow AFFINE, bilinear, black fill)."""
    x, y, w, h = face
    cx, cy = x + w / 2, y + h / 2
    # Base zoom: the annotated face is 30 % of the canvas height.
    zoom = 0.30 * CANVAS[1] / h
    t = k / total
    s = zoom * (1 + 0.12 * math.sin(2 * math.pi * t))
    ang = math.radians(10 * math.sin(2 * math.pi * t))
    ox = 60 * math.sin(2 * math.pi * t)
    oy = 30 * math.sin(4 * math.pi * t)
    # Inverse map canvas (u, v) -> source: centre, unrotate, unscale.
    c, sn = math.cos(ang), math.sin(ang)
    u0, v0 = CANVAS[0] / 2 + ox, CANVAS[1] / 2 + oy
    a, b = c / s, sn / s
    d, e = -sn / s, c / s
    coeffs = (a, b, cx - a * u0 - b * v0, d, e, cy - d * u0 - e * v0)
    img = src.transform(
        CANVAS,
        Image.Transform.AFFINE,
        coeffs,
        Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def video_refs(a) -> None:
    check_task(a.task)
    out = a.out / "video"
    out.mkdir(parents=True, exist_ok=True)
    probe = vision.FaceLandmarker.create_from_options(
        landmarker_options(a.task, vision.RunningMode.IMAGE)
    )
    total = MOTION_FRAMES + RETURN_FRAMES
    blank = np.full((CANVAS[1], CANVAS[0], 3), 128, np.uint8)
    clips = []
    for name, path, box, licence in candidates(a.source, a.min_face_px):
        if len(clips) == a.clips:
            break
        src = Image.open(path).convert("RGB")
        if box is None:
            # No annotation: frame the clip on MediaPipe's landmarks of the photo.
            whole = np.ascontiguousarray(np.asarray(src, dtype=np.uint8))
            found = probe.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=whole)
            ).face_landmarks
            if not found:
                continue
            xs = [p.x * src.width for p in found[0]]
            ys = [p.y * src.height for p in found[0]]
            box = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        first = clip_frame(src, box, 0, total)
        if not probe.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=first)
        ).face_landmarks:
            continue
        ident = f"{len(clips):02d}"
        (out / ident).mkdir(exist_ok=True)
        # Motion, then the face is gone, then it comes back further along the path.
        plan = (
            [("face", k) for k in range(MOTION_FRAMES)]
            + [("blank", None)] * BLANK_FRAMES
            + [("face", MOTION_FRAMES + k) for k in range(RETURN_FRAMES)]
        )
        landmarker = vision.FaceLandmarker.create_from_options(
            landmarker_options(a.task, vision.RunningMode.VIDEO)
        )
        frames = []
        for i, (kind, k) in enumerate(plan):
            rgb = blank if kind == "blank" else clip_frame(src, box, k, total)
            ts = i * FRAME_MS
            t0 = time.perf_counter_ns()
            lm = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
            )
            t1 = time.perf_counter_ns()
            write_ppm(out / ident / f"{i:03d}.ppm", rgb)
            f = {
                "frame": i,
                "kind": kind,
                "timestamp_ms": ts,
                "pixels_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "mediapipe_ns": t1 - t0,
            }
            f.update(face_result(lm))
            frames.append(f)
        landmarker.close()
        present = sum(f["landmarks"] is not None for f in frames)
        print(ident, name, f"{present}/{len(frames)} frames with a face", flush=True)
        clips.append(
            {"id": ident, "source": name, "licence": licence, "frames": frames}
        )

    (a.out / "video_references.json").write_text(
        json.dumps(
            {
                "mediapipe": mp.__version__,
                "task_sha256": TASK_SHA256,
                "canvas": list(CANVAS),
                "frame_ms": FRAME_MS,
                "plan": {
                    "motion": MOTION_FRAMES,
                    "blank": BLANK_FRAMES,
                    "return": RETURN_FRAMES,
                },
                "selection": {
                    "source": a.source.name,
                    "clips": a.clips,
                    "min_face_px": a.min_face_px,
                },
                "clips": clips,
            }
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    im = sub.add_parser("image")
    im.add_argument("source", type=Path, help="WIDER root or fixtures.py directory")
    im.add_argument("task", type=Path)
    im.add_argument("detector", type=Path)
    im.add_argument("out", type=Path)
    im.add_argument("--limit", type=int, default=100)
    im.add_argument("--min-face-px", type=int, default=100)
    vi = sub.add_parser("video")
    vi.add_argument("source", type=Path, help="WIDER root or fixtures.py directory")
    vi.add_argument("task", type=Path)
    vi.add_argument("out", type=Path)
    vi.add_argument("--clips", type=int, default=8)
    vi.add_argument("--min-face-px", type=int, default=100)
    a = ap.parse_args()
    if a.mode == "image":
        image_refs(a)
    else:
        video_refs(a)


if __name__ == "__main__":
    main()
