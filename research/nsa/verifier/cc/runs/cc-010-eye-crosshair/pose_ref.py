"""MediaPipe head pose (facial transformation matrix) per frame, streaming. usage: CLIP TASK OUT.npy"""
import sys

import av
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

o = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=sys.argv[2]),
                                 running_mode=vision.RunningMode.VIDEO, num_faces=1,
                                 output_facial_transformation_matrixes=True)
out = []
with vision.FaceLandmarker.create_from_options(o) as lm:
    c = av.open(sys.argv[1])
    for i, f in enumerate(c.decode(video=0)):
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=f.to_ndarray(format="rgb24")),
                                round(i * 1000 / 24))
        m = r.facial_transformation_matrixes
        out.append(np.asarray(m[0]) if m else np.full((4, 4), np.nan))
np.save(sys.argv[3], np.array(out))
