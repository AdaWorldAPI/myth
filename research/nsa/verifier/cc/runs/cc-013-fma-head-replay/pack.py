"""cc-013: put mesh and tracks into viewer.html as one file. Output holds face-derived motion: keep it local.
usage: python -I pack.py HEAD.npz OUT.html "Name=track.json" ..."""
import base64
import json
import os
import sys

import numpy as np

SHAPES = """_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft
cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft
eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight jawForward jawLeft jawOpen
jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel mouthLeft mouthLowerDownLeft
mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower
mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight
noseSneerLeft noseSneerRight""".split()
assert len(SHAPES) == 52
z = np.load(sys.argv[1])
b64 = lambda a: base64.b64encode(a.tobytes()).decode()
pos = z["pos"]
assert np.abs(pos).max() * 20 < 32767
d = dict(pos=b64(np.round(pos * 20).astype("<i2")), nrm=b64(np.round(z["nrm"] * 127).astype("i1")), part=b64(z["part"].astype("u1")),
         tri=b64(z["tri"].astype("<u4")), names=z["names"].tolist(), fma=z["fma"].tolist(), kind=z["kind"].tolist(), names52=SHAPES,
         tracks=[dict(json.load(open(a.split("=", 1)[1])), name=a.split("=", 1)[0]) for a in sys.argv[3:]])
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.html"), encoding="utf-8") as f:
    page = f.read()
assert page.count("/*DATA*/") == 1
page = page.replace("/*DATA*/", json.dumps(d, separators=(",", ":")).replace("</", "<\\/")).replace("v=>v/64", "v=>v/20")
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write(page)
print(len(page) // 1024, "KiB")
