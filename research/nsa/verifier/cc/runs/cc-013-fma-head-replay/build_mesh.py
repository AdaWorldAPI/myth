"""cc-013: a small, FMA-addressed head from two bakes of the same body.
Bones and facial / jaw muscles: BodyParts3D 3.0 STL files (the 4.0 bake has no facial muscles).
Eyes, eye muscles, lid plates: the q2 release body.soa.gz (BSO2 ver 6), aligned on the skull bones.
Vertices are clustered per part on a small grid. Output npz: pos (mm: left, up, front), nrm, part, tri, names, fma.
usage: python -I build_mesh.py BP3D_DIR FILES.txt BODY.soa.gz OUT.npz"""
import csv
import gzip
import json
import re
import struct
import sys

import numpy as np

root, files, soa, out = sys.argv[1:5]
NAME = dict(x.split("\t")[:2] for x in open(root + "/assets/BodyParts3D_data/parts_list_e.txt", encoding="utf-8").read().splitlines()[1:])
MUSCLE = r"orbicularis|zygomaticus|frontalis|corrugator sup|risorius|buccinator|mentalis|platysma|depressor (anguli|labii|septi)|levator (labii|anguli)|masseter|temporalis|pterygoid|procerus|nasalis|sternocleidomastoid"
BONE = r"^(frontal|occipital|sphenoid) bone$|^(left|right) (parietal|temporal|nasal|lacrimal|palatine|zygomatic) bone$|^(left|right) maxilla$|^mandible$|^vomer$| tooth$|^atlas$|^axis$|^(third|fourth) cervical vertebra$|^set of nasal cartilages$"
EYE = r"^(left|right) (sclera|iris|lens|(superior|inferior|medial|lateral) rectus|(superior|inferior) oblique|levator palpebrae superioris)$|^tarsal plate of (left|right) (upper|lower) eyelid$"


def stl(p):
    b = open(p, "rb").read()
    n, = struct.unpack_from("<I", b, 80)
    assert len(b) == 84 + 50 * n, p
    return np.frombuffer(b, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)["v"].astype(float)


def cluster(tri, cell):
    """Triangles (n,3,3) -> welded vertices and index, vertices averaged per grid cell."""
    v = tri.reshape(-1, 3)
    _, inv = np.unique(np.floor(v / cell).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    p = np.stack([np.bincount(inv, v[:, k]) / n for k in range(3)], 1)
    t = inv.reshape(-1, 3)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    t = t[np.unique(np.sort(t, 1), axis=0, return_index=True)[1]]
    f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    m = np.zeros_like(p)
    for k in range(3):
        np.add.at(m, t[:, k], f)
    return p, t, m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


parts = {}
have = [x.strip() for x in open(files) if x.strip().endswith(".stl") and "BodyParts3D_data/stl" in x]
for f in have:
    i = f.rsplit("/", 1)[1][:-4]
    n = NAME.get(i, "")
    kind = "muscle" if re.search(MUSCLE, n) else "bone" if re.search(BONE, n) else None
    if kind and not (n in ("frontalis", "platysma")):
        parts[n] = (i, kind, stl(root + "/" + f))

b = gzip.open(soa).read()
ver, nC, nV, nT = struct.unpack_from("<HIII", b, 4)
assert b[:4] == b"BSO2" and ver == 6
o = 18 + 18 * nC
lab = np.frombuffer(b, "<u4", nC, o)
o += 4 * nC + 12 * nC + 8 * nC
pos = np.frombuffer(b, "<f2", 3 * nV, o).reshape(-1, 3).astype(float)
row = np.frombuffer(b, "<u4", nV, o + 12 * nV)
idx = np.frombuffer(b, "<u4", 3 * nT, o + 16 * nV).reshape(-1, 3)
q = o + 16 * nV + 12 * nT
k, = struct.unpack_from("<I", b, q)
L = json.loads(b[q + 4:q + 4 + k])
L = L.get("names", L) if isinstance(L, dict) else L
R = {L[lab[c]]: c for c in range(nC)}
A, B = [], []
for n in ("mandible", "left maxilla", "right maxilla", "left zygomatic bone", "right zygomatic bone", "frontal bone"):
    w, v = pos[row == R[n]], parts[n][2].reshape(-1, 3)
    for lo in (0.02, 0.98):
        A.append(np.quantile(w, lo, 0))
        B.append(np.quantile(v, lo, 0))
A, B = np.array(A), np.array(B)
fit = [np.polyfit(A[:, a], B[:, a], 1) for a in range(3)]
res = np.stack([np.polyval(fit[a], A[:, a]) - B[:, a] for a in range(3)], 1)
print("bake -> mm scale", [round(f[0], 1) for f in fit], "residual mm rms", res.std(0).round(2), "max", np.abs(res).max(0).round(2))
mm = np.stack([np.polyval(fit[a], pos[:, a]) for a in range(3)], 1)
csv.field_size_limit(10 ** 9)
ids = {}
for x in csv.reader(open(root + "/assets/BodyParts3D_data/FMA.csv", encoding="utf-8", errors="replace")):
    if len(x) > 1 and re.search(r"\d+$", x[0]):
        ids.setdefault(x[1].lower(), "FMA" + re.search(r"\d+$", x[0])[0])
tr = row[idx[:, 0]]
for n, c in R.items():
    if re.search(EYE, n):
        t = mm[idx[tr == c]]
        t = t[(np.abs(t - np.median(t.reshape(-1, 3), 0)) < [22, 40, 22]).all((1, 2))]  # stray decimation triangles
        parts[n] = (ids.get(n) or ids.get(n + " muscle") or ids.get(n.replace("lens", "crystalline lens"), ""), "eye", t)

P, T, M, W, meta = [], [], [], [], []
base = 0
for n, (i, kind, tri) in sorted(parts.items(), key=lambda x: (x[1][1], x[0])):
    if n.endswith("platysma") or "sternocleido" in n or kind == "bone":
        tri = tri[(tri[:, :, 2] > 1405).all(1)]
    if len(tri) == 0:
        continue
    cell = {"bone": 1.6 if "tooth" in n or "cartilage" in n else 4.0, "muscle": 1.8, "eye": 1.0}[kind]
    if re.search("temporalis|platysma|sternocleido", n):
        cell = 3.2
    p, t, m = cluster(tri, cell)
    P.append(p)
    M.append(m)
    T.append(t + base)
    W.append(np.full(len(p), len(meta)))
    meta.append((n, i, kind))
    base += len(p)
P, M, T, W = map(np.concatenate, (P, M, T, W))
swap = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)  # left, up, front
np.savez(out, pos=swap(P), nrm=swap(M), tri=T, part=W, names=[m[0] for m in meta], fma=[m[1] for m in meta], kind=[m[2] for m in meta])
print(len(meta), "parts", len(P), "vertices", len(T), "triangles")
print("without address:", [m[0] for m in meta if not m[1]])
Q = swap(P)
for n in ("left sclera", "right sclera", "left iris", "mandible", "orbicularis oris", "palpebral part of left orbicularis oculi", "tarsal plate of left upper eyelid"):
    z = Q[W == [m[0] for m in meta].index(n)]
    print(n, z.min(0).round(1), z.max(0).round(1))
