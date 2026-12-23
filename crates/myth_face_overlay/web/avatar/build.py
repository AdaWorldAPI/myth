"""ICT-FaceKit's Light model -> one compact file for the face mirror.

    git clone https://github.com/USC-ICT/ICT-FaceKit      (pinned: COMMIT)
    python3 -I build.py <ICT-FaceKit>/FaceXModel ict-light.mfa

Standard library only. What it does to the model (MIT, see LICENSE-ICT-FaceKit):

* keeps skin, eye sockets, mouth, gums, teeth and eyeballs; drops the
  transparent helpers (tear fluid, eye blend, occlusion) and the eyelashes,
* splits the iris mesh into white, iris and pupil and opens the eyeball's
  clear front, which would hide them,
* splits lips and eyebrows from the skin, so they can have their own colour,
* names shapes like MediaPipe (`mouthSmile_L` -> `mouthSmileLeft`) and adds
  the two halves of `browInnerUp` and of `cheekPuff`; drops `cheekRaiser` and
  `PupilDilate`, which no MediaPipe channel drives,
* stores a shape as its moved vertices only (over 0.05 mm), 16 bit per axis.

Little-endian. The vertices of a part are contiguous; units are centimetres,
+x is the subject's left, +y up, +z out of the face.

    b"MFA1"  u32 vertices, u32 indices, u16 parts, u16 shapes
    parts    u8 kind, u8 eye, u32 first vertex, u32 count, u32 first index, u32 count
    eyes     2 x 3 f32 eyeball centres (left, right)
    points   68 x u16 Multi-PIE landmark vertices
    twins    per vertex, u16 the first vertex at the same place (parts share
             a border; their normals must agree there)
    vertices 3 f32 each
    indices  u16 (triangles, counter-clockwise from outside)
    shapes   u8 name length, name, f32 step, u32 count, count x u16 vertex,
             count x 3 i16 (delta / step)
"""
import json
import struct
import sys
from pathlib import Path

COMMIT = "da5f95a607f5e6b37755b38d3385d7f2853732e5"
SKIN, MOUTH, TEETH, SCLERA, IRIS, PUPIL, LIPS, BROWS = range(8)
LEFT, RIGHT = 1, 2
# (kind, eye, polygon ranges) from the README's topology tables.
PARTS = [
    (SKIN, 0, [(0, 11144), (13226, 14034)]),
    (MOUTH, 0, [(11144, 13226), (14034, 17006)]),
    (TEETH, 0, [(17006, 21496)]),
    (SCLERA, LEFT, [(21496, 22296)]),
    (IRIS, LEFT, [(22296, 23094)]),
    (SCLERA, RIGHT, [(23094, 23894)]),
    (IRIS, RIGHT, [(23894, 24692)]),
]
# Radii as a share of the eyeball's: a human iris is about 12 mm across in a
# 24 mm ball, the pupil in room light about 5 mm.
IRIS_SHARE, PUPIL_SHARE = 0.49, 0.20
OUTER_LIP = range(48, 60)  # Multi-PIE landmarks, a closed line
BROW_LINES = (range(17, 22), range(22, 27))
BROW_HALF_HEIGHT = 0.33
EPSILON = 0.005


def obj(path):
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            vertices.append(tuple(map(float, line.split()[1:4])))
        elif line.startswith("f "):
            faces.append([int(c.split("/")[0]) - 1 for c in line.split()[1:]])
    return vertices, faces


def sphere_centre(points):
    """Least-squares sphere: |p|^2 = 2 c.p + k, by the normal equations."""
    a = [[0.0] * 5 for _ in range(4)]
    for p in points:
        row = [2 * p[0], 2 * p[1], 2 * p[2], 1.0, sum(v * v for v in p)]
        for i in range(4):
            for j in range(5):
                a[i][j] += row[i] * row[j]
    for i in range(4):
        k = max(range(i, 4), key=lambda r: abs(a[r][i]))
        a[i], a[k] = a[k], a[i]
        for r in range(4):
            if r != i:
                f = a[r][i] / a[i][i]
                a[r] = [x - f * y for x, y in zip(a[r], a[i])]
    return [a[i][4] / a[i][i] for i in range(3)]


def channel(name):
    """The MediaPipe channel a shape belongs to, or None."""
    if name.startswith(("cheekRaiser", "PupilDilate")):
        return None
    base, _, side = name.partition("_")
    if base in ("browInnerUp", "cheekPuff"):
        return base
    return base + {"": "", "L": "Left", "R": "Right"}[side]


def split_eye(sclera, iris, neutral):
    """The white with its clear front open, the iris ring and the pupil."""
    used = {v for f in iris for v in f}
    mid = [(min(neutral[v][d] for v in used) + max(neutral[v][d] for v in used)) / 2 for d in (0, 1)]
    back = min(neutral[v][2] for v in used)

    def away(f):
        return [((neutral[v][0] - mid[0]) ** 2 + (neutral[v][1] - mid[1]) ** 2) ** 0.5 for v in f]

    radius = max(max(away(f)) for f in iris)
    before = lambda f: max(neutral[v][2] for v in f) > back and max(away(f)) < radius
    white = [f for f in sclera if not before(f)]
    centre = sphere_centre([neutral[v] for v in {v for f in white for v in f}])
    ball = sum(sum((a - b) ** 2 for a, b in zip(neutral[f[0]], centre)) ** 0.5 for f in white) / len(white)
    rings = ([], [], [])
    for f in iris:
        rings[(max(away(f)) <= IRIS_SHARE * ball) + (max(away(f)) <= PUPIL_SHARE * ball)].append(f)
    return centre, white + rings[0], rings[1], rings[2]


def split_skin(skin, neutral, points):
    """Skin, lips and eyebrows, by where a polygon's middle lies in front view."""
    outline = [neutral[points[i]] for i in OUTER_LIP]
    lines = [[neutral[points[i]] for i in line] for line in BROW_LINES]

    def in_lips(x, y):
        inside = False
        for p, q in zip(outline, outline[1:] + outline[:1]):
            if (p[1] > y) != (q[1] > y) and x < p[0] + (y - p[1]) * (q[0] - p[0]) / (q[1] - p[1]):
                inside = not inside
        return inside

    def in_brow(x, y):
        for line in lines:
            for p, q in zip(line, line[1:]):
                a, b = sorted((p, q))
                if a[0] <= x <= b[0]:
                    return abs(y - a[1] - (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])) < BROW_HALF_HEIGHT
        return False

    kinds = []
    for f in skin:
        x, y, z = (sum(neutral[v][d] for v in f) / len(f) for d in range(3))
        front = z > 5
        kinds.append(LIPS if front and in_lips(x, y) else BROWS if front and in_brow(x, y) else SKIN)

    # Even out the edges: fill notches and drop teeth, by a polygon's neighbours.
    sides = {}
    for i, f in enumerate(skin):
        for a, b in zip(f, f[1:] + f[:1]):
            sides.setdefault(frozenset((a, b)), []).append(i)
    near = [[] for _ in skin]
    for both in sides.values():
        for i in both:
            near[i] += [j for j in both if j != i]
    for kind in (LIPS, BROWS):
        for _ in range(3):
            count = [sum(kinds[j] == kind for j in js) for js in near]
            for i, n in enumerate(count):
                if kinds[i] == SKIN and n >= 3:
                    kinds[i] = kind
                elif kinds[i] == kind and n <= 1:
                    kinds[i] = SKIN
    return [(kind, 0, [f for f, k in zip(skin, kinds) if k == kind]) for kind in (SKIN, LIPS, BROWS)]


def main(source, target):
    source = Path(source)
    neutral, faces = obj(source / "generic_neutral_mesh.obj")
    assert (len(neutral), len(faces)) == (26719, 26384), "not the Light topology"

    points = json.loads((source / "vertex_indices.json").read_text())["idx_to_landmark_verts"]

    parts, centres = [], []
    for kind, eye, ranges in PARTS:
        polygons = [f for a, b in ranges for f in faces[a:b]]
        if kind == SKIN:
            parts += split_skin(polygons, neutral, points)
        elif kind == IRIS:
            _, _, sclera = parts.pop()
            centre, whites, iris, pupil = split_eye(sclera, polygons, neutral)
            centres.append(centre)
            parts += [(SCLERA, eye, whites), (IRIS, eye, iris), (PUPIL, eye, pupil)]
        else:
            parts.append((kind, eye, polygons))

    # A vertex shared by two parts is stored once per part.
    order, copies, indices, table = [], {}, [], []
    for kind, eye, polygons in parts:
        assert polygons, (kind, eye)
        first_vertex, first_index, local = len(order), len(indices), {}
        for f in polygons:
            for v in f:
                if v not in local:
                    local[v] = len(order)
                    copies.setdefault(v, []).append(len(order))
                    order.append(v)
            for k in range(1, len(f) - 1):
                indices += [local[f[0]], local[f[k]], local[f[k + 1]]]
        table.append((kind, eye, first_vertex, len(order) - first_vertex, first_index, len(indices) - first_index))
    assert len(order) < 65536

    shapes = {}
    for path in sorted(source.glob("*.obj")):
        if path.stem.startswith(("identity", "generic")) or not channel(path.stem):
            continue
        moved = shapes.setdefault(channel(path.stem), {})
        for v, (p, q) in enumerate(zip(obj(path)[0], neutral)):
            if v in copies and any(abs(a - b) > EPSILON for a, b in zip(p, q)):
                old = moved.get(v, (0.0, 0.0, 0.0))
                moved[v] = tuple(o + a - b for o, a, b in zip(old, p, q))
    assert len(shapes) == 51, sorted(shapes)

    out = bytearray(b"MFA1" + struct.pack("<IIHH", len(order), len(indices), len(table), len(shapes)))
    for row in table:
        out += struct.pack("<BBIIII", *row)
    for centre in centres:
        out += struct.pack("<3f", *centre)
    out += struct.pack("<68H", *(copies[v][0] for v in points))
    out += struct.pack(f"<{len(order)}H", *(copies[v][0] for v in order))
    for v in order:
        out += struct.pack("<3f", *neutral[v])
    out += struct.pack(f"<{len(indices)}H", *indices)
    for name in sorted(shapes):
        rows = sorted((c, d) for v, d in shapes[name].items() for c in copies[v])
        step = max(abs(x) for _, d in rows for x in d) / 32767
        out += struct.pack("<B", len(name)) + name.encode() + struct.pack("<fI", step, len(rows))
        out += struct.pack(f"<{len(rows)}H", *(c for c, _ in rows))
        out += struct.pack(f"<{3 * len(rows)}h", *(round(x / step) for _, d in rows for x in d))
    Path(target).write_bytes(out)
    print(f"{target}: {len(order)} vertices, {len(indices) // 3} triangles, {len(shapes)} shapes, {len(out)} bytes")


if __name__ == "__main__":
    main(*sys.argv[1:])
