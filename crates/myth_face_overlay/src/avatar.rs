//! A head that mirrors the face in front of the camera.
//!
//! Two parts, kept apart:
//!
//! * **global**: [`AvatarPose`] is where the head is and how it is turned,
//!   fitted from seven landmarks that expressions barely move,
//! * **local**: [`Avatar::set_scores`] moves the skin with the 52 blendshape
//!   scores and turns the eyeballs with the eight gaze scores.
//!
//! [`Avatar::check`] is the reality check: it measures the same distances on
//! the person and on the head, so a mouth that opens in the camera image and
//! not on the head shows as a number.
//!
//! The head is ICT-FaceKit's Light model (MIT), packed by
//! `web/avatar/build.py`. Shapes are blended on the CPU, so the head moves on
//! the WebGL2 tier too, which has no GPU morph targets.
//!
//! # Left and right
//!
//! Everything here is in the subject's view, un-mirrored: +x is the subject's
//! left, which is the right of an un-mirrored image. Mirroring happens in
//! [`Avatar::place`], for display only.

use std::fmt;
use std::ops::Range;

use glam::{Mat3, Quat, Vec3};
use myth_face_landmarker::Landmark;

const MAGIC: &[u8; 4] = b"MFA1";
/// Multi-PIE landmarks the model names.
const POINTS: usize = 68;

/// How far a full gaze score turns an eyeball, in degrees (sideways, up or
/// down). Chosen by eye, not measured.
const GAZE_DEGREES: [f32; 2] = [30.0, 25.0];

/// What a part of the head is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PartKind {
    Skin,
    Mouth,
    Teeth,
    Sclera,
    Iris,
    Pupil,
    Lips,
    Brows,
}

/// One mesh of the head: contiguous vertices and the triangles over them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub kind: PartKind,
    /// The eyeball it belongs to: 0 the subject's left, 1 the right.
    pub eye: Option<usize>,
    pub vertices: Range<usize>,
    /// Triangles, indexing the whole head's vertices.
    pub indices: Range<usize>,
}

/// Why an avatar file was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AvatarError(pub String);

impl fmt::Display for AvatarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "avatar file refused: {}", self.0)
    }
}

impl std::error::Error for AvatarError {}

fn refuse<T>(why: impl Into<String>) -> Result<T, AvatarError> {
    Err(AvatarError(why.into()))
}

/// A cursor over the file; every read is checked.
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], AvatarError> {
        let Some((now, rest)) = self.0.split_at_checked(n) else {
            return refuse("it ends early");
        };
        self.0 = rest;
        Ok(now)
    }

    fn array<const N: usize>(&mut self, n: usize) -> Result<&'a [[u8; N]], AvatarError> {
        let Some(bytes) = n.checked_mul(N) else {
            return refuse("a count is too large");
        };
        Ok(self.take(bytes)?.as_chunks::<N>().0)
    }

    fn u8(&mut self) -> Result<u8, AvatarError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<usize, AvatarError> {
        Ok(usize::from(u16::from_le_bytes(self.array::<2>(1)?[0])))
    }

    fn u32(&mut self) -> Result<usize, AvatarError> {
        Ok(u32::from_le_bytes(self.array::<4>(1)?[0]) as usize)
    }

    fn f32(&mut self) -> Result<f32, AvatarError> {
        Ok(f32::from_le_bytes(self.array::<4>(1)?[0]))
    }

    fn vec3(&mut self) -> Result<Vec3, AvatarError> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }

    /// `n` vertex numbers below `vertices`.
    fn vertices(&mut self, n: usize, vertices: usize) -> Result<Vec<u16>, AvatarError> {
        let v: Vec<u16> = self
            .array::<2>(n)?
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        if v.iter().any(|&v| usize::from(v) >= vertices) {
            return refuse("a vertex number is past the vertices");
        }
        Ok(v)
    }

    /// A `first, count` range that ends within `end`.
    fn range(&mut self, end: usize) -> Result<Range<usize>, AvatarError> {
        let (first, count) = (self.u32()?, self.u32()?);
        match first.checked_add(count) {
            Some(last) if last <= end => Ok(first..last),
            _ => refuse("a part is past the mesh"),
        }
    }
}

/// The vertices one blendshape moves, and how far at score 1.
#[derive(Clone, Debug)]
struct Shape {
    name: String,
    moves: Vec<(u16, Vec3)>,
}

/// The head at rest: what the file holds.
#[derive(Clone, Debug)]
struct Model {
    parts: Vec<Part>,
    /// Eyeball centres, left and right.
    eyes: [Vec3; 2],
    /// The vertex of each Multi-PIE landmark.
    points: Vec<u16>,
    /// Per vertex, the first one at the same place. Parts share a border and
    /// its normals.
    twins: Vec<u16>,
    rest: Vec<Vec3>,
    indices: Vec<u16>,
    shapes: Vec<Shape>,
}

impl Model {
    fn decode(bytes: &[u8]) -> Result<Self, AvatarError> {
        let mut b = Bytes(bytes);
        if b.take(4)? != MAGIC {
            return refuse("not an MFA1 file");
        }
        let (vertices, indices) = (b.u32()?, b.u32()?);
        let (parts, shapes) = (b.u16()?, b.u16()?);
        let parts = (0..parts)
            .map(|_| Self::part(&mut b, vertices, indices))
            .collect::<Result<Vec<_>, _>>()?;
        let eyes = [b.vec3()?, b.vec3()?];
        let points = b.vertices(POINTS, vertices)?;
        let twins = b.vertices(vertices, vertices)?;
        let rest = b
            .array::<12>(vertices)?
            .iter()
            .map(|v| Bytes(v).vec3())
            .collect::<Result<Vec<_>, _>>()?;
        if !rest.iter().chain(&eyes).all(|v| v.is_finite()) {
            return refuse("a vertex is not finite");
        }
        let indices = b.vertices(indices, vertices)?;
        for p in &parts {
            let inside = |&i: &u16| p.vertices.contains(&usize::from(i));
            if p.indices.len() % 3 != 0 || !indices[p.indices.clone()].iter().all(inside) {
                return refuse("a triangle leaves its part");
            }
        }
        let shapes = (0..shapes)
            .map(|_| Self::shape(&mut b, vertices))
            .collect::<Result<Vec<_>, _>>()?;
        if !b.0.is_empty() {
            return refuse("bytes are left over");
        }
        Ok(Self {
            parts,
            eyes,
            points,
            twins,
            rest,
            indices,
            shapes,
        })
    }

    fn part(b: &mut Bytes<'_>, vertices: usize, indices: usize) -> Result<Part, AvatarError> {
        let kind = match b.u8()? {
            0 => PartKind::Skin,
            1 => PartKind::Mouth,
            2 => PartKind::Teeth,
            3 => PartKind::Sclera,
            4 => PartKind::Iris,
            5 => PartKind::Pupil,
            6 => PartKind::Lips,
            7 => PartKind::Brows,
            k => return refuse(format!("part kind {k}")),
        };
        let eye = match b.u8()? {
            0 => None,
            e @ 1..=2 => Some(usize::from(e) - 1),
            e => return refuse(format!("eye {e}")),
        };
        Ok(Part {
            kind,
            eye,
            vertices: b.range(vertices)?,
            indices: b.range(indices)?,
        })
    }

    fn shape(b: &mut Bytes<'_>, vertices: usize) -> Result<Shape, AvatarError> {
        let n = usize::from(b.u8()?);
        let Ok(name) = String::from_utf8(b.take(n)?.to_vec()) else {
            return refuse("a shape name is not text");
        };
        let step = b.f32()?;
        if !step.is_finite() {
            return refuse(format!("shape {name} has no scale"));
        }
        let n = b.u32()?;
        let which = b.vertices(n, vertices)?;
        let moves = which
            .into_iter()
            .zip(b.array::<6>(n)?)
            .map(|(v, d)| {
                let axis = |k: usize| f32::from(i16::from_le_bytes([d[k], d[k + 1]])) * step;
                (v, Vec3::new(axis(0), axis(2), axis(4)))
            })
            .collect();
        Ok(Shape { name, moves })
    }

    /// The resting vertex of Multi-PIE landmark `point`.
    fn at_rest(&self, point: usize) -> Vec3 {
        self.rest[usize::from(self.points[point])]
    }
}

/// Where the head is in the image and how it is turned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AvatarPose {
    /// Model to camera: +x image right, +y up, +z towards the camera.
    pub rotation: Quat,
    /// Frame pixels per model centimetre.
    pub scale: f32,
    /// The model origin in frame pixels, y down.
    pub origin: [f32; 2],
    /// What the pose leaves unexplained at the anchors: root mean square
    /// distance as a share of the distance between the outer eye corners.
    pub error: f32,
}

impl AvatarPose {
    /// Yaw (towards the subject's left), pitch (up) and roll (towards the
    /// subject's left shoulder), in degrees.
    #[must_use]
    pub fn degrees(&self) -> [f32; 3] {
        let m = Mat3::from_quat(self.rotation);
        // Where the face looks, and where its left-pointing axis lies.
        let (ahead, left) = (m.z_axis, m.x_axis);
        [
            ahead.x.atan2(ahead.z).to_degrees(),
            ahead.y.clamp(-1.0, 1.0).asin().to_degrees(),
            (-left.y).atan2(left.x).to_degrees(),
        ]
    }
}

/// Outer eye corners, inner eye corners, nose bridge, nose tip and nose base:
/// `(Multi-PIE point, face mesh landmark)`.
const ANCHORS: [(usize, usize); 7] = [
    (36, 33),
    (45, 263),
    (39, 133),
    (42, 362),
    (27, 168),
    (30, 4),
    (33, 2),
];

/// One distance measured on the person and on the head, each as a share of
/// the distance between the outer eye corners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measure {
    pub name: &'static str,
    pub person: f32,
    pub head: f32,
}

/// A pair of points: their Multi-PIE numbers and their landmark numbers.
pub(crate) type Pair = ([usize; 2], [usize; 2]);

/// The measured distances: the mean over a list of point pairs.
pub(crate) const MEASURES: [(&str, &[Pair]); 4] = [
    ("MOUTH OPEN", &[([62, 66], [13, 14])]),
    ("MOUTH WIDTH", &[([48, 54], [61, 291])]),
    (
        "LEFT EYE",
        &[([43, 47], [385, 380]), ([44, 46], [387, 373])],
    ),
    (
        "RIGHT EYE",
        &[([37, 41], [160, 144]), ([38, 40], [158, 153])],
    ),
];
const EYE_CORNERS: Pair = ([36, 45], [33, 263]);

/// How to draw the head: canvas pixels per centimetre, the canvas pixel of
/// its origin (y down), and whether the display is mirrored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub scale: f32,
    pub origin: [f32; 2],
    pub mirror: bool,
}

/// The head, holding the expression it was last given.
#[derive(Clone, Debug)]
pub struct Avatar {
    model: Model,
    /// The shape each channel drives.
    shape_of: Vec<Option<usize>>,
    /// Per eye (left, right): the channels looking out, in, up and down.
    gaze: [[Option<usize>; 4]; 2],
    now: Vec<Vec3>,
}

impl Avatar {
    /// Read an avatar file for blendshape `channels` (names in model order).
    ///
    /// # Errors
    /// A damaged file, or a shape that no channel drives.
    pub fn new(bytes: &[u8], channels: &[String]) -> Result<Self, AvatarError> {
        let model = Model::decode(bytes)?;
        let find = |name: &str| channels.iter().position(|c| c == name);
        if let Some(s) = model.shapes.iter().find(|s| find(&s.name).is_none()) {
            return refuse(format!("no channel drives the shape {}", s.name));
        }
        let shape_of = channels
            .iter()
            .map(|c| model.shapes.iter().position(|s| s.name == *c))
            .collect();
        let gaze = ["Left", "Right"]
            .map(|side| ["Out", "In", "Up", "Down"].map(|d| find(&format!("eyeLook{d}{side}"))));
        Ok(Self {
            now: model.rest.clone(),
            model,
            shape_of,
            gaze,
        })
    }

    #[must_use]
    pub fn parts(&self) -> &[Part] {
        &self.model.parts
    }

    /// Triangles of the whole head, counter-clockwise from outside.
    #[must_use]
    pub fn indices(&self) -> &[u16] {
        &self.model.indices
    }

    /// The vertices with the current expression, unposed, in centimetres.
    #[must_use]
    pub fn vertices(&self) -> &[Vec3] {
        &self.now
    }

    /// Take on an expression: one score per channel, 0 to 1. Scores that are
    /// missing or not finite count as 0.
    pub fn set_scores(&mut self, scores: &[f32]) {
        let score = |c: usize| match scores.get(c) {
            Some(s) if s.is_finite() => s.clamp(0.0, 1.0),
            _ => 0.0,
        };
        self.now.copy_from_slice(&self.model.rest);
        for (c, shape) in self.shape_of.iter().enumerate() {
            let s = score(c);
            if let (Some(shape), true) = (*shape, s > 0.0) {
                for &(v, d) in &self.model.shapes[shape].moves {
                    self.now[usize::from(v)] += d * s;
                }
            }
        }
        // The shapes move the lids only; the eyeballs turn about their centre.
        for (eye, look) in self.gaze.iter().enumerate() {
            let [out, inward, up, down] = look.map(|c| c.map_or(0.0, score));
            // Out is towards +x for the left eye and towards -x for the right.
            let left = if eye == 0 { out - inward } else { inward - out };
            let turn = Quat::from_rotation_y((left * GAZE_DEGREES[0]).to_radians())
                * Quat::from_rotation_x(((down - up) * GAZE_DEGREES[1]).to_radians());
            let centre = self.model.eyes[eye];
            for p in self.model.parts.iter().filter(|p| p.eye == Some(eye)) {
                for v in &mut self.now[p.vertices.clone()] {
                    *v = centre + turn * (*v - centre);
                }
            }
        }
    }

    /// Fit the head pose to the landmarks of a `width × height` frame: the
    /// similarity transform that best maps the resting head's anchors onto the
    /// person's (Horn 1987). `None` when an anchor is missing or not finite,
    /// or all are in one place.
    #[must_use]
    pub fn pose(&self, landmarks: &[Landmark], width: usize, height: usize) -> Option<AvatarPose> {
        let mut from = [Vec3::ZERO; ANCHORS.len()];
        let mut to = from;
        for (i, &(point, landmark)) in ANCHORS.iter().enumerate() {
            from[i] = self.model.at_rest(point);
            to[i] = camera(landmarks.get(landmark)?, width, height);
        }
        let n = ANCHORS.len() as f32;
        let (a, b) = (from.iter().sum::<Vec3>() / n, to.iter().sum::<Vec3>() / n);
        if !b.is_finite() {
            return None;
        }
        let pairs = || from.iter().zip(&to).map(|(p, q)| (*p - a, *q - b));
        let rotation = rotation_between(pairs())?;
        let scale = pairs().map(|(p, q)| q.dot(rotation * p)).sum::<f32>()
            / pairs().map(|(p, _)| p.length_squared()).sum::<f32>();
        if !(scale.is_finite() && scale > 0.0) {
            return None;
        }
        let left_over = pairs()
            .map(|(p, q)| (q - scale * (rotation * p)).length_squared())
            .sum::<f32>()
            / n;
        let origin = b - scale * (rotation * a);
        Some(AvatarPose {
            rotation,
            scale,
            origin: [origin.x, -origin.y],
            // The first two anchors are the outer eye corners.
            error: left_over.sqrt() / to[0].distance(to[1]),
        })
    }

    /// The reality check: the same distances on the person and on the head.
    /// `None` when a landmark is missing or the eye corners coincide.
    #[must_use]
    pub fn check(
        &self,
        landmarks: &[Landmark],
        width: usize,
        height: usize,
    ) -> Option<[Measure; MEASURES.len()]> {
        let person = |pair: [usize; 2]| {
            let [p, q] = pair.map(|i| landmarks.get(i).map(|l| camera(l, width, height)));
            Some(p?.distance(q?))
        };
        let head = |pair: [usize; 2]| {
            let [p, q] = pair.map(|i| self.now[usize::from(self.model.points[i])]);
            p.distance(q)
        };
        let unit = (person(EYE_CORNERS.1)?, head(EYE_CORNERS.0));
        if !(unit.0 > 0.0 && unit.0.is_finite() && unit.1 > 0.0) {
            return None;
        }
        let mut out = MEASURES.map(|(name, _)| Measure {
            name,
            person: 0.0,
            head: 0.0,
        });
        for (m, (_, pairs)) in out.iter_mut().zip(MEASURES) {
            let n = pairs.len() as f32;
            for &(points, marks) in pairs {
                m.person += person(marks)? / unit.0 / n;
                m.head += head(points) / unit.1 / n;
            }
        }
        Some(out)
    }

    /// The turned vertices in canvas pixels (y **up**, so negative below the
    /// top edge; z towards the viewer) and their normals.
    #[must_use]
    pub fn place(&self, rotation: Quat, to: Placement) -> (Vec<Vec3>, Vec<Vec3>) {
        // A reflection turns triangles inside out; the normals turn back.
        let side = if to.mirror { -1.0 } else { 1.0 };
        let flip = Vec3::new(side, 1.0, 1.0);
        let turned: Vec<Vec3> = self.now.iter().map(|&v| flip * (rotation * v)).collect();
        let mut normals = vec![Vec3::ZERO; turned.len()];
        for t in self.model.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(usize::from);
            // Twice the triangle's area along its normal: large ones count more.
            let n = (turned[b] - turned[a]).cross(turned[c] - turned[a]) * side;
            for v in [a, b, c] {
                normals[usize::from(self.model.twins[v])] += n;
            }
        }
        for v in 0..normals.len() {
            // A twin comes before its copies, so it is already normalised.
            normals[v] = match usize::from(self.model.twins[v]) {
                first if first < v => normals[first],
                _ => normals[v].normalize_or(Vec3::Z),
            };
        }
        let origin = Vec3::new(to.origin[0], -to.origin[1], 0.0);
        let placed = turned.iter().map(|&v| origin + v * to.scale).collect();
        (placed, normals)
    }
}

/// A landmark in frame pixels with y up and z towards the camera. MediaPipe
/// gives z on the scale of x, growing away from the camera.
pub(crate) fn camera(l: &Landmark, width: usize, height: usize) -> Vec3 {
    let (w, h) = (width as f32, height as f32);
    Vec3::new(l.x * w, -l.y * h, -l.z * w)
}

/// The rotation that best turns each `p` towards its `q` (both centred): the
/// dominant eigenvector of Horn's 4 × 4 matrix.
fn rotation_between(pairs: impl Iterator<Item = (Vec3, Vec3)>) -> Option<Quat> {
    // Columns of `s`: how much of each p axis goes along q.
    let s = pairs.fold(Mat3::ZERO, |s, (p, q)| {
        s + Mat3::from_cols(q * p.x, q * p.y, q * p.z)
    });
    let ([xx, xy, xz], [yx, yy, yz], [zx, zy, zz]) = (
        s.x_axis.to_array(),
        s.y_axis.to_array(),
        s.z_axis.to_array(),
    );
    let mut m = [
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, yy - xx - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, zz - xx - yy],
    ];
    // Lift every eigenvalue above zero, so the largest one also dominates.
    let lift = m
        .iter()
        .map(|r| r.iter().map(|v| v.abs()).sum::<f32>())
        .fold(0.0, f32::max);
    if !(lift.is_finite() && lift > 0.0) {
        return None;
    }
    for (i, row) in m.iter_mut().enumerate() {
        row[i] += lift;
        for v in row {
            *v /= lift;
        }
    }
    // Squaring the matrix 12 times is 4096 steps of power iteration.
    for _ in 0..12 {
        let mut square = [[0f32; 4]; 4];
        for (i, row) in square.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (0..4).map(|k| m[i][k] * m[k][j]).sum();
            }
        }
        let largest = square.iter().flatten().fold(0f32, |a, v| a.max(v.abs()));
        m = square.map(|r| r.map(|v| v / largest));
    }
    // Every column now points along the eigenvector; take the longest.
    (0..4)
        .map(|j| Quat::from_xyzw(m[1][j], m[2][j], m[3][j], m[0][j]))
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .map(Quat::normalize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_face_landmarker::config::BLENDSHAPE_NAMES;

    const FILE: &[u8] = include_bytes!("../web/avatar/ict-light.mfa");

    fn names() -> Vec<String> {
        BLENDSHAPE_NAMES.iter().map(ToString::to_string).collect()
    }

    fn avatar() -> Avatar {
        Avatar::new(FILE, &names()).expect("the shipped head")
    }

    fn scores(set: &[(&str, f32)]) -> Vec<f32> {
        let mut s = vec![0.0; 52];
        for &(name, v) in set {
            s[names().iter().position(|n| n == name).expect(name)] = v;
        }
        s
    }

    /// The landmarks a camera would see of the head as it is, turned by
    /// `rotation`: only those the avatar reads, in a `W × H` frame.
    const W: usize = 640;
    const H: usize = 480;
    fn seen(a: &Avatar, rotation: Quat, scale: f32, origin: [f32; 2]) -> Vec<Landmark> {
        let mut out = vec![Landmark::default(); 478];
        let measured = MEASURES.iter().flat_map(|m| m.1).chain([&EYE_CORNERS]);
        let pairs = measured.flat_map(|(p, l)| [(p[0], l[0]), (p[1], l[1])]);
        for (point, mark) in pairs.chain(ANCHORS) {
            let v = rotation * a.vertices()[usize::from(a.model.points[point])] * scale;
            out[mark] = Landmark {
                x: (origin[0] + v.x) / W as f32,
                y: (origin[1] - v.y) / H as f32,
                z: -v.z / W as f32,
            };
        }
        out
    }

    #[test]
    fn every_channel_but_neutral_drives_a_shape() {
        let a = avatar();
        let undriven: Vec<_> = (0..52).filter(|&c| a.shape_of[c].is_none()).collect();
        assert_eq!(undriven, [0], "only _neutral");
        assert!(a.gaze.iter().flatten().all(Option::is_some));
    }

    #[test]
    fn a_shape_moves_its_own_side() {
        let mut a = avatar();
        // The subject's left is +x.
        for (name, side) in [
            ("mouthSmileLeft", 1.0),
            ("mouthSmileRight", -1.0),
            ("eyeBlinkLeft", 1.0),
            ("browDownRight", -1.0),
        ] {
            a.set_scores(&scores(&[(name, 1.0)]));
            let (mut near, mut far) = (0.0, 0.0);
            for (now, rest) in a.now.iter().zip(&a.model.rest) {
                let moved = now.distance(*rest);
                if rest.x * side > 0.0 {
                    near += moved;
                } else {
                    far += moved;
                }
            }
            assert!(near > 100.0 && near > 5.0 * far, "{name}: {near} {far}");
        }
        a.set_scores(&scores(&[("jawOpen", f32::NAN)]));
        assert_eq!(a.now, a.model.rest, "a score that is not a number is none");
    }

    #[test]
    fn the_eyes_turn_where_the_scores_look() {
        let mut a = avatar();
        let looks = |a: &Avatar, eye: usize| {
            let p = |k| {
                a.parts()
                    .iter()
                    .find(|p| p.kind == k && p.eye == Some(eye))
                    .unwrap()
            };
            let v = &a.vertices()[p(PartKind::Pupil).vertices.clone()];
            (v.iter().sum::<Vec3>() / v.len() as f32 - a.model.eyes[eye]).normalize()
        };
        let rest = [looks(&a, 0), looks(&a, 1)];
        assert!(rest.iter().all(|d| d.z > 0.9), "straight ahead: {rest:?}");
        // Both eyes to the subject's left: out for the left eye, in for the right.
        a.set_scores(&scores(&[("eyeLookOutLeft", 1.0), ("eyeLookInRight", 1.0)]));
        for (eye, rest) in rest.iter().enumerate() {
            let turned = looks(&a, eye).x.asin() - rest.x.asin();
            assert!((turned.to_degrees() - 30.0).abs() < 2.0, "{turned}");
        }
        a.set_scores(&scores(&[("eyeLookUpLeft", 1.0)]));
        assert!(looks(&a, 0).y > rest[0].y + 0.3);
        assert_eq!(looks(&a, 1), rest[1], "the other eye stays");
    }

    /// The kind of the front-most triangle at `(x, y)`, seen from the front.
    fn front_at(a: &Avatar, x: f32, y: f32) -> PartKind {
        let hit = |p: &Part| {
            let tris = a.indices()[p.indices.clone()].as_chunks::<3>().0;
            tris.iter()
                .filter_map(|t| {
                    let corners = t.map(|i| a.vertices()[usize::from(i)] - Vec3::new(x, y, 0.0));
                    let flat = corners.map(Vec3::truncate);
                    // Each corner's share of the point.
                    let share = [1, 2, 0].map(|i| flat[i].perp_dot(flat[(i + 1) % 3]));
                    let area: f32 = share.iter().sum();
                    let inside = area != 0.0 && share.iter().all(|s| s / area >= 0.0);
                    let depth = |(s, c): (&f32, Vec3)| s * c.z / area;
                    inside.then(|| share.iter().zip(corners).map(depth).sum::<f32>())
                })
                .fold(f32::MIN, f32::max)
        };
        let nearest = a.parts().iter().max_by(|p, q| hit(p).total_cmp(&hit(q)));
        nearest.expect("parts").kind
    }

    #[test]
    fn an_open_eye_shows_pupil_iris_and_white_and_a_closed_one_skin() {
        let mut a = avatar();
        for eye in 0..2 {
            let c = a.model.eyes[eye];
            assert_eq!(front_at(&a, c.x, c.y), PartKind::Pupil);
            assert_eq!(front_at(&a, c.x + 0.5, c.y), PartKind::Iris);
            assert_eq!(front_at(&a, c.x - 0.5, c.y), PartKind::Iris);
            assert_eq!(front_at(&a, c.x + 0.8, c.y), PartKind::Sclera);
            assert_eq!(front_at(&a, c.x - 0.8, c.y), PartKind::Sclera);
        }
        a.set_scores(&scores(&[("eyeBlinkLeft", 1.0)]));
        let [left, right] = a.model.eyes;
        assert_eq!(front_at(&a, left.x, left.y), PartKind::Skin);
        assert_eq!(front_at(&a, right.x, right.y), PartKind::Pupil);
    }

    #[test]
    fn the_pose_is_found_again_and_reads_in_degrees() {
        let a = avatar();
        for (yaw, pitch, roll) in [
            (0.0, 0.0, 0.0),
            (35.0, 0.0, 0.0),
            (-50.0, 20.0, 0.0),
            (0.0, -25.0, 0.0),
            (0.0, 0.0, 30.0),
            (170.0, 0.0, 0.0),
        ] {
            let r = Quat::from_rotation_z(-f32::to_radians(roll))
                * Quat::from_rotation_y(f32::to_radians(yaw))
                * Quat::from_rotation_x(-f32::to_radians(pitch));
            let p = a.pose(&seen(&a, r, 9.0, [300.0, 200.0]), W, H).unwrap();
            assert!(p.rotation.angle_between(r) < 2e-3, "{yaw} {pitch} {roll}");
            assert!((p.scale - 9.0).abs() < 1e-2 && p.error < 1e-3, "{p:?}");
            assert!((p.origin[0] - 300.0).abs() < 0.1 && (p.origin[1] - 200.0).abs() < 0.1);
            if yaw.abs() < 90.0 {
                let d = p.degrees();
                assert!(
                    (d[0] - yaw).abs() < 0.2 && (d[1] - pitch).abs() < 0.2,
                    "{d:?}"
                );
                assert!((d[2] - roll).abs() < 0.2, "{d:?}");
            }
        }
        // A wrong face shape shows as error; no face gives no pose.
        let mut bent = seen(&a, Quat::IDENTITY, 9.0, [300.0, 200.0]);
        bent[4].x += 0.05;
        assert!(a.pose(&bent, W, H).unwrap().error > 0.05);
        assert!(a.pose(&[Landmark::default(); 478], W, H).is_none());
        assert!(a.pose(&bent[..100], W, H).is_none());
        bent[33].x = f32::NAN;
        assert!(a.pose(&bent, W, H).is_none());
    }

    #[test]
    fn the_check_agrees_on_a_true_copy_and_catches_a_frozen_head() {
        let mut a = avatar();
        a.set_scores(&scores(&[("jawOpen", 0.7), ("eyeBlinkRight", 1.0)]));
        let turned = Quat::from_rotation_y(0.4);
        let person = seen(&a, turned, 9.0, [300.0, 200.0]);
        for m in a.check(&person, W, H).unwrap() {
            assert!((m.person - m.head).abs() < 1e-3, "{m:?}");
        }
        a.set_scores(&[0.0; 52]);
        let [mouth, _, left, right] = a.check(&person, W, H).unwrap();
        assert!(mouth.person > mouth.head + 0.1, "{mouth:?}");
        assert!(right.person < right.head - 0.04, "{right:?}");
        assert!((left.person - left.head).abs() < 1e-2, "{left:?}");
        assert!(a.check(&person[..100], W, H).is_none());
    }

    #[test]
    fn mirroring_reflects_the_picture_and_keeps_normals_outward() {
        let mut a = avatar();
        a.set_scores(&scores(&[("mouthSmileLeft", 1.0)]));
        let r = Quat::from_rotation_y(0.5);
        let at = |mirror| {
            a.place(
                r,
                Placement {
                    scale: 10.0,
                    origin: [100.0, 50.0],
                    mirror,
                },
            )
        };
        let ((plain, n), (mirrored, m)) = (at(false), at(true));
        let mut faces_us = 0;
        for i in 0..plain.len() {
            let want = Vec3::new(200.0 - plain[i].x, plain[i].y, plain[i].z);
            assert!(mirrored[i].distance(want) < 1e-2);
            assert!((m[i] - n[i] * Vec3::new(-1.0, 1.0, 1.0)).length() < 1e-2);
        }
        // Lips, brows and skin meet without a seam.
        let twins = a.model.twins.iter().map(|&t| usize::from(t)).enumerate();
        let shared: Vec<_> = twins.filter(|&(v, first)| first < v).collect();
        assert!(shared.len() > 100, "{}", shared.len());
        for (v, first) in shared {
            assert!(plain[v] == plain[first] && n[v] == n[first], "{v} {first}");
        }
        // The front-most skin is the nose; its normals point at the viewer.
        let skin = a.parts()[0].vertices.end;
        let front = plain[..skin].iter().map(|v| v.z).fold(0.0, f32::max);
        for (v, n) in plain.iter().zip(&n).take(skin) {
            if v.z > front - 3.0 {
                assert!(n.z > 0.0, "{v} {n}");
                faces_us += 1;
            }
        }
        assert!(faces_us > 5, "{faces_us}");
    }

    #[test]
    fn a_damaged_file_is_refused() {
        let why = |b: &[u8]| Avatar::new(b, &names()).unwrap_err().0;
        assert_eq!(why(b"GLTF"), "not an MFA1 file");
        for n in [0, 3, 15, 40, 1000, FILE.len() - 1] {
            assert_eq!(why(&FILE[..n]), "it ends early", "{n} bytes");
        }
        let mut long = FILE.to_vec();
        long.push(0);
        assert_eq!(why(&long), "bytes are left over");
        let mut wild = FILE.to_vec();
        wild[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Avatar::new(&wild, &names()).is_err());
        let few = Avatar::new(FILE, &names()[..20]).unwrap_err().0;
        assert!(few.starts_with("no channel drives the shape"), "{few}");
    }
}
