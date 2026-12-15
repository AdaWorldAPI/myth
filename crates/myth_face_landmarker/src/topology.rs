//! Face mesh topology as data: contour edge lists and iris index groups.
//!
//! # Left and right
//!
//! MediaPipe names sides inconsistently (spec §9). This module follows
//! `face_landmarks_connections.h` (CONN:36-96), which uses the **subject's**
//! (anatomical) view: [`SubjectSide::Left`] is the person's own left eye,
//! the 263…362 ring with iris 473–477. In an un-mirrored frontal image the
//! subject's left appears on the **image right** ([`SubjectSide::image_side`]).
//! The face detector's keypoints 0/1 and the tracking-ROI landmarks 33/263
//! are named from the observer's view instead; the composition uses them only
//! as indices. Nothing here or in the pipeline mirrors anything: mirroring a
//! selfie view for display is the consumer's job.
//!
//! The per-feature lists are CONN's verbatim. Their concatenation
//! ([`contours`]) deliberately differs from CONN's `kFaceLandmarksConnectors`
//! (CONN:106-128), which has two defective edges (`{415, 30}` where the lips
//! have `{415, 308}`, `{173, 13}` where the eye has `{173, 133}`) and 8
//! value-initialised `{0, 0}` edges.

/// An undirected edge between two landmark indices.
pub type Edge = (u16, u16);

/// Landmarks 0–467 are the face mesh (T2FL:45-49).
pub const MESH_LANDMARKS: usize = 468;
/// Mesh plus the two 5-point iris groups (T2FL:45-49).
pub const MESH_WITH_IRIS_LANDMARKS: usize = 478;

/// A side of the face, named from the subject's own point of view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubjectSide {
    Left,
    Right,
}

/// A side of the image as displayed without mirroring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageSide {
    Left,
    Right,
}

impl SubjectSide {
    /// Where this side appears in an un-mirrored, upright, frontal image:
    /// the subject's left is on the image right.
    #[must_use]
    pub const fn image_side(self) -> ImageSide {
        match self {
            Self::Left => ImageSide::Right,
            Self::Right => ImageSide::Left,
        }
    }
}

/// One iris: its centre landmark and its 4 contour points in CONN order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Iris {
    pub center: u16,
    pub contour: [u16; 4],
}

/// Subject's left iris: centre 473, contour 474–477 (CONN:64-65; centre per
/// T2FL:148-176 grouping 473–477).
pub const LEFT_IRIS: Iris = Iris {
    center: 473,
    contour: [474, 475, 476, 477],
};
/// Subject's right iris: centre 468, contour 469–472 (CONN:95-96, T2FL:148-176).
pub const RIGHT_IRIS: Iris = Iris {
    center: 468,
    contour: [469, 470, 471, 472],
};

/// `kFaceLandmarksLips` (CONN:27-34): outer then inner lip, 40 edges.
#[rustfmt::skip]
pub const LIPS: [Edge; 40] = [
    (61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314), (314, 405), (405, 321),
    (321, 375), (375, 291), (61, 185), (185, 40), (40, 39), (39, 37), (37, 0), (0, 267),
    (267, 269), (269, 270), (270, 409), (409, 291), (78, 95), (95, 88), (88, 178), (178, 87),
    (87, 14), (14, 317), (317, 402), (402, 318), (318, 324), (324, 308), (78, 191), (191, 80),
    (80, 81), (81, 82), (82, 13), (13, 312), (312, 311), (311, 310), (310, 415), (415, 308),
];

/// `kFaceLandmarksLeftEye` (CONN:36-52): the subject's left eye, ring 263…362.
#[rustfmt::skip]
pub const LEFT_EYE: [Edge; 16] = [
    (263, 249), (249, 390), (390, 373), (373, 374), (374, 380), (380, 381), (381, 382), (382, 362),
    (263, 466), (466, 388), (388, 387), (387, 386), (386, 385), (385, 384), (384, 398), (398, 362),
];

/// `kFaceLandmarksLeftEyeBrow` (CONN:54-62): the subject's left brow.
#[rustfmt::skip]
pub const LEFT_EYEBROW: [Edge; 8] = [
    (276, 283), (283, 282), (282, 295), (295, 285), (300, 293), (293, 334), (334, 296), (296, 336),
];

/// `kFaceLandmarksLeftIris` (CONN:64-65): the subject's left iris contour.
#[rustfmt::skip]
pub const LEFT_IRIS_EDGES: [Edge; 4] = [(474, 475), (475, 476), (476, 477), (477, 474)];

/// `kFaceLandmarksRightEye` (CONN:67-83): the subject's right eye, ring 33…133.
#[rustfmt::skip]
pub const RIGHT_EYE: [Edge; 16] = [
    (33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154), (154, 155), (155, 133),
    (33, 246), (246, 161), (161, 160), (160, 159), (159, 158), (158, 157), (157, 173), (173, 133),
];

/// `kFaceLandmarksRightEyeBrow` (CONN:85-93): the subject's right brow.
#[rustfmt::skip]
pub const RIGHT_EYEBROW: [Edge; 8] = [
    (46, 53), (53, 52), (52, 65), (65, 55), (70, 63), (63, 105), (105, 66), (66, 107),
];

/// `kFaceLandmarksRightIris` (CONN:95-96): the subject's right iris contour.
#[rustfmt::skip]
pub const RIGHT_IRIS_EDGES: [Edge; 4] = [(469, 470), (470, 471), (471, 472), (472, 469)];

/// `kFaceLandmarksFaceOval` (CONN:98-104), 36 edges.
#[rustfmt::skip]
pub const FACE_OVAL: [Edge; 36] = [
    (10, 338), (338, 297), (297, 332), (332, 284), (284, 251), (251, 389), (389, 356), (356, 454),
    (454, 323), (323, 361), (361, 288), (288, 397), (397, 365), (365, 379), (379, 378), (378, 400),
    (400, 377), (377, 152), (152, 148), (148, 176), (176, 149), (149, 150), (150, 136), (136, 172),
    (172, 58), (58, 132), (132, 93), (93, 234), (234, 127), (127, 162), (162, 21), (21, 54),
    (54, 103), (103, 67), (67, 109), (109, 10),
];

/// The eye contour of `side`.
#[must_use]
pub const fn eye(side: SubjectSide) -> &'static [Edge] {
    match side {
        SubjectSide::Left => &LEFT_EYE,
        SubjectSide::Right => &RIGHT_EYE,
    }
}

/// The eyebrow contour of `side`.
#[must_use]
pub const fn eyebrow(side: SubjectSide) -> &'static [Edge] {
    match side {
        SubjectSide::Left => &LEFT_EYEBROW,
        SubjectSide::Right => &RIGHT_EYEBROW,
    }
}

/// The iris of `side`.
#[must_use]
pub const fn iris(side: SubjectSide) -> Iris {
    match side {
        SubjectSide::Left => LEFT_IRIS,
        SubjectSide::Right => RIGHT_IRIS,
    }
}

/// The iris contour edges of `side`.
#[must_use]
pub const fn iris_edges(side: SubjectSide) -> &'static [Edge] {
    match side {
        SubjectSide::Left => &LEFT_IRIS_EDGES,
        SubjectSide::Right => &RIGHT_IRIS_EDGES,
    }
}

/// Lips + left eye + left brow + right eye + right brow + oval, in CONN's
/// order (the 124 edges `kFaceLandmarksConnectors` meant to hold, corrected).
#[must_use]
pub fn contours() -> Vec<Edge> {
    [
        &LIPS[..],
        &LEFT_EYE,
        &LEFT_EYEBROW,
        &RIGHT_EYE,
        &RIGHT_EYEBROW,
        &FACE_OVAL,
    ]
    .concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(edges: &[Edge]) -> String {
        let s = edges
            .iter()
            .map(|(a, b)| format!("{a},{b}"))
            .collect::<Vec<_>>()
            .join(";");
        crate::identity::hex(&<sha2::Sha256 as sha2::Digest>::digest(s.as_bytes()))
    }

    #[test]
    fn edge_lists_match_the_spec_counts_and_digests() {
        // Spec §7.2: sha256 over "a,b;a,b;…" in CONN source order.
        for (name, edges, n, digest) in [
            (
                "lips",
                &LIPS[..],
                40,
                "c55906a3aea7e130cee3c582d13edfff000ebae97548296eab3efd9db922e242",
            ),
            (
                "left eye",
                &LEFT_EYE,
                16,
                "f423c96c342674a270bbe9547a9cd72150b527c8158a0edc0832e2912507136b",
            ),
            (
                "left brow",
                &LEFT_EYEBROW,
                8,
                "8ef4d57d46bc19fc43dbd06238e407668ead45eeebf52fc3d93d847ea1ce2560",
            ),
            (
                "left iris",
                &LEFT_IRIS_EDGES,
                4,
                "510fd07645c75418aa8253f3816c63c96964e42859addca5c2135d44d1c0fc73",
            ),
            (
                "right eye",
                &RIGHT_EYE,
                16,
                "b5ce4adccf3b6800f388453206ad2f6fa7ce5b26cbc16f097f57f8883994bae3",
            ),
            (
                "right brow",
                &RIGHT_EYEBROW,
                8,
                "62a8534d80d127972e8508eb7b8b9b083e297094403c22076ab71b6700b322e9",
            ),
            (
                "right iris",
                &RIGHT_IRIS_EDGES,
                4,
                "65ca99ac9b59a934620ad80fd337d16d3f95873763f9b7997ae29432b086b07c",
            ),
            (
                "oval",
                &FACE_OVAL,
                36,
                "eb11ce7d5f90f878d59617b0993da1af73b8f95a80d6d924ee65c2a9b18abbb9",
            ),
        ] {
            assert_eq!(edges.len(), n, "{name}");
            assert_eq!(sha(edges), digest, "{name}");
        }
    }

    #[test]
    fn contours_are_the_corrected_connectors() {
        let c = contours();
        assert_eq!(c.len(), 124);
        assert!(!c.contains(&(415, 30)) && !c.contains(&(173, 13)) && !c.contains(&(0, 0)));
        assert_eq!(c[39], (415, 308));
        assert_eq!(c[79], (173, 133));
        // CONN's 124 initialised entries differ from ours exactly at 39 and 79
        // (spec sha 8e3759c0… is over that defective list).
        let mut defective = c.clone();
        defective[39] = (415, 30);
        defective[79] = (173, 13);
        assert_eq!(
            sha(&defective),
            "8e3759c04b43b47073d0ad73214d44a827a6b9d527ba280bf0ce2e46ba9df48c"
        );
        assert!(
            c.iter()
                .all(|&(a, b)| usize::from(a.max(b)) < MESH_LANDMARKS)
        );
    }

    #[test]
    fn sides_and_irises_follow_the_subject_view() {
        assert_eq!(SubjectSide::Left.image_side(), ImageSide::Right);
        assert_eq!(SubjectSide::Right.image_side(), ImageSide::Left);
        // The subject's left eye ring starts at 263 and holds iris 473–477;
        // the right eye ring starts at 33 with iris 468–472.
        assert_eq!(eye(SubjectSide::Left)[0].0, 263);
        assert_eq!(eye(SubjectSide::Right)[0].0, 33);
        assert_eq!(iris(SubjectSide::Left).center, 473);
        assert_eq!(iris(SubjectSide::Right).center, 468);
        for side in [SubjectSide::Left, SubjectSide::Right] {
            let i = iris(side);
            let ring: Vec<u16> = iris_edges(side).iter().map(|e| e.0).collect();
            assert_eq!(ring, i.contour.to_vec());
            assert_eq!(eyebrow(side).len(), 8);
        }
        assert_eq!(
            usize::from(LEFT_IRIS.contour[3]) + 1,
            MESH_WITH_IRIS_LANDMARKS
        );
    }
}
