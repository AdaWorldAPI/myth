/// A muscle that contracts as hard as it can.
pub const FULL: i32 = 255;

/// One behaviour of `myth/face`, by the field names of the class.
#[derive(Clone, Copy, Debug)]
pub struct Behaviour {
    /// DO: the right half of the class id, `0xF800..=0xFFFF`. It is never used
    /// for anything else again; a changed behaviour takes a new number.
    pub arm: u16,
    pub name: &'static str,
    /// The muscle whose strength scales the movement. It fires from strength 1.
    pub muscle: &'static str,
    /// Skin field and its movement in micrometres at [`FULL`] strength.
    pub moves: &'static [(&'static str, i32)],
    pub source: &'static str,
}

/// Every registered behaviour.
pub const BEHAVIOURS: &[Behaviour] = &[
    Behaviour {
        arm: 0xF800,
        name: "raise_brow",
        muscle: "frontalis",
        moves: &[("forehead_lower_up", 6_700), ("forehead_upper_up", -1_430)],
        source: "Two directions: Cotofana 2020, PMID 32332530, read as abstract only; not in \
                 everyone: Kwon 2023, doi:10.3349/ymj.2022.0605. Sizes: ICT-FaceKit model, \
                 not measured on people.",
    },
    Behaviour {
        arm: 0xF801,
        name: "smile",
        muscle: "zygomaticus_major",
        moves: &[
            ("mouth_corner_out", 4_755),
            ("mouth_corner_up", 5_180),
            ("mouth_corner_front", -4_555),
            ("upper_lip_out", 570),
            ("upper_lip_up", 1_615),
            ("upper_lip_front", -870),
            ("nostril_out", 1_260),
            ("nostril_up", 170),
            ("nostril_front", 1_025),
            ("cheek_medial_up", 6_680),
            ("cheek_lateral_up", 5_200),
        ],
        source: "Mouth, lip, nostril: closed smile of 141 adults, mean of women and men, \
                 doi:10.1097/GOX.0000000000004762. Cheeks: smile with the eyes of 21 adults, \
                 Freytag 2022, PMID 33784397, read as abstract only.",
    },
];
