//! Blendshape V2 input gather and named output.

use std::sync::Arc;

use crate::landmarks::Landmark;

/// The Blendshape V2 input (FBG:122-148, L2T:37-93): the configured landmarks,
/// in order, as `[x·W, y·H]` pixel coordinates of the **full input frame**
/// (FLDG:634-636, IPC:81-84). No z, no centring or scaling.
///
/// `None` when an index is out of range.
#[must_use]
pub fn gather_pixels(
    landmarks: &[Landmark],
    indices: &[usize],
    width: usize,
    height: usize,
) -> Option<Vec<f32>> {
    let (w, h) = (width as f32, height as f32);
    let mut out = Vec::with_capacity(indices.len() * 2);
    for &i in indices {
        let l = landmarks.get(i)?;
        out.push(l.x * w);
        out.push(l.y * h);
    }
    Some(out)
}

/// The 52 Blendshape V2 scores with their configured names.
///
/// Scores are the model's output 0 unchanged (already probabilities: the
/// graph ends in LOGISTIC; FBG:162-178 applies no further activation).
/// `_neutral` (index 0) is documented as "ignore it" (FBG:195).
#[derive(Clone, Debug, PartialEq)]
pub struct Blendshapes {
    names: Arc<[String]>,
    scores: Vec<f32>,
}

impl Blendshapes {
    /// Pair `scores` with `names` (same length, checked by the caller's configuration).
    #[must_use]
    pub fn new(names: Arc<[String]>, scores: Vec<f32>) -> Self {
        debug_assert_eq!(names.len(), scores.len());
        Self { names, scores }
    }

    /// Scores in model order.
    #[must_use]
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    /// Names in model order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The score of the channel named `name` (MediaPipe's spelling, e.g. `jawOpen`).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<f32> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| self.scores[i])
    }

    /// `(name, score)` in model order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, f32)> {
        self.names
            .iter()
            .map(String::as_str)
            .zip(self.scores.iter().copied())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    use super::*;
    use crate::config::{BLENDSHAPE_LANDMARK_INDICES, BLENDSHAPE_NAMES, BlendshapesConfig};

    fn golden() -> serde_json::Value {
        let p = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/blendshape-v2-bridge/golden.json"
        );
        serde_json::from_slice(&std::fs::read(p).expect("golden.json")).expect("json")
    }

    #[test]
    fn default_indices_and_names_equal_the_golden_fixture_element_wise() {
        let g = golden();
        let idx: Vec<usize> = g["landmark_indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let names: Vec<&str> = g["output_names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let cfg = BlendshapesConfig::float16_v1();
        assert_eq!(idx.len(), 146);
        assert_eq!(names.len(), 52);
        assert_eq!(cfg.landmark_indices, idx);
        assert_eq!(BLENDSHAPE_LANDMARK_INDICES.to_vec(), idx);
        assert_eq!(cfg.output_names, names);
        assert_eq!(BLENDSHAPE_NAMES.to_vec(), names);
        assert_eq!(cfg.input.shape, vec![1, 146, 2]);
        assert_eq!(cfg.output.shape, vec![52]);
        // Spec §6: sha256 of the comma-joined lists.
        let join = |v: Vec<String>| v.join(",");
        let hex =
            |s: String| crate::identity::hex(&<sha2::Sha256 as sha2::Digest>::digest(s.as_bytes()));
        assert_eq!(
            hex(join(idx.iter().map(ToString::to_string).collect())),
            "d5f3b180375b4c6fe8b29aaf5f0043b58ef11db9195ecc2cb2265441ddc168a7"
        );
        assert_eq!(
            hex(join(names.iter().map(ToString::to_string).collect())),
            "65519adb57bd0de4a7427cde7ec38083d20d025af7871a879808a5817c323f46"
        );
    }

    #[test]
    fn gather_takes_x_w_and_y_h_in_index_order() {
        let mut l = vec![Landmark::default(); 478];
        l[0] = Landmark {
            x: 0.5,
            y: 0.25,
            z: 9.0,
        };
        l[477] = Landmark {
            x: 1.0,
            y: 0.5,
            z: 9.0,
        };
        let g = gather_pixels(&l, &BLENDSHAPE_LANDMARK_INDICES, 820, 1024).unwrap();
        assert_eq!(g.len(), 292);
        assert_eq!(&g[..2], &[410.0, 256.0]);
        assert_eq!(&g[290..], &[820.0, 512.0]);
        assert!(gather_pixels(&l[..468], &BLENDSHAPE_LANDMARK_INDICES, 1, 1).is_none());
    }

    #[test]
    fn scores_are_looked_up_by_name() {
        let names: Arc<[String]> = BLENDSHAPE_NAMES.iter().map(|&s| s.to_owned()).collect();
        let scores: Vec<f32> = (0..52).map(|i| i as f32 / 100.0).collect();
        let b = Blendshapes::new(names, scores);
        assert_eq!(b.get("jawOpen"), Some(0.25));
        assert_eq!(b.get("eyeBlinkLeft"), Some(0.09));
        assert_eq!(b.get("nope"), None);
        assert_eq!(b.iter().count(), 52);
    }
}
