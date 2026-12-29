//! The readings of the face mirror as an a2ui surface.
//!
//! One class, `face` (concept `0x0A05`), one byte per field: how strongly an
//! expression shows, in percent. The page hands in the scores the landmarker
//! gave; they become a `NodeDelta`, and the a2ui client resolves and renders
//! it. The server renders the empty surface with the same code, so the page
//! and the server cannot disagree. A click travels as the ordinal of an
//! action, never as code.

use a2ui_core::{ActionInvoke, Frame, NodeDelta};
use a2ui_wasm::{ClientClass, ClientField, FieldviewClient, concept_of_key};

/// `face` in the shared codebook.
pub const FACE: u16 = 0x0A05;

/// The one face of the page: class `face`, no application, first of its kind.
const KEY: [u8; 16] = [0, 0, 0x05, 0x0A, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];

/// What is shown: the caption and the landmarker's channel. The position is
/// the address.
pub const FIELDS: [(&str, &str); 8] = [
    ("Left eye closed", "eyeBlinkLeft"),
    ("Right eye closed", "eyeBlinkRight"),
    ("Smile, left", "mouthSmileLeft"),
    ("Smile, right", "mouthSmileRight"),
    ("Mouth open", "jawOpen"),
    ("Lips pursed", "mouthPucker"),
    ("Brows raised", "browInnerUp"),
    ("Brows lowered", "browDownLeft"),
];

/// The actions; the index is the ordinal a click sends.
/// The second one is carried out by the page itself, see `web/own.js`.
const ACTIONS: [&str; 2] = ["Mirror on / off", "Learn my face"];

/// The surface over the face in front of the camera.
pub struct Surface(FieldviewClient);

impl Default for Surface {
    fn default() -> Self {
        let mut client = FieldviewClient::new();
        client.register_class(
            concept_of_key(&KEY),
            ClientClass {
                concept: "face".into(),
                title: "Your face, in percent".into(),
                fields: FIELDS
                    .iter()
                    .map(|&(label, channel)| ClientField::new(label, channel))
                    .collect(),
                actions: ACTIONS.map(Into::into).into(),
            },
        );
        Self(client)
    }
}

impl Surface {
    /// Take the scores (0 to 1, in the order of [`FIELDS`]) and render the
    /// surface. A score that is not a number was not measured: it is not sent,
    /// and its field keeps what it showed.
    ///
    /// # Errors
    /// The client refused the frame.
    pub fn show(&mut self, scores: &[f32]) -> Result<String, String> {
        let (mut mask, mut values) = (0u64, Vec::with_capacity(FIELDS.len()));
        for (position, s) in scores.iter().take(FIELDS.len()).enumerate() {
            if s.is_finite() {
                mask |= 1 << position;
                values.push((s.clamp(0.0, 1.0) * 100.0).round() as u8);
            }
        }
        let frame = Frame::NodeDelta(NodeDelta {
            key: KEY,
            mask_words: vec![mask],
            values,
        });
        self.0
            .apply_node_delta(&frame.to_le_bytes())
            .map_err(|e| e.to_string())
    }

    /// The frame a click sends.
    #[must_use]
    pub fn invoke(&self, ordinal: u32) -> Vec<u8> {
        self.0.invoke_action(KEY, ordinal, Vec::new())
    }
}

/// Carry out an action frame on the page's query string: the page has no other
/// state. `None` when it is not one of this page's actions.
#[must_use]
pub fn act(frame: &[u8], search: &str) -> Option<String> {
    let Ok(Frame::ActionInvoke(ActionInvoke {
        key: KEY,
        action_ordinal,
        ..
    })) = Frame::from_le_bytes(frame)
    else {
        return None;
    };
    let (name, other) = [("mirror", "0")][..].get(action_ordinal as usize)?;
    let pairs: Vec<&str> = search
        .trim_start_matches('?')
        .split('&')
        .filter(|p| !p.is_empty())
        .collect();
    let is_it = |p: &&str| p.split('=').next() == Some(name);
    let was_set = pairs.iter().any(|p| **p == format!("{name}={other}"));
    let mut next: Vec<String> = pairs
        .iter()
        .filter(|p| !is_it(p))
        .map(ToString::to_string)
        .collect();
    if !was_set {
        next.push(format!("{name}={other}"));
    }
    Some(format!("?{}", next.join("&")))
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use wasm_bindgen::prelude::*;

    /// The surface, for the page.
    #[wasm_bindgen]
    #[derive(Default)]
    pub struct Panel(super::Surface);

    #[wasm_bindgen]
    impl Panel {
        #[wasm_bindgen(constructor)]
        #[must_use]
        pub fn new() -> Self {
            Self::default()
        }

        /// The landmarker channels `show` wants, in order.
        #[must_use]
        pub fn channels() -> Vec<String> {
            super::FIELDS.iter().map(|f| f.1.to_owned()).collect()
        }

        /// The captions of the fields, in the same order.
        #[must_use]
        pub fn captions() -> Vec<String> {
            super::FIELDS.iter().map(|f| f.0.to_owned()).collect()
        }

        /// Render the surface with these scores.
        ///
        /// # Errors
        /// The frame was refused.
        pub fn show(&mut self, scores: &[f32]) -> Result<String, JsError> {
            self.0.show(scores).map_err(|e| JsError::new(&e))
        }

        /// The query string after the action with this ordinal.
        #[must_use]
        pub fn act(&self, ordinal: u32, search: &str) -> Option<String> {
            super::act(&self.0.invoke(ordinal), search)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_key_names_the_shared_face_class() {
        assert_eq!(concept_of_key(&KEY), FACE);
    }

    #[test]
    fn a_score_reaches_its_own_field_in_percent() {
        let mut s = Surface::default();
        let mut scores = [0.0; 8];
        scores[4] = 0.37;
        let html = s.show(&scores).unwrap();
        assert!(html.contains("Mouth open") && html.contains("37"), "{html}");
        assert_eq!(html.matches("37").count(), 1, "one field only: {html}");
    }

    #[test]
    fn what_was_not_measured_is_not_sent() {
        let mut s = Surface::default();
        let html = s.show(&[0.5, f32::NAN]).unwrap();
        assert!(html.contains("Left eye closed") && !html.contains("Right eye closed"));
        // Out of range is held, too many are ignored.
        let html = s.show(&[7.0; 30]).unwrap();
        assert!(html.contains("100") && !html.contains("700"));
    }

    #[test]
    fn a_click_is_an_address_and_switches_there_and_back() {
        let s = Surface::default();
        let start = "?models=/models&view=measure";
        let off = act(&s.invoke(0), start).unwrap();
        assert_eq!(off, "?models=/models&view=measure&mirror=0");
        assert_eq!(act(&s.invoke(0), &off).unwrap(), start);
        assert_eq!(act(&s.invoke(1), start), None, "the page does that one");
        assert_eq!(act(b"nonsense", start), None);
    }
}
