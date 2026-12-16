//! The result wire format: exact round trips, and refusal (never a panic)
//! of every malformed input.

mod common;

use std::sync::Arc;

use myth_face_landmarker::{FaceLandmarkerResult, Landmark};
use myth_face_overlay::wire::{WireError, decode, encode};

fn names() -> Arc<[String]> {
    common::names()
}

fn round_trip(r: &FaceLandmarkerResult) {
    let bytes = encode(r);
    assert_eq!(&decode(&bytes, &names()).unwrap(), r);
}

#[test]
fn results_round_trip_exactly() {
    round_trip(&common::detected());
    round_trip(&common::tracked());
    round_trip(&common::lost());

    // Smoothed landmarks with their unsmoothed originals, no tongue, no
    // blendshapes, a NaN and an infinity carried bit for bit.
    let mut r = common::tracked();
    let face = &mut r.faces[0];
    face.unsmoothed_landmarks = Some(
        face.landmarks
            .iter()
            .map(|l| Landmark {
                x: l.x + 0.01,
                ..*l
            })
            .collect(),
    );
    face.tongue_out = None;
    face.blendshapes = None;
    face.landmarks[3].z = f32::INFINITY;
    face.presence = -0.0;
    let bytes = encode(&r);
    let back = decode(&bytes, &names()).unwrap();
    assert_eq!(back.faces[0].landmarks[3].z, f32::INFINITY);
    assert!(back.faces[0].presence.is_sign_negative());
    assert_eq!(back, r);

    let mut nan = common::detected();
    nan.faces[0].landmarks[0].x = f32::NAN;
    let back = decode(&encode(&nan), &names()).unwrap();
    assert_eq!(back.faces[0].landmarks[0].x.to_bits(), f32::NAN.to_bits());

    // Two faces.
    let mut two = common::detected();
    two.faces.push(common::face());
    round_trip(&two);
}

#[test]
fn every_truncation_is_refused() {
    let bytes = encode(&common::detected());
    for n in 0..bytes.len() {
        assert!(
            decode(&bytes[..n], &names()).is_err(),
            "a {n}-byte prefix decoded"
        );
    }
}

#[test]
fn malformed_inputs_are_refused() {
    let bytes = encode(&common::detected());

    let mut bad = bytes.clone();
    bad[3] = 2;
    assert_eq!(decode(&bad, &names()), Err(WireError::BadMagic));

    let mut long = bytes.clone();
    long.push(0);
    assert_eq!(decode(&long, &names()), Err(WireError::Trailing(1)));

    // The lane label "oracle" sits right after the magic and its length.
    let mut lane = bytes.clone();
    lane[8..14].copy_from_slice(b"oracl3");
    assert!(matches!(decode(&lane, &names()), Err(WireError::Invalid(m)) if m.contains("lane")));

    let short_names: Arc<[String]> = names()[..51].to_vec().into();
    assert!(matches!(
        decode(&bytes, &short_names),
        Err(WireError::Invalid(m)) if m.contains("blendshape")
    ));

    // A huge count is refused before anything is allocated.
    let mut huge = MAGIC_AND_LANE.to_vec();
    huge.extend_from_slice(&[0; 40]); // timings
    huge.push(0); // no timestamp
    huge.extend_from_slice(&[0; 16]); // image size
    huge.push(1); // detector ran
    huge.extend_from_slice(&u32::MAX.to_le_bytes()); // face count
    assert_eq!(decode(&huge, &names()), Err(WireError::Truncated));
}

const MAGIC_AND_LANE: &[u8] = b"FLR\x01\x06\x00\x00\x00oracle";
