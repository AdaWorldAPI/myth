//! A scripted `FaceLandmarkerResult` (no models): one face on a 640 × 480
//! frame with known landmark, box and ROI positions.

#![allow(dead_code)]

#[cfg(target_arch = "wasm32")]
pub mod browser;

use std::sync::Arc;

use myth_face_landmarker::config::BLENDSHAPE_NAMES;
use myth_face_landmarker::{
    Blendshapes, Detection, ExecutionPolicy, Face, FaceLandmarkerResult, FrameTimings, Landmark,
    NormRect, RoiSource,
};

pub const FRAME_W: usize = 640;
pub const FRAME_H: usize = 480;
pub const ROI_ROTATION: f32 = 0.2;
pub const PRESENCE: f32 = 0.987;

/// Score of channel `i`: `i / 51`, so channel 0 is 0 and channel 51 is 1.
pub fn score(i: usize) -> f32 {
    i as f32 / 51.0
}

/// 468 mesh points on a golden-angle spiral filling an ellipse around the
/// frame centre, plus two 5-point irises (468–472 at image-left, the
/// subject's right; 473–477 at image-right, the subject's left).
pub fn landmarks() -> Vec<Landmark> {
    let mut l: Vec<Landmark> = (0..468)
        .map(|i| {
            let r = ((i as f32 + 0.5) / 468.0).sqrt();
            let t = i as f32 * 2.399_963;
            Landmark {
                x: 0.5 + 0.16 * r * t.cos(),
                y: 0.52 + 0.22 * r * t.sin(),
                z: 0.0,
            }
        })
        .collect();
    // Centre 468 then 469–472; centre 473 then 474–477.
    for cx in [0.42f32, 0.58] {
        let cy = 0.44;
        l.push(Landmark {
            x: cx,
            y: cy,
            z: 0.0,
        });
        for k in 0..4 {
            let a = k as f32 * std::f32::consts::FRAC_PI_2;
            l.push(Landmark {
                x: cx + 0.02 * a.cos(),
                y: cy + 0.027 * a.sin(),
                z: 0.0,
            });
        }
    }
    assert_eq!(l.len(), 478);
    l
}

pub fn names() -> Arc<[String]> {
    BLENDSHAPE_NAMES.iter().map(|&s| s.to_owned()).collect()
}

pub fn detection() -> Detection {
    Detection {
        score: 0.93,
        xmin: 0.3,
        ymin: 0.25,
        width: 0.4,
        height: 0.5,
        keypoints: vec![
            (0.42, 0.44),
            (0.58, 0.44),
            (0.5, 0.55),
            (0.5, 0.65),
            (0.3, 0.45),
            (0.7, 0.45),
        ],
    }
}

pub fn roi() -> NormRect {
    NormRect {
        x_center: 0.5,
        y_center: 0.5,
        width: 0.6,
        height: 0.8,
        rotation: ROI_ROTATION,
    }
}

pub fn face() -> Face {
    Face {
        landmarks: landmarks(),
        unsmoothed_landmarks: None,
        presence: PRESENCE,
        tongue_out: Some(0.0123),
        roi: roi(),
        roi_source: RoiSource::Detection,
        detection: Some(detection()),
        blendshapes: Some(Blendshapes::new(names(), (0..52).map(score).collect())),
    }
}

pub fn timings() -> FrameTimings {
    let mut t = FrameTimings::new(ExecutionPolicy::Oracle);
    t.preprocess_ns = 1_000;
    t.detection_ns = 2_000;
    t.landmarks_ns = 3_000;
    t.blendshapes_ns = 4_000;
    t.total_ns = 10_000;
    t
}

/// IMAGE mode: the detector ran and produced the ROI.
pub fn detected() -> FaceLandmarkerResult {
    FaceLandmarkerResult {
        timestamp: None,
        image_width: FRAME_W,
        image_height: FRAME_H,
        faces: vec![face()],
        detector_ran: true,
        timings: timings(),
    }
}

/// A tracked stream frame: no detector, ROI from the previous landmarks.
pub fn tracked() -> FaceLandmarkerResult {
    let mut r = detected();
    r.detector_ran = false;
    r.timestamp = Some(myth_face_landmarker::Timestamp(33_333_333));
    r.faces[0].roi_source = RoiSource::Tracking;
    r.faces[0].detection = None;
    r
}

/// No face passed the presence gate.
pub fn lost() -> FaceLandmarkerResult {
    let mut r = detected();
    r.faces.clear();
    r
}
