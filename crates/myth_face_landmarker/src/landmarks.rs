//! FaceMesh V2 post-processing: tensor → crop-normalised landmarks →
//! image-normalised landmarks, presence, and the next-frame ROI.

use crate::config::{LandmarksConfig, RoiConfig};
use crate::detector::{rotation_from_points, transform_rect};
use crate::geometry::{NormRect, Padding, SubRectTransform};

/// One landmark. `x`, `y` are normalised to the image width/height (0..1
/// inside the frame); `z` is depth on the same scale as `x` (relative to the
/// image width), smaller is closer to the camera (T2LP:36-38).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Landmark {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Landmark {
    /// `(x · W, y · H)` in frame pixels.
    #[must_use]
    pub fn to_pixels(&self, width: usize, height: usize) -> (f32, f32) {
        (self.x * width as f32, self.y * height as f32)
    }
}

/// `TensorsToLandmarksCalculator` (T2L:145-194): interleaved
/// `num_landmarks × num_dimensions` model-input pixels → crop-normalised
/// landmarks (`x / W_in`, `y / H_in`, `z / W_in / normalize_z`). No flips.
#[must_use]
pub fn decode_landmarks(raw: &[f32], cfg: &LandmarksConfig) -> Vec<Landmark> {
    let (w, h) = (cfg.preprocess.width as f32, cfg.preprocess.height as f32);
    let d = cfg.num_dimensions;
    raw.chunks_exact(d)
        .take(cfg.num_landmarks)
        .map(|p| Landmark {
            x: p[0] / w,
            y: if d > 1 { p[1] / h } else { 0.0 },
            z: if d > 2 {
                p[2] / w / cfg.normalize_z
            } else {
                0.0
            },
        })
        .collect()
}

/// `LandmarkLetterboxRemovalCalculator` (LLR:123-130):
/// `x' = (x − l)/(1 − l − r)`, `y' = (y − t)/(1 − t − b)`, `z' = z/(1 − l − r)`.
/// With the stretched FaceMesh crop the padding is zero and this is the identity.
#[must_use]
pub fn remove_letterbox(crop: &[Landmark], pad: &Padding) -> Vec<Landmark> {
    let w = 1.0 - pad.left - pad.right;
    let h = 1.0 - pad.top - pad.bottom;
    crop.iter()
        .map(|l| Landmark {
            x: (l.x - pad.left) / w,
            y: (l.y - pad.top) / h,
            z: l.z / w,
        })
        .collect()
}

/// `LandmarkProjectionCalculator` with
/// NORM_RECT + IMAGE_DIMENSIONS (LPC:103-127): project with the ROI's
/// sub-rect matrix and scale z by the projected unit-x length.
#[must_use]
pub fn project_landmarks(
    crop: &[Landmark],
    roi: &NormRect,
    image_w: usize,
    image_h: usize,
) -> Vec<Landmark> {
    let m = SubRectTransform::new(&roi.to_pixels(image_w, image_h), image_w, image_h);
    let z_scale = m.z_scale();
    crop.iter()
        .map(|l| {
            let (x, y) = m.apply(l.x, l.y);
            Landmark {
                x,
                y,
                z: z_scale * l.z,
            }
        })
        .collect()
}

/// `TensorsToFloatsCalculator` SIGMOID (T2F:87-91): the presence logit → score.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `ThresholdingCalculator` (THR:123-124): present iff `score > threshold`.
#[must_use]
pub fn is_present(score: f32, threshold: f32) -> bool {
    score > threshold
}

/// Next-frame ROI from image-normalised landmarks (FLDG:347-372):
/// axis-aligned bound of all landmarks (L2D:31-61, 118-130), rotation from
/// the configured landmark pair, then the configured transform.
#[must_use]
pub fn landmarks_to_roi(
    landmarks: &[Landmark],
    o: &RoiConfig,
    image_w: usize,
    image_h: usize,
) -> Option<NormRect> {
    let start = landmarks.get(o.rotation_start)?;
    let end = landmarks.get(o.rotation_end)?;
    let (mut x0, mut y0, mut x1, mut y1) = (
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    for l in landmarks {
        x0 = x0.min(l.x);
        x1 = x1.max(l.x);
        y0 = y0.min(l.y);
        y1 = y1.max(l.y);
    }
    let (w, h) = (x1 - x0, y1 - y0);
    let rect = NormRect {
        x_center: x0 + w / 2.0,
        y_center: y0 + h / 2.0,
        width: w,
        height: h,
        rotation: rotation_from_points(
            (start.x, start.y),
            (end.x, end.y),
            image_w,
            image_h,
            o.target_angle_degrees,
        ),
    };
    Some(transform_rect(rect, o, image_w, image_h))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    use super::*;

    #[test]
    fn decoding_normalises_by_the_model_input() {
        let cfg = LandmarksConfig::float16_v1();
        let mut raw = vec![0f32; 1434];
        raw[0..3].copy_from_slice(&[128.0, 64.0, -25.6]);
        raw[1431..1434].copy_from_slice(&[256.0, 0.0, 0.0]);
        let l = decode_landmarks(&raw, &cfg);
        assert_eq!(l.len(), 478);
        assert_eq!(
            l[0],
            Landmark {
                x: 0.5,
                y: 0.25,
                z: -0.1
            }
        );
        assert_eq!(l[477].x, 1.0);
    }

    #[test]
    fn projection_maps_the_crop_into_the_image() {
        // A 0.5 × 0.5 ROI centred at (0.5, 0.5) of a 200 × 100 image: the
        // crop centre maps to the image centre, the crop corner to (0.25, 0.25),
        // and z scales by the ROI's width fraction.
        let roi = NormRect {
            x_center: 0.5,
            y_center: 0.5,
            width: 0.5,
            height: 0.5,
            rotation: 0.0,
        };
        let crop = [
            Landmark {
                x: 0.5,
                y: 0.5,
                z: 0.2,
            },
            Landmark {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
        ];
        let p = project_landmarks(&crop, &roi, 200, 100);
        assert_eq!(
            p[0],
            Landmark {
                x: 0.5,
                y: 0.5,
                z: 0.1
            }
        );
        assert_eq!((p[1].x, p[1].y), (0.25, 0.25));
        // Rotated by a quarter turn: the crop's +x points down the image.
        let roi = NormRect {
            rotation: std::f32::consts::FRAC_PI_2,
            ..roi
        };
        let p = project_landmarks(
            &[Landmark {
                x: 1.0,
                y: 0.5,
                z: 0.0,
            }],
            &roi,
            200,
            100,
        );
        // Pixel ROI is 100 × 50 at (100, 50); +x half-width (50 px) downwards.
        assert!(
            (p[0].x - 0.5).abs() < 1e-6 && (p[0].y - 1.0).abs() < 1e-6,
            "{p:?}"
        );
    }

    #[test]
    fn letterbox_removal_undoes_symmetric_padding() {
        let pad = Padding {
            left: 0.25,
            top: 0.0,
            right: 0.25,
            bottom: 0.0,
        };
        let l = remove_letterbox(
            &[
                Landmark {
                    x: 0.25,
                    y: 0.5,
                    z: 0.1,
                },
                Landmark {
                    x: 0.75,
                    y: 1.0,
                    z: 0.0,
                },
            ],
            &pad,
        );
        assert_eq!(
            l[0],
            Landmark {
                x: 0.0,
                y: 0.5,
                z: 0.2
            }
        );
        assert_eq!(l[1].x, 1.0);
        let same = [Landmark {
            x: 0.3,
            y: 0.7,
            z: -0.2,
        }];
        assert_eq!(remove_letterbox(&same, &Padding::default()), same.to_vec());
    }

    #[test]
    fn presence_is_a_strict_threshold_on_the_sigmoid() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert!(!is_present(sigmoid(0.0), 0.5));
        assert!(is_present(sigmoid(0.01), 0.5));
    }

    #[test]
    fn tracking_roi_is_the_squared_landmark_bound() {
        let cfg = LandmarksConfig::float16_v1();
        // 478 points on a level face: bound x 0.4..0.6, y 0.3..0.7 in a
        // 200 × 100 image (40 × 40 px), eyes 33 / 263 level.
        let mut l = vec![
            Landmark {
                x: 0.5,
                y: 0.5,
                z: 0.0
            };
            478
        ];
        l[0] = Landmark {
            x: 0.4,
            y: 0.3,
            z: 0.0,
        };
        l[1] = Landmark {
            x: 0.6,
            y: 0.7,
            z: 0.0,
        };
        l[33] = Landmark {
            x: 0.45,
            y: 0.45,
            z: 0.0,
        };
        l[263] = Landmark {
            x: 0.55,
            y: 0.45,
            z: 0.0,
        };
        let r = landmarks_to_roi(&l, &cfg.tracking_roi, 200, 100).unwrap();
        assert!((r.x_center - 0.5).abs() < 1e-6 && (r.y_center - 0.5).abs() < 1e-6);
        // Square 40 px → ×1.5 = 60 px → 0.3 of the width, 0.6 of the height.
        assert!((r.width - 0.3).abs() < 1e-6 && (r.height - 0.6).abs() < 1e-6);
        assert_eq!(r.rotation, 0.0);
        assert!(landmarks_to_roi(&l[..100], &cfg.tracking_roi, 200, 100).is_none());
    }
}
