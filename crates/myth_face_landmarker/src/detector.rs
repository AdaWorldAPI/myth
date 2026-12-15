//! BlazeFace post-processing: SSD anchors, tensor decoding, weighted NMS,
//! letterbox removal, and detection → ROI.

use crate::config::{BoxFormat, DetectionDecodeConfig, NmsConfig, RoiConfig, SsdAnchorConfig};
use crate::geometry::{NormRect, SubRectTransform, iou, normalize_radians};

/// One SSD anchor (centre and size, tensor-normalised).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    pub x_center: f32,
    pub y_center: f32,
    pub w: f32,
    pub h: f32,
}

/// `CalculateScale` (SSD:45-53): linear between min and max scale; the
/// interpolation is evaluated in double (`* 1.0`) and returned as float.
#[allow(clippy::manual_midpoint)] // MediaPipe's float expression, kept as written
fn calculate_scale(min_scale: f32, max_scale: f32, stride_index: usize, num_strides: usize) -> f32 {
    if num_strides == 1 {
        (min_scale + max_scale) * 0.5
    } else {
        (f64::from(min_scale)
            + f64::from(max_scale - min_scale) * 1.0 * stride_index as f64
                / f64::from(num_strides as f32 - 1.0)) as f32
    }
}

/// `SsdAnchorsCalculator::GenerateAnchors` (SSD:292-380): consecutive layers
/// with equal stride are merged; anchors are ordered by y, x, anchor id.
#[must_use]
pub fn generate_anchors(o: &SsdAnchorConfig) -> Vec<Anchor> {
    let mut anchors = Vec::new();
    let mut layer_id = 0;
    while layer_id < o.num_layers {
        let mut aspect_ratios = Vec::new();
        let mut scales = Vec::new();
        let mut last = layer_id;
        while last < o.strides.len() && o.strides[last] == o.strides[layer_id] {
            let scale = calculate_scale(o.min_scale, o.max_scale, last, o.strides.len());
            if last == 0 && o.reduce_boxes_in_lowest_layer {
                aspect_ratios.extend([1.0, 2.0, 0.5]);
                scales.extend([0.1, scale, scale]);
            } else {
                for &ar in &o.aspect_ratios {
                    aspect_ratios.push(ar);
                    scales.push(scale);
                }
                if o.interpolated_scale_aspect_ratio > 0.0 {
                    let next = if last == o.strides.len() - 1 {
                        1.0
                    } else {
                        calculate_scale(o.min_scale, o.max_scale, last + 1, o.strides.len())
                    };
                    scales.push((scale * next).sqrt());
                    aspect_ratios.push(o.interpolated_scale_aspect_ratio);
                }
            }
            last += 1;
        }
        let sizes: Vec<(f32, f32)> = aspect_ratios
            .iter()
            .zip(&scales)
            .map(|(&ar, &s)| {
                let r = ar.sqrt();
                (s * r, s / r)
            })
            .collect();
        let stride = o.strides[layer_id];
        let fm_h = o.input_height.div_ceil(stride);
        let fm_w = o.input_width.div_ceil(stride);
        for y in 0..fm_h {
            for x in 0..fm_w {
                for &(w, h) in &sizes {
                    let x_center = (x as f32 + o.anchor_offset_x) * 1.0 / fm_w as f32;
                    let y_center = (y as f32 + o.anchor_offset_y) * 1.0 / fm_h as f32;
                    let (w, h) = if o.fixed_anchor_size {
                        (1.0, 1.0)
                    } else {
                        (w, h)
                    };
                    anchors.push(Anchor {
                        x_center,
                        y_center,
                        w,
                        h,
                    });
                }
            }
        }
        layer_id = last;
    }
    anchors
}

/// A face detection: relative bounding box and keypoints.
///
/// Coordinates are normalised to whatever space the detection is in: the
/// letterboxed tensor right after [`decode_detections`], the image after
/// [`project_detection`]. Keypoint 0 / 1 are the eyes "from the observer's
/// point of view" (FDG:241-244): image-left and image-right.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub score: f32,
    pub xmin: f32,
    pub ymin: f32,
    pub width: f32,
    pub height: f32,
    /// `(x, y)` per keypoint.
    pub keypoints: Vec<(f32, f32)>,
}

/// `TensorsToDetectionsCalculator` decoding (T2D:436-465, 822-986): box and
/// keypoint decoding against the anchors, sigmoid of the clipped logit, then
/// detections with `score >= min_score` and a non-negative, non-NaN size, in
/// anchor order.
#[must_use]
pub fn decode_detections(
    o: &DetectionDecodeConfig,
    anchors: &[Anchor],
    raw_boxes: &[f32],
    raw_scores: &[f32],
    min_score: f32,
) -> Vec<Detection> {
    let mut out = Vec::new();
    for (i, a) in anchors.iter().enumerate().take(o.num_boxes) {
        // Best class score (T2D:438-465); the face detector has one class.
        let mut max_score = -f32::MAX;
        for c in 0..o.num_classes {
            let mut s = raw_scores[i * o.num_classes + c];
            if o.sigmoid_score {
                if let Some(t) = o.score_clipping_thresh {
                    s = if s < -t { -t } else { s };
                    s = if s > t { t } else { s };
                }
                s = 1.0 / (1.0 + (-s).exp());
            }
            if max_score < s {
                max_score = s;
            }
        }
        // T2D:968-971: kept iff score >= threshold.
        if max_score < min_score {
            continue;
        }
        let b = i * o.num_coords + o.box_coord_offset;
        let (mut xc, mut yc, mut w, mut h) = match o.box_format {
            BoxFormat::Xywh => (
                raw_boxes[b],
                raw_boxes[b + 1],
                raw_boxes[b + 2],
                raw_boxes[b + 3],
            ),
            BoxFormat::Yxhw => (
                raw_boxes[b + 1],
                raw_boxes[b],
                raw_boxes[b + 3],
                raw_boxes[b + 2],
            ),
        };
        xc = xc / o.x_scale * a.w + a.x_center;
        yc = yc / o.y_scale * a.h + a.y_center;
        if o.apply_exponential_on_box_size {
            h = (h / o.h_scale).exp() * a.h;
            w = (w / o.w_scale).exp() * a.w;
        } else {
            h = h / o.h_scale * a.h;
            w = w / o.w_scale * a.w;
        }
        let ymin = yc - h / 2.0;
        let xmin = xc - w / 2.0;
        let ymax = yc + h / 2.0;
        let xmax = xc + w / 2.0;
        let (bw, bh) = (xmax - xmin, ymax - ymin);
        // T2D:931-938.
        if bw < 0.0 || bh < 0.0 || bw.is_nan() || bh.is_nan() {
            continue;
        }
        let keypoints = (0..o.num_keypoints)
            .map(|k| {
                let off =
                    i * o.num_coords + o.keypoint_coord_offset + k * o.num_values_per_keypoint;
                let (kx, ky) = match o.box_format {
                    BoxFormat::Xywh => (raw_boxes[off], raw_boxes[off + 1]),
                    BoxFormat::Yxhw => (raw_boxes[off + 1], raw_boxes[off]),
                };
                (
                    kx / o.x_scale * a.w + a.x_center,
                    ky / o.y_scale * a.h + a.y_center,
                )
            })
            .collect();
        out.push(Detection {
            score: max_score,
            xmin,
            ymin,
            width: bw,
            height: bh,
            keypoints,
        });
    }
    out
}

fn bbox(d: &Detection) -> (f32, f32, f32, f32) {
    (d.xmin, d.ymin, d.width, d.height)
}

/// `NonMaxSuppressionCalculator`, `WEIGHTED` (NMS:336-420): repeatedly take
/// the best remaining detection, gather every remaining detection (itself
/// included) whose IoU with it is `>` the threshold, and emit the best one
/// with its box corners and keypoints replaced by the score-weighted mean of
/// that cluster. Score stays the best one's. Stops when a round removes
/// nothing. Ties in score keep input order (MediaPipe's `std::sort` leaves
/// them unspecified).
#[must_use]
pub fn weighted_nms(detections: &[Detection], o: &NmsConfig) -> Vec<Detection> {
    let mut remaining: Vec<usize> = (0..detections.len()).collect();
    remaining.sort_by(|&a, &b| detections[b].score.total_cmp(&detections[a].score));
    let mut out = Vec::new();
    while let Some(&top) = remaining.first() {
        let det = &detections[top];
        let before = remaining.len();
        let (cluster, rest): (Vec<usize>, Vec<usize>) = remaining
            .iter()
            .partition(|&&i| iou(bbox(&detections[i]), bbox(det)) > o.min_suppression_threshold);
        let mut weighted = det.clone();
        if !cluster.is_empty() {
            let (mut x0, mut y0, mut x1, mut y1, mut total) = (0f32, 0f32, 0f32, 0f32, 0f32);
            let mut kps = vec![(0f32, 0f32); det.keypoints.len()];
            for &c in &cluster {
                let d = &detections[c];
                let s = d.score;
                total += s;
                x0 += d.xmin * s;
                y0 += d.ymin * s;
                x1 += (d.xmin + d.width) * s;
                y1 += (d.ymin + d.height) * s;
                for (acc, kp) in kps.iter_mut().zip(&d.keypoints) {
                    acc.0 += kp.0 * s;
                    acc.1 += kp.1 * s;
                }
            }
            weighted.xmin = x0 / total;
            weighted.ymin = y0 / total;
            weighted.width = x1 / total - weighted.xmin;
            weighted.height = y1 / total - weighted.ymin;
            weighted.keypoints = kps.iter().map(|&(x, y)| (x / total, y / total)).collect();
        }
        out.push(weighted);
        if rest.len() == before {
            break;
        }
        remaining = rest;
    }
    out
}

/// `DetectionProjectionCalculator` (DPC:66-112, 151-154): project keypoints
/// with `m`; the new box is the axis-aligned bound of the 4 projected corners.
/// With the letterbox matrix this maps tensor coordinates to the image.
#[must_use]
pub fn project_detection(d: &Detection, m: &SubRectTransform) -> Detection {
    let corners = [
        m.apply(d.xmin, d.ymin),
        m.apply(d.xmin + d.width, d.ymin),
        m.apply(d.xmin + d.width, d.ymin + d.height),
        m.apply(d.xmin, d.ymin + d.height),
    ];
    let xmin = corners.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
    let xmax = corners
        .iter()
        .map(|c| c.0)
        .fold(f32::NEG_INFINITY, f32::max);
    let ymin = corners.iter().map(|c| c.1).fold(f32::INFINITY, f32::min);
    let ymax = corners
        .iter()
        .map(|c| c.1)
        .fold(f32::NEG_INFINITY, f32::max);
    Detection {
        score: d.score,
        xmin,
        ymin,
        width: xmax - xmin,
        height: ymax - ymin,
        keypoints: d.keypoints.iter().map(|&(x, y)| m.apply(x, y)).collect(),
    }
}

/// Rotation of the vector `start → end` in pixels against the target angle
/// (D2R:309-328): `NormalizeRadians(target − atan2(−(y1 − y0), x1 − x0))`.
#[must_use]
pub fn rotation_from_points(
    start: (f32, f32),
    end: (f32, f32),
    image_w: usize,
    image_h: usize,
    target_angle_degrees: f32,
) -> f32 {
    let (w, h) = (image_w as f32, image_h as f32);
    let (x0, y0) = (start.0 * w, start.1 * h);
    let (x1, y1) = (end.0 * w, end.1 * h);
    // D2R:184-189: M_PI · degrees / 180.f, evaluated in double.
    let target = (std::f64::consts::PI * f64::from(target_angle_degrees) / 180.0) as f32;
    normalize_radians(target - (-(y1 - y0)).atan2(x1 - x0))
}

/// `RectTransformationCalculator::TransformNormalizedRect` (RT:206-245) with
/// no shift and no extra rotation: optional square-long in pixels, then scale.
#[must_use]
pub fn transform_rect(mut r: NormRect, o: &RoiConfig, image_w: usize, image_h: usize) -> NormRect {
    let (mut width, mut height) = (r.width, r.height);
    if o.square_long {
        let long = (width * image_w as f32).max(height * image_h as f32);
        width = long / image_w as f32;
        height = long / image_h as f32;
    }
    r.width = width * o.scale_x;
    r.height = height * o.scale_y;
    r
}

/// Detection (image-normalised) → expanded face ROI: `RectFromBox`
/// (D2R:69-75), rotation from the configured keypoints, then the transform.
/// `None` when the configured keypoints are missing.
#[must_use]
pub fn detection_to_roi(
    d: &Detection,
    o: &RoiConfig,
    image_w: usize,
    image_h: usize,
) -> Option<NormRect> {
    let start = *d.keypoints.get(o.rotation_start)?;
    let end = *d.keypoints.get(o.rotation_end)?;
    let rect = NormRect {
        x_center: d.xmin + d.width / 2.0,
        y_center: d.ymin + d.height / 2.0,
        width: d.width,
        height: d.height,
        rotation: rotation_from_points(start, end, image_w, image_h, o.target_angle_degrees),
    };
    Some(transform_rect(rect, o, image_w, image_h))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    use super::*;
    use crate::config::{DetectorConfig, NmsAlgorithm, OverlapType};
    use crate::geometry::PixelRect;

    #[test]
    fn short_range_anchors_are_896_in_y_x_order() {
        let cfg = DetectorConfig::float16_v1();
        let a = generate_anchors(&cfg.anchors);
        assert_eq!(a.len(), 896);
        assert_eq!(a.len(), cfg.decode.num_boxes);
        // Stride 8: 16×16 cells × 2 anchors (aspect 1 + interpolated).
        assert_eq!(
            a[0],
            Anchor {
                x_center: 0.5 / 16.0,
                y_center: 0.5 / 16.0,
                w: 1.0,
                h: 1.0
            }
        );
        assert_eq!(a[1], a[0]);
        assert_eq!(a[2].x_center, 1.5 / 16.0);
        assert_eq!(a[31].x_center, 15.5 / 16.0);
        assert_eq!(a[32].y_center, 1.5 / 16.0);
        assert_eq!(
            a[511],
            Anchor {
                x_center: 15.5 / 16.0,
                y_center: 15.5 / 16.0,
                w: 1.0,
                h: 1.0
            }
        );
        // Strides 16,16,16 merge: 8×8 cells × 6 anchors.
        assert_eq!(
            a[512],
            Anchor {
                x_center: 0.5 / 8.0,
                y_center: 0.5 / 8.0,
                w: 1.0,
                h: 1.0
            }
        );
        assert_eq!(a[517], a[512]);
        assert_eq!(a[518].x_center, 1.5 / 8.0);
        assert_eq!(
            a[895],
            Anchor {
                x_center: 7.5 / 8.0,
                y_center: 7.5 / 8.0,
                w: 1.0,
                h: 1.0
            }
        );
    }

    #[test]
    fn non_fixed_anchors_use_the_scale_ladder() {
        let mut o = DetectorConfig::float16_v1().anchors;
        o.fixed_anchor_size = false;
        let a = generate_anchors(&o);
        // Layer 0: scale = min_scale, then sqrt(scale0 · scale1).
        assert_eq!(a[0].w, 0.148_437_5);
        let s1 = 0.148_437_5 + (0.75 - 0.148_437_5) / 3.0;
        assert!((a[1].w - (0.148_437_5f32 * s1).sqrt()).abs() < 1e-7);
        // Last merged layer: its interpolated anchor uses scale_next = 1.
        assert!((a[517].w - 0.75f32.sqrt()).abs() < 1e-7);
    }

    fn one_box(
        cfg: &DetectionDecodeConfig,
        raw: [f32; 16],
        logit: f32,
        index: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut boxes = vec![0f32; cfg.num_boxes * cfg.num_coords];
        boxes[index * 16..index * 16 + 16].copy_from_slice(&raw);
        let mut scores = vec![-1000f32; cfg.num_boxes];
        scores[index] = logit;
        (boxes, scores)
    }

    #[test]
    fn decoding_follows_the_anchor_formula() {
        let cfg = DetectorConfig::float16_v1();
        let anchors = generate_anchors(&cfg.anchors);
        let mut raw = [0f32; 16];
        // x_c +12.8 px, y_c −6.4 px, w 32 px, h 64 px in the 128 tensor.
        raw[..4].copy_from_slice(&[12.8, -6.4, 32.0, 64.0]);
        raw[4] = 1.28; // keypoint 0 x offset
        raw[5] = 2.56; // keypoint 0 y offset
        let (b, s) = one_box(&cfg.decode, raw, 0.0, 600);
        let d = decode_detections(&cfg.decode, &anchors, &b, &s, 0.5);
        assert_eq!(d.len(), 1);
        let a = anchors[600];
        let d = &d[0];
        assert_eq!(d.score, 0.5);
        assert!((d.width - 0.25).abs() < 1e-6);
        assert!((d.height - 0.5).abs() < 1e-6);
        assert!((d.xmin - (a.x_center + 0.1 - 0.125)).abs() < 1e-6);
        assert!((d.ymin - (a.y_center - 0.05 - 0.25)).abs() < 1e-6);
        assert_eq!(d.keypoints.len(), 6);
        assert!((d.keypoints[0].0 - (a.x_center + 0.01)).abs() < 1e-6);
        assert!((d.keypoints[0].1 - (a.y_center + 0.02)).abs() < 1e-6);
        assert_eq!(d.keypoints[1], (a.x_center, a.y_center));
    }

    #[test]
    fn scores_are_clipped_sigmoid_and_thresholded_inclusively() {
        let cfg = DetectorConfig::float16_v1();
        let anchors = generate_anchors(&cfg.anchors);
        let mut raw = [0f32; 16];
        raw[2] = 10.0;
        raw[3] = 10.0;
        // Logit 0 → 0.5 exactly: kept at threshold 0.5 (>=), dropped above.
        let (b, s) = one_box(&cfg.decode, raw, 0.0, 3);
        assert_eq!(
            decode_detections(&cfg.decode, &anchors, &b, &s, 0.5).len(),
            1
        );
        assert_eq!(
            decode_detections(&cfg.decode, &anchors, &b, &s, 0.500_001).len(),
            0
        );
        // A huge logit is clipped to 100 before the sigmoid.
        let (b, s) = one_box(&cfg.decode, raw, 1e30, 3);
        let d = decode_detections(&cfg.decode, &anchors, &b, &s, 0.5);
        assert_eq!(d[0].score, 1.0 / (1.0 + (-100.0f32).exp()));
        // A negative size is dropped.
        raw[2] = -1.0;
        let (b, s) = one_box(&cfg.decode, raw, 5.0, 3);
        assert_eq!(
            decode_detections(&cfg.decode, &anchors, &b, &s, 0.5).len(),
            0
        );
    }

    fn det(score: f32, xmin: f32, ymin: f32, w: f32, h: f32) -> Detection {
        Detection {
            score,
            xmin,
            ymin,
            width: w,
            height: h,
            keypoints: vec![(xmin, ymin)],
        }
    }

    #[test]
    fn weighted_nms_averages_each_cluster_by_score() {
        let o = NmsConfig {
            min_suppression_threshold: 0.5,
            overlap: OverlapType::IntersectionOverUnion,
            algorithm: NmsAlgorithm::Weighted,
        };
        let dets = vec![
            det(0.6, 0.12, 0.10, 0.2, 0.2),
            det(0.9, 0.10, 0.10, 0.2, 0.2),
            det(0.8, 0.70, 0.70, 0.1, 0.1),
        ];
        let out = weighted_nms(&dets, &o);
        assert_eq!(out.len(), 2);
        // Cluster {0.9 @ 0.10, 0.6 @ 0.12}: IoU = 0.18·0.2 / (0.08 − 0.036) > 0.5.
        assert_eq!(out[0].score, 0.9);
        let xmin = (0.10 * 0.9 + 0.12 * 0.6) / 1.5;
        assert!((out[0].xmin - xmin).abs() < 1e-6);
        assert!((out[0].width - 0.2).abs() < 1e-6);
        assert!((out[0].keypoints[0].0 - xmin).abs() < 1e-6);
        assert_eq!(out[1].score, 0.8);
        assert_eq!(out[1].xmin, 0.70);
        assert_eq!(weighted_nms(&[], &o).len(), 0);
    }

    #[test]
    fn letterbox_projection_and_roi() {
        // 256×128 image letterboxed into 128×128: the tensor shows the image
        // in rows 32..96. A tensor box (0.25, 0.375, 0.5, 0.25) is the image
        // box (0.25, 0.25, 0.5, 0.5).
        let mut roi = PixelRect::whole_image(256, 128);
        let _padding = crate::geometry::pad_roi(128, 128, true, &mut roi);
        let m = SubRectTransform::new(&roi, 256, 128);
        let mut d = det(0.9, 0.25, 0.375, 0.5, 0.25);
        d.keypoints = vec![(0.375, 0.5), (0.625, 0.5)];
        let p = project_detection(&d, &m);
        assert!((p.xmin - 0.25).abs() < 1e-6 && (p.ymin - 0.25).abs() < 1e-6);
        assert!((p.width - 0.5).abs() < 1e-6 && (p.height - 0.5).abs() < 1e-6);
        let cfg = DetectorConfig::float16_v1();
        let r = detection_to_roi(&p, &cfg.roi, 256, 128).unwrap();
        assert!((r.x_center - 0.5).abs() < 1e-6 && (r.y_center - 0.5).abs() < 1e-6);
        assert!((r.width - 0.75).abs() < 1e-6 && (r.height - 0.75).abs() < 1e-6);
        assert_eq!(r.rotation, 0.0);
    }

    #[test]
    fn rotation_uses_pixel_space_and_points_up_for_a_level_face() {
        // Eyes level: 0. Right eye (image) lower than left by as much as it
        // is to the right, in pixels: the face is rolled +45° (clockwise).
        assert_eq!(
            rotation_from_points((0.4, 0.5), (0.6, 0.5), 100, 100, 0.0),
            0.0
        );
        let r = rotation_from_points((0.4, 0.4), (0.6, 0.6), 100, 100, 0.0);
        assert!((r - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
        // Non-square image: normalised (0.2, 0.2) is (40, 20) px → atan2(20, 40).
        let r = rotation_from_points((0.4, 0.4), (0.6, 0.6), 200, 100, 0.0);
        assert!((r - 0.5f32.atan()).abs() < 1e-6);
    }

    #[test]
    fn square_long_squares_in_pixels_before_scaling() {
        let o = RoiConfig {
            rotation_start: 0,
            rotation_end: 1,
            target_angle_degrees: 0.0,
            scale_x: 1.5,
            scale_y: 1.5,
            square_long: true,
        };
        // 0.2 of 200 px = 40 px wide, 0.3 of 100 px = 30 px high → 40 px square.
        let r = NormRect {
            x_center: 0.5,
            y_center: 0.5,
            width: 0.2,
            height: 0.3,
            rotation: 0.1,
        };
        let t = transform_rect(r, &o, 200, 100);
        assert!((t.width - 0.3).abs() < 1e-6 && (t.height - 0.6).abs() < 1e-6);
        assert_eq!((t.x_center, t.y_center, t.rotation), (0.5, 0.5, 0.1));
    }
}
