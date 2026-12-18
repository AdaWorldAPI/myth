//! Rectangles, the sub-rect ↔ image transform, letterboxing, and the
//! rotated-crop resampler.

use std::f64::consts::PI;

use crate::config::{Border, ImagePreprocess};
use crate::frame::RgbFrame;
use crate::policy::InputEncoding;
use crate::stage::StageTensor;

/// A rotated rectangle in image-normalised coordinates
/// (`mediapipe::NormalizedRect`): centre and size in `[0, 1]` of the image
/// width/height, rotation in radians (clockwise in image coordinates, y down).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormRect {
    pub x_center: f32,
    pub y_center: f32,
    pub width: f32,
    pub height: f32,
    pub rotation: f32,
}

impl NormRect {
    /// The rect in pixels of a `w × h` image (I2TU:38-46, LPC:111-117).
    #[must_use]
    pub fn to_pixels(&self, w: usize, h: usize) -> PixelRect {
        PixelRect {
            center_x: self.x_center * w as f32,
            center_y: self.y_center * h as f32,
            width: self.width * w as f32,
            height: self.height * h as f32,
            rotation: self.rotation,
        }
    }

    /// The axis-aligned box `(xmin, ymin, width, height)` ignoring rotation,
    /// as the association uses it (RU:37-41).
    #[must_use]
    pub fn axis_aligned(&self) -> (f32, f32, f32, f32) {
        (
            self.x_center - self.width / 2.0,
            self.y_center - self.height / 2.0,
            self.width,
            self.height,
        )
    }

    /// Whether the rect can be cropped (ValidateRoi, I2TU:92-102).
    #[must_use]
    pub fn is_valid(&self) -> bool {
        [
            self.x_center,
            self.y_center,
            self.width,
            self.height,
            self.rotation,
        ]
        .iter()
        .all(|v| v.is_finite())
            && self.width > 0.0
            && self.height > 0.0
    }
}

/// A rotated rectangle in pixels (`mediapipe::RotatedRect`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelRect {
    pub center_x: f32,
    pub center_y: f32,
    pub width: f32,
    pub height: f32,
    pub rotation: f32,
}

impl PixelRect {
    /// The whole `w × h` image (I2TU:47-51).
    #[must_use]
    pub fn whole_image(w: usize, h: usize) -> Self {
        Self {
            center_x: 0.5 * w as f32,
            center_y: 0.5 * h as f32,
            width: w as f32,
            height: h as f32,
            rotation: 0.0,
        }
    }
}

/// `NormalizeRadians`: map into `[-π, π)`.
#[must_use]
pub fn normalize_radians(angle: f32) -> f32 {
    let a = f64::from(angle);
    (a - 2.0 * PI * ((a + PI) / (2.0 * PI)).floor()) as f32
}

/// Letterbox padding, normalised to the tensor: `[left, top, right, bottom]`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Padding {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

/// `PadRoi` (I2TU:54-90): grow `roi` to the tensor aspect ratio and return
/// the symmetric padding. `keep_aspect_ratio = false` pads nothing.
#[must_use]
pub fn pad_roi(
    tensor_w: usize,
    tensor_h: usize,
    keep_aspect_ratio: bool,
    roi: &mut PixelRect,
) -> Padding {
    if !keep_aspect_ratio {
        return Padding::default();
    }
    let tensor_ar = tensor_h as f32 / tensor_w as f32;
    let roi_ar = roi.height / roi.width;
    let (mut vertical, mut horizontal) = (0.0f32, 0.0f32);
    let (new_w, new_h);
    if tensor_ar > roi_ar {
        new_w = roi.width;
        new_h = roi.width * tensor_ar;
        vertical = (1.0 - roi_ar / tensor_ar) / 2.0;
    } else {
        new_w = roi.height / tensor_ar;
        new_h = roi.height;
        horizontal = (1.0 - tensor_ar / roi_ar) / 2.0;
    }
    roi.width = new_w;
    roi.height = new_h;
    Padding {
        left: horizontal,
        top: vertical,
        right: horizontal,
        bottom: vertical,
    }
}

/// The 2-D part of `GetRotatedSubRectToRectTransformMatrix` with
/// `flip_horizontally = false` (I2TU:116-199): maps a point normalised to the
/// sub-rect (`[0,1]²`) to image-normalised coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubRectTransform {
    pub m0: f32,
    pub m1: f32,
    pub m3: f32,
    pub m4: f32,
    pub m5: f32,
    pub m7: f32,
    /// `matrix[10] = a · g`: the z scale of the 4×4 matrix.
    pub m10: f32,
}

impl SubRectTransform {
    /// I2TU:135-198 with `flip = 1`.
    #[must_use]
    #[allow(clippy::many_single_char_names)] // a…h are I2TU's own names
    pub fn new(sub: &PixelRect, rect_w: usize, rect_h: usize) -> Self {
        let a = sub.width;
        let b = sub.height;
        let c = sub.rotation.cos();
        let d = sub.rotation.sin();
        let e = sub.center_x;
        let f = sub.center_y;
        let g = 1.0f32 / rect_w as f32;
        let h = 1.0f32 / rect_h as f32;
        Self {
            m0: a * c * g,
            m1: -b * d * g,
            m3: (-0.5 * a * c + 0.5 * b * d + e) * g,
            m4: a * d * h,
            m5: b * c * h,
            m7: (-0.5 * b * c - 0.5 * a * d + f) * h,
            m10: a * g,
        }
    }

    /// Project `(x, y)` (LPC `ProjectXY`, DPC:66-112).
    #[inline]
    #[must_use]
    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        (
            x * self.m0 + y * self.m1 + self.m3,
            x * self.m4 + y * self.m5 + self.m7,
        )
    }

    /// `CalculateZScale` (LPC:53-66): length of the projected unit x segment.
    #[must_use]
    pub fn z_scale(&self) -> f32 {
        let (ax, ay) = self.apply(0.0, 0.0);
        let (bx, by) = self.apply(1.0, 0.0);
        ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt()
    }
}

/// OpenCV `INTER_BITS`: sub-pixel coordinate resolution of the resampler.
const INTER_BITS: u32 = 5;
const INTER_TAB_SIZE: i32 = 1 << INTER_BITS;
/// OpenCV `INTER_REMAP_COEF_BITS`.
const COEF_BITS: u32 = 15;
/// OpenCV `warpPerspective`'s block edge (`BLOCK_SZ`).
const BLOCK_SZ: usize = 32;

/// `cv::RotatedRect::points` (`cv::boxPoints`) of the rect MediaPipe builds
/// (I2TCV:135-139): bottom-left, top-left, top-right, bottom-right, in f32.
#[allow(clippy::many_single_char_names)] // a, b, w, h as in cv::RotatedRect::points
fn box_points(roi: &PixelRect) -> [(f32, f32); 4] {
    // I2TCV:137: `roi.rotation * 180.f / M_PI`: a float product, then a
    // double division, stored as the rect's float angle.
    let angle_deg = (f64::from(roi.rotation * 180.0) / PI) as f32;
    let rad = f64::from(angle_deg) * PI / 180.0;
    let b = rad.cos() as f32 * 0.5;
    let a = rad.sin() as f32 * 0.5;
    let (cx, cy) = (roi.center_x, roi.center_y);
    // OpenCV 5 (core/src/types.cpp): the four products once, every corner
    // from them (OpenCV 4 derived corners 2 and 3 as `2·centre − p`, which
    // rounds differently; MediaPipe 1.4.0 bundles OpenCV 5.1).
    let (ah, aw) = (a * roi.height, a * roi.width);
    let (bh, bw) = (b * roi.height, b * roi.width);
    [
        (cx - ah - bw, cy + bh - aw),
        (cx + ah - bw, cy - bh - aw),
        (cx + ah + bw, cy - bh + aw),
        (cx - ah + bw, cy + bh + aw),
    ]
}

/// `cv::getPerspectiveTransform(src, dst, DECOMP_LU)`: the 3×3 matrix mapping
/// `src` onto `dst`, row-major, `m[8] = 1`. The 8×8 system is built as OpenCV
/// builds it (the `x·u` products in f32) and solved by its partial-pivoting LU.
#[allow(clippy::many_single_char_names)] // OpenCV's a, b and the point coordinates
fn perspective_transform(src: &[(f32, f32); 4], dst: &[(f32, f32); 4]) -> Option<[f64; 9]> {
    let mut a = [[0f64; 8]; 8];
    let mut b = [0f64; 8];
    for i in 0..4 {
        let ((x, y), (u, v)) = (src[i], dst[i]);
        a[i][0] = f64::from(x);
        a[i + 4][3] = f64::from(x);
        a[i][1] = f64::from(y);
        a[i + 4][4] = f64::from(y);
        a[i][2] = 1.0;
        a[i + 4][5] = 1.0;
        a[i][6] = f64::from(-x * u);
        a[i][7] = f64::from(-y * u);
        a[i + 4][6] = f64::from(-x * v);
        a[i + 4][7] = f64::from(-y * v);
        b[i] = f64::from(u);
        b[i + 4] = f64::from(v);
    }
    lu_solve(&mut a, &mut b)?;
    Some([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], 1.0])
}

/// OpenCV's `LUImpl` (core/src/matrix_decomp.cpp) for one right-hand side:
/// Gaussian elimination with partial pivoting, then back substitution. The
/// solution replaces `b`. `None` when a pivot is (numerically) zero.
fn lu_solve(a: &mut [[f64; 8]; 8], b: &mut [f64; 8]) -> Option<()> {
    const M: usize = 8;
    let eps = f64::EPSILON * 100.0;
    for i in 0..M {
        let mut k = i;
        for j in i + 1..M {
            if a[j][i].abs() > a[k][i].abs() {
                k = j;
            }
        }
        if a[k][i].abs() < eps {
            return None;
        }
        if k != i {
            a.swap(i, k);
            b.swap(i, k);
        }
        let d = -1.0 / a[i][i];
        for j in i + 1..M {
            let alpha = a[j][i] * d;
            for c in i + 1..M {
                a[j][c] += alpha * a[i][c];
            }
            b[j] += alpha * b[i];
        }
    }
    for i in (0..M).rev() {
        let mut s = b[i];
        for c in i + 1..M {
            s -= a[i][c] * b[c];
        }
        b[i] = s / a[i][i];
    }
    Some(())
}

/// `cv::invert(m, DECOMP_LU)` of a 3×3 matrix: OpenCV's closed form
/// (core/src/lapack.cpp, `n == 3`): adjugate times `1 / det3`.
fn invert3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let s = |r: usize, c: usize| m[r * 3 + c];
    let det = s(0, 0) * (s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1))
        - s(0, 1) * (s(1, 0) * s(2, 2) - s(1, 2) * s(2, 0))
        + s(0, 2) * (s(1, 0) * s(2, 1) - s(1, 1) * s(2, 0));
    if det == 0.0 {
        return None;
    }
    let d = 1.0 / det;
    Some([
        (s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1)) * d,
        (s(0, 2) * s(2, 1) - s(0, 1) * s(2, 2)) * d,
        (s(0, 1) * s(1, 2) - s(0, 2) * s(1, 1)) * d,
        (s(1, 2) * s(2, 0) - s(1, 0) * s(2, 2)) * d,
        (s(0, 0) * s(2, 2) - s(0, 2) * s(2, 0)) * d,
        (s(0, 2) * s(1, 0) - s(0, 0) * s(1, 2)) * d,
        (s(1, 0) * s(2, 1) - s(1, 1) * s(2, 0)) * d,
        (s(0, 1) * s(2, 0) - s(0, 0) * s(2, 1)) * d,
        (s(0, 0) * s(1, 1) - s(0, 1) * s(1, 0)) * d,
    ])
}

/// The source coordinate of every output pixel on OpenCV's 1/32 grid, as
/// `warpPerspective`'s scalar path computes it (imgproc/src/imgwarp.cpp,
/// `WarpPerspectiveInvoker`): the inverse of the box-to-tensor matrix, rows in
/// blocks of `bw0` columns, `X0 = M0·x + M1·y + M2` at each block start, then
/// per pixel `W = 32 / (W0 + M6·x1)` and `cvRound((X0 + M0·x1) · W)` (ties to
/// even). Measured: this reproduces MediaPipe 1.4.0's detector input exactly
/// on 184 of 184 faces (WIDER, SFHQ-T2I at 623 px, ChatGPT images), where a
/// closed form with either tie rule fails on some exact ties.
///
/// `visit(index, xq, yq)` is called once per output pixel, `index = y·out_w + x`,
/// in OpenCV's block order; nothing is materialised (a `256 × 256` grid of
/// `(i64, i64)` would be 1 MiB per crop, per frame). `None` when the rect is
/// degenerate (no inverse), before any call.
#[allow(clippy::cast_possible_truncation)] // clamped to i32 like saturate_cast
fn for_each_source(
    roi: &PixelRect,
    out_w: usize,
    out_h: usize,
    mut visit: impl FnMut(usize, i64, i64),
) -> Option<()> {
    let src = box_points(roi);
    let (w, h) = (out_w as f32, out_h as f32);
    let dst = [(0.0, h), (0.0, 0.0), (w, 0.0), (w, h)];
    let m = invert3(&perspective_transform(&src, &dst)?)?;
    let bh0 = (BLOCK_SZ / 2).min(out_h).max(1);
    let bw0 = (BLOCK_SZ * BLOCK_SZ / bh0).min(out_w).max(1);
    let round = |v: f64| {
        v.clamp(f64::from(i32::MIN), f64::from(i32::MAX))
            .round_ties_even() as i64
    };
    for y in 0..out_h {
        let yf = y as f64;
        for xb in (0..out_w).step_by(bw0) {
            let xbf = xb as f64;
            let x0 = m[0] * xbf + m[1] * yf + m[2];
            let y0 = m[3] * xbf + m[4] * yf + m[5];
            let w0 = m[6] * xbf + m[7] * yf + m[8];
            for x1 in 0..bw0.min(out_w - xb) {
                let x1f = x1 as f64;
                let wv = w0 + m[6] * x1f;
                let wv = if wv == 0.0 {
                    0.0
                } else {
                    f64::from(INTER_TAB_SIZE) / wv
                };
                visit(
                    y * out_w + xb + x1,
                    round((x0 + m[0] * x1f) * wv),
                    round((y0 + m[3] * x1f) * wv),
                );
            }
        }
    }
    Some(())
}

/// Resample the rotated `roi` (pixels) of `frame` into a `out_w × out_h` RGB8
/// image, as MediaPipe's CPU `ImageToTensorOpenCvConverter` does (I2TCV:135-158):
/// the rect's box points map to `(0,H), (0,0), (W,0), (W,H)` through
/// `getPerspectiveTransform` and `warpPerspective` with `INTER_LINEAR`, in
/// OpenCV's pixel convention (pixel `k`'s centre at `k`).
///
/// Coordinates come from [`for_each_source`]: OpenCV's own matrix path, so exact
/// 1/32-pixel ties fall the way MediaPipe's do. The bilinear arithmetic is
/// OpenCV's `remap` fixed point: integer weights at 15 bits,
/// `(Σ w·v + 2¹⁴) >> 15`, saturated to `u8`. Out-of-frame taps read zero
/// ([`Border::Zero`]) or the clamped edge pixel ([`Border::Replicate`]). A
/// degenerate rect (no inverse) yields a zero image.
#[must_use]
pub fn warp_rgb(
    frame: &RgbFrame<'_>,
    roi: &PixelRect,
    out_w: usize,
    out_h: usize,
    border: Border,
) -> Vec<u8> {
    let mut out = vec![0u8; out_w * out_h * 3];
    // RgbFrame bounds both sides by 2^24.
    let fw = i64::try_from(frame.width()).unwrap_or(i64::MAX);
    let fh = i64::try_from(frame.height()).unwrap_or(i64::MAX);
    // A degenerate rect visits nothing and leaves the zero image.
    let _ = for_each_source(roi, out_w, out_h, |index, xq, yq| {
        let (x0, y0) = (xq >> INTER_BITS, yq >> INTER_BITS);
        let (fx, fy) = (
            xq & i64::from(INTER_TAB_SIZE - 1),
            yq & i64::from(INTER_TAB_SIZE - 1),
        );
        let t = i64::from(INTER_TAB_SIZE);
        // Exact: (1-fx/32)(1-fy/32)·2^15 is an integer multiple of 32.
        let scale = (1i64 << COEF_BITS) / (t * t);
        let wts = [
            (t - fx) * (t - fy) * scale,
            fx * (t - fy) * scale,
            (t - fx) * fy * scale,
            fx * fy * scale,
        ];
        let o = index * 3;
        let outside = x0 >= fw || x0 + 1 < 0 || y0 >= fh || y0 + 1 < 0;
        if border == Border::Zero && outside {
            return; // already zero
        }
        let tap = |x: i64, y: i64| -> Option<[u8; 3]> {
            match border {
                Border::Zero => ((0..fw).contains(&x) && (0..fh).contains(&y))
                    .then(|| frame.pixel(x as usize, y as usize)),
                Border::Replicate => {
                    Some(frame.pixel(x.clamp(0, fw - 1) as usize, y.clamp(0, fh - 1) as usize))
                }
            }
        };
        let taps = [
            tap(x0, y0),
            tap(x0 + 1, y0),
            tap(x0, y0 + 1),
            tap(x0 + 1, y0 + 1),
        ];
        for ch in 0..3 {
            let mut acc = 0i64;
            for (wt, p) in wts.iter().zip(&taps) {
                if let Some(p) = p {
                    acc += wt * i64::from(p[ch]);
                }
            }
            out[o + ch] = ((acc + (1 << (COEF_BITS - 1))) >> COEF_BITS).clamp(0, 255) as u8;
        }
    });
    out
}

/// Build the stage input tensor `[1, H, W, 3]` from resampled RGB8 pixels.
///
/// [`InputEncoding::F32Normalized`] applies the model normalisation as
/// MediaPipe does: `v · scale + offset` with `(scale, offset)` from
/// [`ImagePreprocess::value_transform`] (I2TCV:166-173). [`InputEncoding::U8`]
/// passes the pixels through.
#[must_use]
pub fn encode_image(pixels: &[u8], pre: &ImagePreprocess, encoding: InputEncoding) -> StageTensor {
    let shape = vec![1, pre.height, pre.width, 3];
    match encoding {
        InputEncoding::F32Normalized => {
            let (scale, offset) = pre.value_transform();
            StageTensor::f32(
                shape,
                pixels
                    .iter()
                    .map(|&v| f32::from(v) * scale + offset)
                    .collect(),
            )
        }
        InputEncoding::U8 => StageTensor {
            shape,
            data: crate::stage::TensorData::U8(pixels.to_vec()),
        },
    }
}

/// IoU of two axis-aligned boxes `(xmin, ymin, w, h)`; zero when they do not
/// overlap (RU:66-73, NMS:80-100 `INTERSECTION_OVER_UNION`).
#[must_use]
pub fn iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let ix0 = a.0.max(b.0);
    let iy0 = a.1.max(b.1);
    let ix1 = (a.0 + a.2).min(b.0 + b.2);
    let iy1 = (a.1 + a.3).min(b.1 + b.3);
    if !(ix1 > ix0 && iy1 > iy0) {
        return 0.0;
    }
    let inter = (ix1 - ix0) * (iy1 - iy0);
    let norm = a.2 * a.3 + b.2 * b.3 - inter;
    if norm > 0.0 { inter / norm } else { 0.0 }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    use super::*;
    use crate::config::Fit;

    #[test]
    fn normalize_radians_maps_into_minus_pi_pi() {
        assert_eq!(normalize_radians(0.0), 0.0);
        assert!(
            (normalize_radians(3.0 * std::f32::consts::PI / 2.0) + std::f32::consts::FRAC_PI_2)
                .abs()
                < 1e-6
        );
        assert!(
            (normalize_radians(-3.0 * std::f32::consts::PI / 2.0) - std::f32::consts::FRAC_PI_2)
                .abs()
                < 1e-6
        );
        // π itself maps to -π (half-open interval).
        assert!((normalize_radians(std::f32::consts::PI) + std::f32::consts::PI).abs() < 1e-6);
    }

    #[test]
    fn letterbox_of_a_landscape_image_pads_top_and_bottom() {
        // 200×100 image into a square tensor: the roi grows to 200×200 and a
        // quarter of the tensor height is padding on each side.
        let mut roi = PixelRect::whole_image(200, 100);
        let p = pad_roi(128, 128, true, &mut roi);
        assert_eq!((roi.width, roi.height), (200.0, 200.0));
        assert_eq!(
            p,
            Padding {
                left: 0.0,
                top: 0.25,
                right: 0.0,
                bottom: 0.25
            }
        );
        // Portrait: left/right padding.
        let mut roi = PixelRect::whole_image(100, 400);
        let p = pad_roi(128, 128, true, &mut roi);
        assert_eq!((roi.width, roi.height), (400.0, 400.0));
        assert_eq!(p.left, 0.375);
        assert_eq!(pad_roi(128, 128, false, &mut roi), Padding::default());
    }

    #[test]
    fn sub_rect_transform_matches_the_closed_form() {
        // Unrotated 100×50 rect centred at (60, 40) of a 200×100 image.
        let r = PixelRect {
            center_x: 60.0,
            center_y: 40.0,
            width: 100.0,
            height: 50.0,
            rotation: 0.0,
        };
        let m = SubRectTransform::new(&r, 200, 100);
        let near = |(x, y): (f32, f32), (ex, ey): (f32, f32)| {
            (x - ex).abs() < 1e-6 && (y - ey).abs() < 1e-6
        };
        assert!(
            near(m.apply(0.0, 0.0), (0.05, 0.15)),
            "{:?}",
            m.apply(0.0, 0.0)
        );
        assert!(
            near(m.apply(1.0, 1.0), (0.55, 0.65)),
            "{:?}",
            m.apply(1.0, 1.0)
        );
        assert_eq!(m.z_scale(), 0.5);
        // A quarter turn: the sub-rect's x axis points down the image.
        let r = PixelRect {
            rotation: std::f32::consts::FRAC_PI_2,
            ..r
        };
        let m = SubRectTransform::new(&r, 200, 100);
        let (x, y) = m.apply(1.0, 0.5);
        assert!((x - 0.3).abs() < 1e-6 && (y - 0.9).abs() < 1e-6, "{x} {y}");
    }

    fn gradient(w: usize, h: usize) -> Vec<u8> {
        (0..h)
            .flat_map(|y| (0..w).flat_map(move |x| [(x * 10) as u8, (y * 10) as u8, 7]))
            .collect()
    }

    #[test]
    fn identity_warp_reproduces_the_frame() {
        let px = gradient(8, 6);
        let f = RgbFrame::packed(8, 6, &px).unwrap();
        let out = warp_rgb(&f, &PixelRect::whole_image(8, 6), 8, 6, Border::Replicate);
        assert_eq!(out, px);
    }

    #[test]
    fn half_pixel_samples_are_rounded_fixed_point_means() {
        // A 2×1 frame [0, 255] (R channel) resampled to 4×1: TL = (0, 0),
        // one output step is half a pixel, so the samples sit at
        // x = 0, 0.5, 1, 1.5 on row y = 0 (OpenCV convention).
        let px = vec![0, 0, 0, 255, 0, 0];
        let f = RgbFrame::packed(2, 1, &px).unwrap();
        let roi = PixelRect {
            center_x: 1.0,
            center_y: 0.5,
            width: 2.0,
            height: 1.0,
            rotation: 0.0,
        };
        let rep = warp_rgb(&f, &roi, 4, 1, Border::Replicate);
        let red: Vec<u8> = rep.chunks(3).map(|p| p[0]).collect();
        // (0+255)/2 = 127.5 → (2^14·255 + 2^14) >> 15 = 128; x = 1.5
        // replicates pixel 1.
        assert_eq!(red, vec![0, 128, 255, 255]);
        let zero = warp_rgb(&f, &roi, 4, 1, Border::Zero);
        let red: Vec<u8> = zero.chunks(3).map(|p| p[0]).collect();
        // x = 1.5 mixes pixel 1 with the zero border.
        assert_eq!(red, vec![0, 128, 255, 128]);
    }

    /// The detector's letterboxed 128 × 128 grid of a `w × h` image, row 0.
    fn detector_row0(w: usize, h: usize) -> Vec<i64> {
        let mut roi = PixelRect::whole_image(w, h);
        let _ = pad_roi(128, 128, true, &mut roi);
        let mut row = vec![0; 128];
        for_each_source(&roi, 128, 128, |i, x, _| {
            if i < 128 {
                row[i] = x;
            }
        })
        .unwrap();
        row
    }

    #[test]
    fn a_degenerate_rect_yields_the_zero_image_without_visiting() {
        let px = gradient(4, 4);
        let f = RgbFrame::packed(4, 4, &px).unwrap();
        let roi = PixelRect {
            width: 0.0,
            ..PixelRect::whole_image(4, 4)
        };
        let mut visits = 0;
        assert!(for_each_source(&roi, 4, 4, |_, _, _| visits += 1).is_none());
        assert_eq!(visits, 0);
        assert!(
            warp_rgb(&f, &roi, 4, 4, Border::Replicate)
                .iter()
                .all(|&v| v == 0)
        );
    }

    #[test]
    fn exact_ties_fall_where_opencv_puts_them() {
        // Expected values from OpenCV 5.1 (getPerspectiveTransform, invert,
        // warpPerspective's scalar coordinate loop), which MediaPipe 1.4.0
        // bundles. Exact positions ×32 are j·155.75 (623 px) and
        // −5464 + j·341.5 (1024 × 1366, letterboxed): every second or fourth
        // column is a tie, and OpenCV's own rounding error decides it.
        let row = detector_row0(623, 623);
        // 934.5 → 935: ties to even would give 934.
        assert_eq!(&row[..8], &[0, 156, 312, 467, 623, 779, 935, 1090]);
        let row = detector_row0(1024, 1366);
        // 1016.5 → 1016: rounding ties up would give 1017.
        assert_eq!(row[19], 1016);
        // −5130.5 → −5130 in the same image: neither tie rule fits both.
        assert_eq!(row[1], -5130);
    }

    #[test]
    fn the_matrix_path_matches_opencv() {
        // cv::getPerspectiveTransform for the 623 × 623 image onto 128 × 128,
        // and cv::invert of it, bit for bit (hex floats from OpenCV 5.1).
        let roi = PixelRect::whole_image(623, 623);
        let dst = [(0.0, 128.0), (0.0, 0.0), (128.0, 0.0), (128.0, 128.0)];
        let m = perspective_transform(&box_points(&roi), &dst).unwrap();
        let scale = f64::from_bits(0x3fca_4c6e_200d_2637); // 0x1.a4c6e200d2637p-3
        assert_eq!(m[0].to_bits(), scale.to_bits());
        assert_eq!(m[4].to_bits(), scale.to_bits());
        let inv = invert3(&m).unwrap();
        let back = f64::from_bits(0x4013_7800_0000_0001); // 0x1.3780000000001p+2
        assert_eq!(inv[0].to_bits(), back.to_bits());
        assert_eq!(inv[4].to_bits(), back.to_bits());
    }

    #[test]
    fn rotated_warp_rotates() {
        // A half turn of the whole image reverses it.
        let px = gradient(4, 4);
        let f = RgbFrame::packed(4, 4, &px).unwrap();
        let roi = PixelRect {
            rotation: std::f32::consts::PI,
            ..PixelRect::whole_image(4, 4)
        };
        let out = warp_rgb(&f, &roi, 4, 4, Border::Replicate);
        // Output (j, i) samples TL + j·ux + i·uy with TL = (4, 4) and unit
        // steps −1: pixel (4−j, 4−i), clamped at the right/bottom edge.
        let at = |v: &[u8], x: usize, y: usize| v[(y * 4 + x) * 3];
        assert_eq!(at(&out, 1, 1), at(&px, 3, 3));
        assert_eq!(at(&out, 3, 2), at(&px, 1, 2));
    }

    #[test]
    fn letterboxed_warp_has_a_zero_border() {
        let px = vec![200u8; 8 * 4 * 3];
        let f = RgbFrame::packed(8, 4, &px).unwrap();
        let mut roi = PixelRect::whole_image(8, 4);
        let p = pad_roi(8, 8, true, &mut roi);
        assert_eq!(p.top, 0.25);
        let out = warp_rgb(&f, &roi, 8, 8, Border::Zero);
        let row = |y: usize| out[y * 24..(y + 1) * 24].to_vec();
        assert!(row(0).iter().all(|&v| v == 0));
        assert!(row(3).iter().all(|&v| v == 200));
        assert!(row(7).iter().all(|&v| v == 0));
    }

    #[test]
    fn encoding_uses_the_mediapipe_value_transform() {
        let pre = ImagePreprocess {
            width: 1,
            height: 1,
            mean: 127.5,
            std: 127.5,
            fit: Fit::Letterbox,
            border: Border::Zero,
        };
        assert_eq!(pre.value_transform(), (2.0 / 255.0, -1.0));
        let t = encode_image(&[0, 255, 128], &pre, InputEncoding::F32Normalized);
        let v = t.as_f32().unwrap();
        assert_eq!(v[0], -1.0);
        assert_eq!(v[1], 255.0 * (2.0f32 / 255.0) - 1.0);
        assert_eq!(t.shape, vec![1, 1, 1, 3]);
        let lm = ImagePreprocess {
            mean: 0.0,
            std: 255.0,
            ..pre.clone()
        };
        assert_eq!(lm.value_transform(), (1.0 / 255.0, 0.0));
        let u = encode_image(&[0, 255, 128], &pre, InputEncoding::U8);
        assert_eq!(u.data, crate::stage::TensorData::U8(vec![0, 255, 128]));
    }

    #[test]
    fn iou_is_zero_apart_and_one_when_equal() {
        let a = (0.0, 0.0, 2.0, 2.0);
        assert_eq!(iou(a, a), 1.0);
        assert_eq!(iou(a, (2.0, 0.0, 2.0, 2.0)), 0.0);
        assert_eq!(iou(a, (1.0, 0.0, 2.0, 2.0)), 2.0 / 6.0);
    }
}
