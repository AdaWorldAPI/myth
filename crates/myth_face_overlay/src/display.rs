//! Frame pixels → displayed image quad.
//!
//! Landmarks and boxes arrive image-normalised (`x · W`, `y · H` are frame
//! pixels, the frame spanning `[0, W] × [0, H]` edge to edge). The overlay
//! draws in **canvas pixels** (origin top-left, y down). This module is the
//! one place that maps between them, so the image quad and everything drawn
//! over it agree exactly.

/// An axis-aligned rectangle in canvas pixels (origin top-left, y down).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    #[must_use]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Whether `(x, y)` lies inside (edges included).
    #[must_use]
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && x <= self.x + self.width && y >= self.y && y <= self.y + self.height
    }

    /// Corners clockwise on screen from the top-left.
    #[must_use]
    pub fn corners(&self) -> [[f32; 2]; 4] {
        let (x0, y0, x1, y1) = (self.x, self.y, self.x + self.width, self.y + self.height);
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }
}

/// The deterministic map from frame pixels to the displayed image quad.
///
/// `mirror` flips the display horizontally (a selfie view). It changes where
/// things are drawn and nothing else: landmark indices, contours and
/// left/right names are the landmarker's (subject's view) either way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayTransform {
    frame_width: usize,
    frame_height: usize,
    quad: Rect,
    mirror: bool,
}

impl DisplayTransform {
    /// Show a `frame_width × frame_height` frame stretched onto `quad`.
    #[must_use]
    pub fn new(frame_width: usize, frame_height: usize, quad: Rect, mirror: bool) -> Self {
        Self {
            frame_width: frame_width.max(1),
            frame_height: frame_height.max(1),
            quad,
            mirror,
        }
    }

    /// The largest aspect-preserving quad for the frame inside `region`,
    /// centred. The scale is the same on both axes.
    #[must_use]
    pub fn fit(frame_width: usize, frame_height: usize, region: Rect, mirror: bool) -> Self {
        let (fw, fh) = (frame_width.max(1) as f32, frame_height.max(1) as f32);
        let scale = (region.width / fw).min(region.height / fh);
        let (w, h) = (fw * scale, fh * scale);
        let quad = Rect::new(
            region.x + (region.width - w) / 2.0,
            region.y + (region.height - h) / 2.0,
            w,
            h,
        );
        Self::new(frame_width, frame_height, quad, mirror)
    }

    #[must_use]
    pub fn frame_size(&self) -> (usize, usize) {
        (self.frame_width, self.frame_height)
    }

    /// The displayed image quad in canvas pixels.
    #[must_use]
    pub fn quad(&self) -> Rect {
        self.quad
    }

    #[must_use]
    pub fn mirrored(&self) -> bool {
        self.mirror
    }

    /// Canvas pixels per frame pixel, `(x, y)`.
    #[must_use]
    pub fn scale(&self) -> (f32, f32) {
        (
            self.quad.width / self.frame_width as f32,
            self.quad.height / self.frame_height as f32,
        )
    }

    /// Frame pixel `(x, y)` → canvas pixel.
    #[must_use]
    pub fn map(&self, x: f32, y: f32) -> [f32; 2] {
        let (sx, sy) = self.scale();
        let fx = if self.mirror {
            self.frame_width as f32 - x
        } else {
            x
        };
        [self.quad.x + fx * sx, self.quad.y + y * sy]
    }

    /// Image-normalised `(x, y)` (a landmark, a box corner) → canvas pixel.
    #[must_use]
    pub fn map_normalized(&self, x: f32, y: f32) -> [f32; 2] {
        self.map(x * self.frame_width as f32, y * self.frame_height as f32)
    }

    /// Texture coordinates of the quad's corners in [`Rect::corners`] order
    /// (u right, v down the frame rows; row 0 is the frame's top row).
    #[must_use]
    pub fn uv_corners(&self) -> [[f32; 2]; 4] {
        let (l, r) = if self.mirror { (1.0, 0.0) } else { (0.0, 1.0) };
        [[l, 0.0], [r, 0.0], [r, 1.0], [l, 1.0]]
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    use super::*;

    #[test]
    fn fit_preserves_aspect_and_centres() {
        // 200 × 100 frame into a 400 × 400 region: 400 × 200, centred.
        let t = DisplayTransform::fit(200, 100, Rect::new(10.0, 20.0, 400.0, 400.0), false);
        assert_eq!(t.quad(), Rect::new(10.0, 120.0, 400.0, 200.0));
        assert_eq!(t.scale(), (2.0, 2.0));
    }

    #[test]
    fn pixels_map_corner_to_corner_and_mirror_flips_only_x() {
        let t = DisplayTransform::new(200, 100, Rect::new(10.0, 20.0, 400.0, 200.0), false);
        assert_eq!(t.map(0.0, 0.0), [10.0, 20.0]);
        assert_eq!(t.map(200.0, 100.0), [410.0, 220.0]);
        assert_eq!(t.map(50.0, 25.0), [110.0, 70.0]);
        assert_eq!(t.map_normalized(0.25, 0.25), [110.0, 70.0]);
        let m = DisplayTransform::new(200, 100, Rect::new(10.0, 20.0, 400.0, 200.0), true);
        assert_eq!(m.map(0.0, 0.0), [410.0, 20.0]);
        assert_eq!(m.map(50.0, 25.0), [310.0, 70.0]);
        assert_eq!(m.uv_corners()[0], [1.0, 0.0]);
        assert_eq!(t.uv_corners()[0], [0.0, 0.0]);
    }
}
