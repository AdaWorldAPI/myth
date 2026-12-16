//! The frame seam: where the witness gets its frames.
//!
//! * [`StillImage`]: one recorded frame, served once, no timestamp (IMAGE
//!   mode), deterministic.
//! * `camera::BrowserCamera` (wasm32 only): live frames from the browser
//!   camera, each with a strictly increasing [`Timestamp`] from
//!   [`StreamClock`] (VIDEO / LIVE_STREAM mode).
//!
//! Both implement [`FrameSource`]; nothing else in the overlay changes.

use std::fmt;

use myth_face_landmarker::{FrameError, OwnedRgbFrame, RgbFrame, Timestamp};

/// One frame handed to the landmarker.
#[derive(Clone, Debug)]
pub struct SourceFrame {
    pub frame: OwnedRgbFrame,
    /// `None` for an independent still (IMAGE mode).
    pub timestamp: Option<Timestamp>,
}

/// A supplier of frames.
pub trait FrameSource {
    /// The next frame, or `None` when the source has nothing new.
    fn next_frame(&mut self) -> Option<SourceFrame>;
}

/// Why a still image could not be read.
#[derive(Clone, PartialEq, Eq)]
pub enum FrameSourceError {
    /// Not a binary PPM (P6, maxval 255).
    NotPpm(String),
    Frame(FrameError),
}

impl fmt::Debug for FrameSourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPpm(m) => write!(f, "not a binary PPM (P6, maxval 255): {m}"),
            Self::Frame(e) => write!(f, "frame: {e}"),
        }
    }
}

impl fmt::Display for FrameSourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for FrameSourceError {}

impl From<FrameError> for FrameSourceError {
    fn from(e: FrameError) -> Self {
        Self::Frame(e)
    }
}

/// One recorded RGB8 frame, served once.
#[derive(Clone)]
pub struct StillImage {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
    served: bool,
}

impl fmt::Debug for StillImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StillImage({}x{})", self.width, self.height)
    }
}

impl StillImage {
    /// Tightly packed RGB8 rows.
    pub fn from_rgb(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self, FrameSourceError> {
        RgbFrame::packed(width, height, &rgb)?;
        Ok(Self {
            width,
            height,
            rgb,
            served: false,
        })
    }

    /// A binary PPM (P6, maxval 255), comments allowed in the header.
    pub fn from_ppm(bytes: &[u8]) -> Result<Self, FrameSourceError> {
        let bad = |m: &str| FrameSourceError::NotPpm(m.to_owned());
        let mut fields: Vec<&[u8]> = Vec::with_capacity(4);
        let mut i = 0;
        while fields.len() < 4 {
            let b = *bytes.get(i).ok_or_else(|| bad("truncated header"))?;
            if b.is_ascii_whitespace() {
                i += 1;
            } else if b == b'#' {
                while bytes.get(i).is_some_and(|&c| c != b'\n') {
                    i += 1;
                }
            } else {
                let s = i;
                while bytes.get(i).is_some_and(|c| !c.is_ascii_whitespace()) {
                    i += 1;
                }
                fields.push(&bytes[s..i]);
            }
        }
        if fields[0] != b"P6" {
            return Err(bad("magic is not P6"));
        }
        let num = |f: &[u8]| -> Result<usize, FrameSourceError> {
            std::str::from_utf8(f)
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| bad("header number"))
        };
        let (w, h, max) = (num(fields[1])?, num(fields[2])?, num(fields[3])?);
        if max != 255 {
            return Err(bad("maxval is not 255"));
        }
        // Exactly one whitespace byte separates the header from the raster.
        let start = i + 1;
        let len = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| bad("size overflow"))?;
        let raster = bytes
            .get(start..start + len)
            .ok_or_else(|| bad("truncated raster"))?;
        Self::from_rgb(w, h, raster.to_vec())
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// The pixels as a borrowed frame (validated at construction).
    #[must_use]
    pub fn as_frame(&self) -> RgbFrame<'_> {
        RgbFrame::packed(self.width, self.height, &self.rgb)
            .unwrap_or_else(|_| unreachable!("validated at construction"))
    }

    /// RGBA8 copy for a display texture (alpha 255).
    #[must_use]
    pub fn to_rgba(&self) -> Vec<u8> {
        rgb_to_rgba(&self.as_frame())
    }
}

impl FrameSource for StillImage {
    fn next_frame(&mut self) -> Option<SourceFrame> {
        if self.served {
            return None;
        }
        self.served = true;
        let frame = OwnedRgbFrame::new(self.width, self.height, self.width * 3, self.rgb.clone())
            .unwrap_or_else(|_| unreachable!("validated at construction"));
        Some(SourceFrame {
            frame,
            timestamp: None,
        })
    }
}

/// RGB8 frame → tightly packed RGBA8 (alpha 255), rows top to bottom.
#[must_use]
pub fn rgb_to_rgba(frame: &RgbFrame<'_>) -> Vec<u8> {
    let (w, h) = (frame.width(), frame.height());
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let p = frame.pixel(x, y);
            out.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
    }
    out
}

/// Tightly packed RGBA8 (rows top to bottom, as a 2D canvas returns them) →
/// an owned RGB8 frame for the landmarker. Alpha is dropped, not composited:
/// camera frames are opaque.
pub fn rgba_to_rgb(
    width: usize,
    height: usize,
    rgba: &[u8],
) -> Result<OwnedRgbFrame, FrameSourceError> {
    let px = width
        .checked_mul(height)
        .ok_or(FrameSourceError::Frame(FrameError::TooLarge))?;
    let need = px
        .checked_mul(4)
        .ok_or(FrameSourceError::Frame(FrameError::TooLarge))?;
    if rgba.len() != need {
        return Err(FrameSourceError::Frame(FrameError::Truncated {
            need,
            got: rgba.len(),
        }));
    }
    let mut rgb = Vec::with_capacity(px * 3);
    for p in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&p[..3]);
    }
    Ok(OwnedRgbFrame::new(width, height, width * 3, rgb)?)
}

/// Turns a source clock (nanoseconds, possibly coarse or repeating) into the
/// strictly increasing timestamps the stream modes require: a reading not
/// newer than the last stamp becomes the last stamp + 1 ns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamClock {
    last: Option<Timestamp>,
}

impl StreamClock {
    #[must_use]
    pub const fn new() -> Self {
        Self { last: None }
    }

    /// The stamp for a frame read at `now_ns`.
    pub fn stamp(&mut self, now_ns: u64) -> Timestamp {
        let ns = match self.last {
            Some(last) if now_ns <= last.ns() => last.ns().saturating_add(1),
            _ => now_ns,
        };
        let t = Timestamp::from_ns(ns);
        self.last = Some(t);
        t
    }

    /// The last stamp handed out.
    #[must_use]
    pub const fn last(&self) -> Option<Timestamp> {
        self.last
    }
}

/// A `DOMHighResTimeStamp` (milliseconds as `f64`, e.g. `performance.now()`)
/// → whole nanoseconds; negative or non-finite readings become 0.
#[must_use]
pub fn dom_time_to_ns(ms: f64) -> u64 {
    if ms.is_finite() && ms > 0.0 {
        // Saturating float → int cast: readings beyond u64 clamp.
        (ms * 1_000_000.0).round() as u64
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppm_is_read_and_served_once() {
        let mut ppm = b"P6\n# c\n2 1\n255\n".to_vec();
        ppm.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        let mut s = StillImage::from_ppm(&ppm).unwrap();
        assert_eq!((s.width(), s.height()), (2, 1));
        assert_eq!(s.as_frame().pixel(1, 0), [4, 5, 6]);
        assert_eq!(s.to_rgba(), vec![1, 2, 3, 255, 4, 5, 6, 255]);
        let f = s.next_frame().unwrap();
        assert_eq!(f.timestamp, None);
        assert_eq!(f.frame.as_frame().pixel(0, 0), [1, 2, 3]);
        assert!(s.next_frame().is_none());
        assert!(matches!(
            StillImage::from_ppm(b"P3\n1 1\n255\n\0\0\0"),
            Err(FrameSourceError::NotPpm(_))
        ));
        assert!(matches!(
            StillImage::from_ppm(b"P6\n2 2\n255\n\0\0\0"),
            Err(FrameSourceError::NotPpm(_))
        ));
    }

    #[test]
    fn rgba_rows_become_an_rgb_frame() {
        let rgba = [1, 2, 3, 255, 4, 5, 6, 0, 7, 8, 9, 128, 10, 11, 12, 255];
        let f = rgba_to_rgb(2, 2, &rgba).unwrap();
        let f = f.as_frame();
        assert_eq!((f.width(), f.height(), f.stride()), (2, 2, 6));
        assert_eq!(f.pixel(1, 0), [4, 5, 6]);
        assert_eq!(f.pixel(0, 1), [7, 8, 9]);
        assert_eq!(
            rgba_to_rgb(2, 2, &rgba[..12]),
            Err(FrameSourceError::Frame(FrameError::Truncated {
                need: 16,
                got: 12
            }))
        );
        assert!(matches!(
            rgba_to_rgb(0, 2, &[]),
            Err(FrameSourceError::Frame(FrameError::Empty))
        ));
    }

    #[test]
    fn stream_clock_is_strictly_increasing() {
        let mut c = StreamClock::new();
        assert_eq!(c.last(), None);
        assert_eq!(c.stamp(1_000).ns(), 1_000);
        // A repeated or earlier reading still moves forward.
        assert_eq!(c.stamp(1_000).ns(), 1_001);
        assert_eq!(c.stamp(500).ns(), 1_002);
        assert_eq!(c.stamp(2_000).ns(), 2_000);
        assert_eq!(c.last(), Some(Timestamp::from_ns(2_000)));
    }

    #[test]
    fn dom_times_become_nanoseconds() {
        assert_eq!(dom_time_to_ns(16.5), 16_500_000);
        assert_eq!(dom_time_to_ns(0.000_001), 1);
        assert_eq!(dom_time_to_ns(-1.0), 0);
        assert_eq!(dom_time_to_ns(f64::NAN), 0);
        assert_eq!(dom_time_to_ns(f64::INFINITY), 0);
    }
}
