//! Input frames: 8-bit RGB, row stride in bytes, plus a timestamp in
//! nanoseconds for the stream modes.

use std::fmt;

/// A borrowed RGB8 frame (`R, G, B` per pixel, rows `stride` bytes apart).
#[derive(Clone, Copy)]
pub struct RgbFrame<'a> {
    width: usize,
    height: usize,
    stride: usize,
    data: &'a [u8],
}

impl<'a> RgbFrame<'a> {
    /// Wrap `data`. Every row must hold `3 · width` bytes at `stride` spacing.
    pub fn new(
        width: usize,
        height: usize,
        stride: usize,
        data: &'a [u8],
    ) -> Result<Self, FrameError> {
        if width == 0 || height == 0 {
            return Err(FrameError::Empty);
        }
        let row = width.checked_mul(3).ok_or(FrameError::TooLarge)?;
        if stride < row {
            return Err(FrameError::Stride { stride, row });
        }
        let need = stride
            .checked_mul(height - 1)
            .and_then(|n| n.checked_add(row))
            .ok_or(FrameError::TooLarge)?;
        // Coordinates are carried in f32 and i32 downstream.
        if width > (1 << 24) || height > (1 << 24) {
            return Err(FrameError::TooLarge);
        }
        if data.len() < need {
            return Err(FrameError::Truncated {
                need,
                got: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            stride,
            data,
        })
    }

    /// Tightly packed rows (`stride = 3 · width`).
    pub fn packed(width: usize, height: usize, data: &'a [u8]) -> Result<Self, FrameError> {
        Self::new(width, height, width.saturating_mul(3), data)
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    #[must_use]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The pixel at `(x, y)`; both must be in range.
    #[inline]
    #[must_use]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let o = y * self.stride + 3 * x;
        [self.data[o], self.data[o + 1], self.data[o + 2]]
    }
}

impl fmt::Debug for RgbFrame<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RgbFrame({}x{}, stride {})",
            self.width, self.height, self.stride
        )
    }
}

/// An owned RGB8 frame, for queueing (live-stream input).
#[derive(Clone, PartialEq, Eq)]
pub struct OwnedRgbFrame {
    width: usize,
    height: usize,
    stride: usize,
    data: Vec<u8>,
}

impl OwnedRgbFrame {
    pub fn new(
        width: usize,
        height: usize,
        stride: usize,
        data: Vec<u8>,
    ) -> Result<Self, FrameError> {
        RgbFrame::new(width, height, stride, &data)?;
        Ok(Self {
            width,
            height,
            stride,
            data,
        })
    }

    /// The borrowed view (validated at construction).
    #[must_use]
    pub fn as_frame(&self) -> RgbFrame<'_> {
        RgbFrame {
            width: self.width,
            height: self.height,
            stride: self.stride,
            data: &self.data,
        }
    }
}

impl fmt::Debug for OwnedRgbFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "OwnedRgbFrame({}x{}, stride {})",
            self.width, self.height, self.stride
        )
    }
}

/// Why a frame was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameError {
    Empty,
    TooLarge,
    Stride { stride: usize, row: usize },
    Truncated { need: usize, got: usize },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for FrameError {}

/// A frame timestamp in nanoseconds. Stream modes require it to increase
/// strictly from frame to frame (FLH:154-155, 168-169).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Timestamp(pub u64);

impl Timestamp {
    #[must_use]
    pub const fn from_ns(ns: u64) -> Self {
        Self(ns)
    }

    #[must_use]
    pub const fn ns(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_validated() {
        let d = vec![0u8; 2 * 8 + 6];
        assert!(RgbFrame::new(2, 3, 8, &d).is_ok());
        assert_eq!(
            RgbFrame::new(2, 3, 5, &d).unwrap_err(),
            FrameError::Stride { stride: 5, row: 6 }
        );
        assert_eq!(
            RgbFrame::new(2, 4, 8, &d).unwrap_err(),
            FrameError::Truncated { need: 30, got: 22 }
        );
        assert_eq!(RgbFrame::new(0, 4, 8, &d).unwrap_err(), FrameError::Empty);
        let mut px = vec![0u8; 12];
        px[6..9].copy_from_slice(&[1, 2, 3]);
        let f = RgbFrame::packed(2, 2, &px).unwrap();
        assert_eq!(f.pixel(0, 1), [1, 2, 3]);
        let o = OwnedRgbFrame::new(2, 2, 6, px).unwrap();
        assert_eq!(o.as_frame().pixel(0, 1), [1, 2, 3]);
    }
}
