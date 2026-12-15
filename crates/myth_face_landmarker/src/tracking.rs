//! Stream-mode bookkeeping: rect association against fresh detections, and
//! the latest-wins input slot.

use std::fmt;

use crate::frame::Timestamp;
use crate::geometry::{NormRect, iou};

/// Where a face's ROI came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoiSource {
    /// This frame's detector (detection → rect, FDG:438-445).
    Detection,
    /// The previous frame's landmarks (`FACE_RECTS_NEXT_FRAME`, FLDG:347-372).
    Tracking,
}

/// A candidate ROI and its origin; `detection` is the index into the frame's
/// detections when it came from the detector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub rect: NormRect,
    pub source: RoiSource,
    pub detection: Option<usize>,
}

/// `AssociationNormRectCalculator` (ASSOC:128-202, ASSOCNR:62-65) with the
/// previous rects as input 0 and the detector rects as input 1: the first
/// non-empty list seeds the result (its later elements de-duplicated against
/// the earlier ones), then every element of the next list removes each
/// result element whose axis-aligned IoU with it is `> threshold` and is
/// appended. Rotation is ignored (RU:37-41).
#[must_use]
pub fn associate(
    previous: &[NormRect],
    detected: &[NormRect],
    min_similarity_threshold: f32,
) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = Vec::new();
    let add = |out: &mut Vec<Candidate>, c: Candidate| {
        let r = c.rect.axis_aligned();
        out.retain(|e| iou(r, e.rect.axis_aligned()) <= min_similarity_threshold);
        out.push(c);
    };
    let prev = previous.iter().map(|&rect| Candidate {
        rect,
        source: RoiSource::Tracking,
        detection: None,
    });
    let det = detected.iter().enumerate().map(|(i, &rect)| Candidate {
        rect,
        source: RoiSource::Detection,
        detection: Some(i),
    });
    let mut lists: Vec<Vec<Candidate>> = vec![prev.collect(), det.collect()];
    lists.retain(|l| !l.is_empty());
    for (k, list) in lists.into_iter().enumerate() {
        for (j, c) in list.into_iter().enumerate() {
            if k == 0 && j == 0 {
                out.push(c);
            } else {
                add(&mut out, c);
            }
        }
    }
    out
}

/// A frame offered out of order.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct OutOfOrder {
    /// The newest timestamp already accepted.
    pub latest: Timestamp,
    pub offered: Timestamp,
}

impl fmt::Debug for OutOfOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "frame at {} ns is not newer than the latest accepted frame at {} ns",
            self.offered.ns(),
            self.latest.ns()
        )
    }
}

impl fmt::Display for OutOfOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for OutOfOrder {}

/// A one-deep latest-wins input slot (the LIVE_STREAM `FlowLimiter` role,
/// FL:98-101): a newer frame replaces one not yet taken; an offer that is
/// not strictly newer than every frame accepted before is refused, so frames
/// are never processed out of order.
#[derive(Debug)]
pub struct LatestFrameSlot<F> {
    pending: Option<(Timestamp, F)>,
    latest: Option<Timestamp>,
    superseded: u64,
}

impl<F> Default for LatestFrameSlot<F> {
    fn default() -> Self {
        Self {
            pending: None,
            latest: None,
            superseded: 0,
        }
    }
}

impl<F> LatestFrameSlot<F> {
    /// Offer a frame. Returns the timestamp of the pending frame it
    /// superseded, if any.
    pub fn offer(&mut self, t: Timestamp, frame: F) -> Result<Option<Timestamp>, OutOfOrder> {
        if let Some(latest) = self.latest
            && t <= latest
        {
            return Err(OutOfOrder { latest, offered: t });
        }
        self.latest = Some(t);
        let dropped = self.pending.replace((t, frame)).map(|(old, _)| old);
        if dropped.is_some() {
            self.superseded += 1;
        }
        Ok(dropped)
    }

    /// Take the newest pending frame.
    pub fn take(&mut self) -> Option<(Timestamp, F)> {
        self.pending.take()
    }

    /// Whether a frame is waiting.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// How many offered frames were replaced before being taken.
    #[must_use]
    pub fn superseded(&self) -> u64 {
        self.superseded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(x: f32, y: f32, s: f32) -> NormRect {
        NormRect {
            x_center: x,
            y_center: y,
            width: s,
            height: s,
            rotation: 0.3,
        }
    }

    #[test]
    fn detections_replace_overlapping_tracks_and_are_appended() {
        let prev = [r(0.2, 0.2, 0.2), r(0.7, 0.7, 0.2)];
        let det = [r(0.21, 0.2, 0.2), r(0.5, 0.2, 0.1)];
        let out = associate(&prev, &det, 0.5);
        let src: Vec<_> = out.iter().map(|c| (c.source, c.detection)).collect();
        assert_eq!(
            src,
            vec![
                (RoiSource::Tracking, None),
                (RoiSource::Detection, Some(0)),
                (RoiSource::Detection, Some(1)),
            ]
        );
        assert_eq!(out[0].rect, prev[1]);
        // Below the threshold both survive.
        let out = associate(&prev, &det, 0.99);
        assert_eq!(out.len(), 4);
        // Only detections, or only tracks.
        assert_eq!(associate(&[], &det, 0.5).len(), 2);
        assert_eq!(associate(&prev, &[], 0.5).len(), 2);
        assert_eq!(associate(&[], &[], 0.5).len(), 0);
    }

    #[test]
    fn the_first_list_is_deduplicated_against_itself() {
        let prev = [r(0.2, 0.2, 0.2), r(0.2, 0.2, 0.2)];
        assert_eq!(associate(&prev, &[], 0.5).len(), 1);
    }

    #[test]
    fn latest_wins_and_order_is_enforced() {
        let mut s = LatestFrameSlot::default();
        assert_eq!(s.offer(Timestamp(10), 'a'), Ok(None));
        assert_eq!(s.offer(Timestamp(20), 'b'), Ok(Some(Timestamp(10))));
        assert_eq!(s.superseded(), 1);
        assert_eq!(
            s.offer(Timestamp(20), 'c'),
            Err(OutOfOrder {
                latest: Timestamp(20),
                offered: Timestamp(20)
            })
        );
        assert_eq!(
            s.offer(Timestamp(15), 'c').unwrap_err().latest,
            Timestamp(20)
        );
        assert_eq!(s.take(), Some((Timestamp(20), 'b')));
        assert!(!s.is_pending());
        // Even after the slot drained, an older frame stays refused.
        assert!(s.offer(Timestamp(19), 'd').is_err());
        assert_eq!(s.offer(Timestamp(21), 'e'), Ok(None));
    }
}
