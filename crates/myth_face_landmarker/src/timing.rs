//! Per-frame stage timings in nanoseconds, labelled with the execution policy.

use std::fmt;

use web_time::Instant;

use crate::policy::ExecutionPolicy;

/// Wall-clock nanoseconds spent per stage on one frame.
///
/// * `preprocess_ns`: every crop/resample and tensor encoding (the detector
///   letterbox and each face's landmark crop).
/// * `detection_ns`: detector inference + decoding, NMS, projection, ROIs.
/// * `landmarks_ns`: landmark inference + projection, presence, next ROI,
///   summed over faces.
/// * `blendshapes_ns`: gather + Blendshape V2 inference, summed over faces.
/// * `total_ns`: the whole call (includes smoothing and bookkeeping).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct FrameTimings {
    /// The lane the neural stages ran on.
    pub policy: ExecutionPolicy,
    pub preprocess_ns: u64,
    pub detection_ns: u64,
    pub landmarks_ns: u64,
    pub blendshapes_ns: u64,
    pub total_ns: u64,
}

impl FrameTimings {
    #[must_use]
    pub fn new(policy: ExecutionPolicy) -> Self {
        Self {
            policy,
            preprocess_ns: 0,
            detection_ns: 0,
            landmarks_ns: 0,
            blendshapes_ns: 0,
            total_ns: 0,
        }
    }
}

impl fmt::Debug for FrameTimings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] preprocess {} ns, detection {} ns, landmarks {} ns, blendshapes {} ns, total {} ns",
            self.policy.label(),
            self.preprocess_ns,
            self.detection_ns,
            self.landmarks_ns,
            self.blendshapes_ns,
            self.total_ns
        )
    }
}

impl fmt::Display for FrameTimings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Nanoseconds since `t`, saturating.
pub(crate) fn ns_since(t: Instant) -> u64 {
    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timings_are_labelled_with_the_policy_and_in_ns() {
        let t = FrameTimings::new(ExecutionPolicy::Oracle);
        let s = format!("{t}");
        assert!(s.starts_with("[oracle]"), "{s}");
        assert!(s.contains(" ns") && !s.contains("ms"), "{s}");
    }
}
