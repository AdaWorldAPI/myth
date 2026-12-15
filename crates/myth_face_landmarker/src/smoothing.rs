//! OneEuro landmark smoothing, as MediaPipe's `LandmarksSmoothingCalculator`
//! configures it for the Face Landmarker (FLDG:158-169, LSCU:187-304,
//! OEF:86-123, LPF:25-55).

use std::f64::consts::PI;

use crate::config::SmoothingConfig;
use crate::frame::Timestamp;
use crate::landmarks::Landmark;

/// `LowPassFilter`: state kept in `f32`, as in LPF.
#[derive(Clone, Copy, Debug, Default)]
struct LowPass {
    initialized: bool,
    raw: f32,
    stored: f32,
}

impl LowPass {
    /// `ApplyWithAlpha` (LPF:38-41, 25-36). An alpha outside `[0, 1]` is
    /// ignored by `SetAlpha` (LPF:49-55); here it cannot occur.
    fn apply(&mut self, value: f32, alpha: f32) -> f32 {
        let result = if self.initialized {
            // `alpha_ * value + (1.0 - alpha_) * stored_value_`: the first
            // product is float, the `1.0` literal makes the rest double.
            (f64::from(alpha * value) + (1.0 - f64::from(alpha)) * f64::from(self.stored)) as f32
        } else {
            self.initialized = true;
            value
        };
        self.raw = value;
        self.stored = result;
        result
    }
}

/// `OneEuroFilter` with `use_filtered_derivative = false` (OEFH:53, 80) and
/// `last_time_` starting at −1 (OEF:30-31, 55-61).
#[derive(Clone, Copy, Debug)]
struct OneEuro {
    frequency: f64,
    min_cutoff: f64,
    beta: f64,
    derivate_cutoff: f64,
    x: LowPass,
    dx: LowPass,
    last_time: i64,
}

impl OneEuro {
    fn new(c: &SmoothingConfig) -> Self {
        Self {
            frequency: c.frequency,
            min_cutoff: c.min_cutoff,
            beta: c.beta,
            derivate_cutoff: c.derivate_cutoff,
            x: LowPass::default(),
            dx: LowPass::default(),
            last_time: -1,
        }
    }

    fn alpha(&self, cutoff: f64) -> f64 {
        let te = 1.0 / self.frequency;
        let tau = 1.0 / (2.0 * PI * cutoff);
        1.0 / (1.0 + tau / te)
    }

    /// OEF:86-117.
    fn apply(&mut self, t_ns: i64, value: f32, value_scale: f32) -> f32 {
        if self.last_time >= t_ns {
            return value;
        }
        if self.last_time != 0 && t_ns != 0 {
            self.frequency = 1.0 / ((t_ns - self.last_time) as f64 * 1e-9);
        }
        self.last_time = t_ns;
        let dvalue = if self.x.initialized {
            (f64::from(value) - f64::from(self.x.raw)) * f64::from(value_scale) * self.frequency
        } else {
            0.0
        };
        let edvalue = self
            .dx
            .apply(dvalue as f32, self.alpha(self.derivate_cutoff) as f32);
        let cutoff = self.min_cutoff + self.beta * f64::from(edvalue).abs();
        self.x.apply(value, self.alpha(cutoff) as f32)
    }
}

/// Per-face OneEuro smoother over all landmarks and axes.
#[derive(Clone, Debug)]
pub struct LandmarkSmoother {
    config: SmoothingConfig,
    filters: Vec<[OneEuro; 3]>,
    image_size: Option<(usize, usize)>,
}

impl LandmarkSmoother {
    #[must_use]
    pub fn new(config: SmoothingConfig) -> Self {
        Self {
            config,
            filters: Vec::new(),
            image_size: None,
        }
    }

    /// Forget all state (missing landmarks, LSC:60-65; explicit invalidation).
    pub fn reset(&mut self) {
        self.filters.clear();
        self.image_size = None;
    }

    /// Smooth image-normalised landmarks at `t` for a `w × h` frame. The
    /// filter resets when the frame size changes (LSC:78-80). Landmarks are
    /// filtered in pixels (`x·W, y·H, z·W`, LSCU:308-332) with
    /// `value_scale = 1 / object_scale` (LSCU:51-68, 229-241).
    #[allow(clippy::many_single_char_names)]
    pub fn apply(
        &mut self,
        landmarks: &[Landmark],
        t: Timestamp,
        w: usize,
        h: usize,
    ) -> Vec<Landmark> {
        if self.image_size != Some((w, h)) {
            self.filters.clear();
            self.image_size = Some((w, h));
        }
        if landmarks.is_empty() {
            self.filters.clear();
            return Vec::new();
        }
        let (wf, hf) = (w as f32, h as f32);
        let px: Vec<[f32; 3]> = landmarks
            .iter()
            .map(|l| [l.x * wf, l.y * hf, l.z * wf])
            .collect();
        let mut value_scale = 1.0f32;
        if !self.config.disable_value_scaling {
            let (mut x0, mut x1, mut y0, mut y1) = (
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
            );
            for p in &px {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                y0 = y0.min(p[1]);
                y1 = y1.max(p[1]);
            }
            // LSCU:64-67 as written (f32 sum, then halve).
            #[allow(clippy::manual_midpoint)]
            let object_scale = ((x1 - x0) + (y1 - y0)) / 2.0;
            if object_scale < self.config.min_allowed_object_scale {
                return landmarks.to_vec();
            }
            value_scale = 1.0 / object_scale;
        }
        if self.filters.len() != px.len() {
            let f = OneEuro::new(&self.config);
            self.filters = vec![[f; 3]; px.len()];
        }
        let t_ns = i64::try_from(t.ns()).unwrap_or(i64::MAX);
        px.iter()
            .zip(self.filters.iter_mut())
            .map(|(p, f)| {
                let x = f[0].apply(t_ns, p[0], value_scale);
                let y = f[1].apply(t_ns, p[1], value_scale);
                let z = f[2].apply(t_ns, p[2], value_scale);
                Landmark {
                    x: x / wf,
                    y: y / hf,
                    z: z / wf,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    use super::*;

    fn face(dx: f32) -> Vec<Landmark> {
        vec![
            Landmark {
                x: 0.4 + dx,
                y: 0.4,
                z: 0.0,
            },
            Landmark {
                x: 0.6 + dx,
                y: 0.6,
                z: 0.01,
            },
        ]
    }

    /// Equal up to the normalised → pixel → normalised round trip
    /// (LSCU:308-332 converts both ways, so MediaPipe rounds the same).
    fn same(a: &[Landmark], b: &[Landmark]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b).all(|(p, q)| {
                (p.x - q.x).abs() < 1e-6 && (p.y - q.y).abs() < 1e-6 && (p.z - q.z).abs() < 1e-6
            })
    }

    #[test]
    fn first_sample_passes_through_and_static_input_stays_put() {
        let mut s = LandmarkSmoother::new(SmoothingConfig::default());
        let a = s.apply(&face(0.0), Timestamp(33_000_000), 100, 100);
        assert!(same(&a, &face(0.0)));
        let b = s.apply(&face(0.0), Timestamp(66_000_000), 100, 100);
        for (p, q) in a.iter().zip(&b) {
            assert!((p.x - q.x).abs() < 1e-6 && (p.y - q.y).abs() < 1e-6);
        }
    }

    #[test]
    fn slow_motion_is_damped_and_fast_motion_follows() {
        // Near-static alpha is small at 30 Hz (FLDG:160-167): a 0.05 px step
        // on a 20 px face moves the output by a fraction of it; a 20 px jump
        // is followed closely.
        let mut s = LandmarkSmoother::new(SmoothingConfig::default());
        let dt = 33_333_333u64;
        s.apply(&face(0.0), Timestamp(dt), 100, 100);
        let slow = s.apply(&face(0.0005), Timestamp(2 * dt), 100, 100);
        let moved = (slow[0].x - 0.4) * 100.0;
        assert!(
            moved > 0.0 && moved < 0.5 * 0.05,
            "slow step moved {moved} px"
        );
        let mut s = LandmarkSmoother::new(SmoothingConfig::default());
        s.apply(&face(0.0), Timestamp(dt), 100, 100);
        let fast = s.apply(&face(0.2), Timestamp(2 * dt), 100, 100);
        let moved = (fast[0].x - 0.4) * 100.0;
        assert!(moved > 0.8 * 20.0, "fast jump moved {moved} px of 20");
    }

    #[test]
    fn a_frame_size_change_or_empty_input_resets() {
        let mut s = LandmarkSmoother::new(SmoothingConfig::default());
        s.apply(&face(0.0), Timestamp(1_000), 100, 100);
        // New size: the first sample passes through unchanged.
        assert!(same(
            &s.apply(&face(0.1), Timestamp(2_000), 200, 100),
            &face(0.1)
        ));
        assert_eq!(s.apply(&[], Timestamp(3_000), 200, 100).len(), 0);
        assert!(same(
            &s.apply(&face(0.3), Timestamp(4_000), 200, 100),
            &face(0.3)
        ));
    }

    #[test]
    fn non_increasing_time_returns_the_input() {
        let mut s = LandmarkSmoother::new(SmoothingConfig::default());
        s.apply(&face(0.0), Timestamp(10_000), 100, 100);
        assert!(same(
            &s.apply(&face(0.2), Timestamp(10_000), 100, 100),
            &face(0.2)
        ));
    }
}
