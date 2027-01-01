//! Where the eyes look, seen from the camera.
//!
//! ```text
//! iris against the middle of its eye corners   how far the eyes are turned
//! head pose                                    what the head adds
//!                                          ->  Gaze { 0, 0 } looks into the camera
//! ```
//!
//! # Why the weights are not geometry
//!
//! With a ball for an eye the weights would follow from its size. The
//! landmarker reports less than that: about half of the iris movement a turned
//! head needs, and a quarter of the movement up and down. The weights were
//! therefore fitted to the shipped head, drawn with known eyes and head for two
//! cameras and read by the landmarker (float16/1), 464 pictures.
//! The two cameras agree on them.
//!
//! A third camera, a wide one close to the face, was only used to test them:
//! 144 pictures with the head turned up to 22°. In 12 % the gaze could not be
//! read. The others, against the middle of this head's looks into the camera
//! ([`Gaze::against`]; without that, almost none of those looks is found):
//!
//! | rendered head | |
//! |---|---|
//! | error sideways, and up or down | 6° and 5° |
//! | looks into the camera, and counted so | 84 % |
//! | 8° to 15° beside it, and counted as into it | 36 % |
//! | more than 15° beside it, and counted as into it | 13 % |
//!
//! Tilting the head by up to 30° changes the errors by less than 1°.
//!
//! That is one head without a skin texture. No recording of a real person with
//! a known gaze has tested it yet.
//!
//! Where the face is in the picture needs no term of its own: a face beside
//! the middle is seen from the side, and the head pose shows that already.
//!
//! # What it cannot say
//!
//! * Looking into the camera is not eye contact: the other's eyes are on the
//!   screen, beside the camera.
//! * Up and down is weak. Which iris height is level differs between faces and
//!   may be off by more than the limit. One reading of the person looking into
//!   the camera removes that; see [`Gaze::against`].
//! * A small look away, below about 10°, may pass for the camera.

use glam::{Quat, Vec2};
use myth_face_landmarker::topology::{self, SubjectSide};
use myth_face_landmarker::{Landmark, SubjectSide::Left, SubjectSide::Right};

use crate::avatar::{AvatarPose, MEASURES, camera};

/// Radius of an eyeball in centimetres, as in the shipped head.
const EYEBALL: f32 = 1.2;
/// Degrees of gaze per degree the iris and the head show. Fitted; see the module.
const SIDEWAYS: [f32; 2] = [1.25, 0.52];
const UPWARD: [f32; 2] = [2.28, 0.18];
/// How far above the middle of its corners an iris looks level, in degrees of
/// the eyeball. The median of 23 generated clips; the shipped head has 5.
const LEVEL: f32 = 11.0;
/// Beyond this the head hides too much of an eye (as [`AvatarPose::degrees`]
/// reads it: sideways, up or down).
const TURNED: [f32; 2] = [35.0, 30.0];
/// An eye less open than this share of its width counts as closed.
const OPEN: f32 = 0.16;
/// Into the camera: up to this far beside it, and how much farther one that
/// was there may wander before it counts as gone.
const CAMERA: [f32; 2] = [8.0, 10.0];
const HOLD: f32 = 1.4;

/// The angle between where the eyes look and the camera, in degrees, to the
/// subject's left and up. A tilted head tilts these two directions with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaze {
    pub left: f32,
    pub up: f32,
}

impl Gaze {
    /// The gaze in a `width × height` frame. `None` when an eye is closed or the
    /// head is turned too far, and that is not the same as looking away.
    #[must_use]
    pub fn read(
        landmarks: &[Landmark],
        pose: &AvatarPose,
        width: usize,
        height: usize,
    ) -> Option<Self> {
        let at = |i: usize| landmarks.get(i).map(|l| camera(l, width, height));
        // Everything is taken as if the head were upright: the weights were fitted
        // so, and where an iris rests belongs to the face and tilts with it.
        let upright = Quat::from_rotation_z(pose.degrees()[2].to_radians());
        let [yaw, pitch, _] = AvatarPose {
            rotation: upright * pose.rotation,
            ..*pose
        }
        .degrees();
        if !(yaw.abs() <= TURNED[0] && pitch.abs() <= TURNED[1]) {
            return None;
        }
        let mut iris = Vec2::ZERO;
        for (side, [outer, inner], lids) in [
            (Left, [263, 362], MEASURES[2].1),
            (Right, [33, 133], MEASURES[3].1),
        ] {
            let (outer, inner) = (at(outer)?, at(inner)?);
            let mut open = 0.0;
            for &(_, [upper, lower]) in lids {
                open += at(upper)?.distance(at(lower)?) / lids.len() as f32;
            }
            if open.is_nan() || open < OPEN * outer.distance(inner) {
                return None;
            }
            let middle = (outer + inner) / 2.0;
            iris += (upright * (at(centre(side))? - middle)).truncate() / 2.0;
        }
        let turned = iris / (EYEBALL * pose.scale);
        // Before the clamp, which would make a number of what is none.
        if !turned.is_finite() {
            return None;
        }
        let turned = turned.clamp(Vec2::NEG_ONE, Vec2::ONE);
        let sum = |w: [f32; 2], iris: f32, head: f32| w[0] * iris + w[1] * head;
        Some(Self {
            left: sum(SIDEWAYS, turned.x.asin().to_degrees(), yaw),
            up: sum(UPWARD, turned.y.asin().to_degrees() - LEVEL, pitch),
        })
    }

    /// This gaze measured from `reference`: a reading of the same person
    /// looking into the camera, or at any other place that should count as 0.
    #[must_use]
    pub fn against(self, reference: Self) -> Self {
        Self {
            left: self.left - reference.left,
            up: self.up - reference.up,
        }
    }

    /// Whether this counts as looking into the camera (or at the place of
    /// [`Self::against`]). `already`: it did a moment ago, and then a little
    /// more is allowed, so that the answer does not flicker at the limit.
    #[must_use]
    pub fn into_camera(self, already: bool) -> bool {
        self.within(CAMERA, already)
    }

    fn within(self, limit: [f32; 2], already: bool) -> bool {
        let far = (self.left / limit[0]).hypot(self.up / limit[1]);
        far <= if already { HOLD } else { 1.0 }
    }
}

/// Degrees per second the place may move by at first, and from then on. Chosen: a wrong start is made good within
/// seconds, and half a minute of looking elsewhere moves it by less than the limit.
const FINDS: f32 = 10.0;
const FOLLOWS: f32 = 0.15;
/// How many times its usual scatter a gaze may be off, and how much wider than [`CAMERA`] that may make the limit.
/// Glasses with reflections and a small face in a wide picture make the reading jump.
const SCATTER: f32 = 2.5;
const WIDEST: f32 = 2.0;
/// Longer than this between two readings is a pause.
const PAUSE_S: f32 = 0.5;

/// The place somebody looks at most of the time: the face on the page, wherever the camera is.
///
/// One reading says little about it. It may be a jump of the eyes, and who clicks looks at what they click. So
/// this is the running median of all of them, which a look elsewhere hardly moves.
#[derive(Clone, Copy, Debug, Default)]
pub struct Place {
    at: Option<Gaze>,
    /// The median distance from it, sideways and up or down.
    scatter: [f32; 2],
    seconds: f32,
    there: bool,
}

impl Place {
    /// Begins at this reading.
    #[must_use]
    pub fn beginning(at: Gaze) -> Self {
        Self {
            at: Some(at),
            ..Self::default()
        }
    }

    /// Another reading, so many seconds after the last one. Gives it measured from the place, and whether it is
    /// there.
    pub fn sees(&mut self, gaze: Gaze, seconds: f32) -> (Gaze, bool) {
        let at = self.at.get_or_insert(gaze);
        let dt = if seconds.is_finite() {
            seconds.clamp(0.0, PAUSE_S)
        } else {
            0.0
        };
        let most = dt * (FINDS / (1.0 + self.seconds)).max(FOLLOWS);
        self.seconds += dt;
        let off = gaze.against(*at);
        if off.left.is_finite() && off.up.is_finite() {
            at.left += off.left.clamp(-most, most);
            at.up += off.up.clamp(-most, most);
            for (scatter, off) in self.scatter.iter_mut().zip([off.left, off.up]) {
                *scatter += (off.abs() - *scatter).clamp(-most, most);
            }
        }
        let off = gaze.against(*at);
        let limit =
            [0, 1].map(|i| (SCATTER * self.scatter[i]).clamp(CAMERA[i], WIDEST * CAMERA[i]));
        self.there = off.within(limit, self.there);
        (off, self.there)
    }

    /// They were not seen for a while: the next reading has to be at the place to count as there.
    pub fn lost(&mut self) {
        self.there = false;
    }
}

fn centre(side: SubjectSide) -> usize {
    usize::from(topology::iris(side).center)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};

    const SIZE: (usize, usize) = (640, 480);
    const SCALE: f32 = 10.0;

    fn pose(yaw: f32, pitch: f32) -> AvatarPose {
        AvatarPose {
            rotation: Quat::from_rotation_y(yaw.to_radians())
                * Quat::from_rotation_x(-pitch.to_radians()),
            scale: SCALE,
            origin: [320.0, 240.0],
            error: 0.0,
        }
    }

    /// Two eyes, the irises turned by `iris` degrees, the lids `open` of an
    /// eye's width apart.
    fn eyes(iris: [f32; 2], open: f32) -> Vec<Landmark> {
        let mut out = vec![Landmark::default(); 478];
        let mut put = |i: usize, p: Vec3| {
            out[i] = Landmark {
                x: 0.5 + p.x / SIZE.0 as f32,
                y: 0.5 - p.y / SIZE.1 as f32,
                z: 0.0,
            };
        };
        for (side, sign, corners, lids) in [
            (Left, 1.0, [263, 362], MEASURES[2].1),
            (Right, -1.0, [33, 133], MEASURES[3].1),
        ] {
            let middle = Vec3::X * sign * 31.0;
            put(corners[0], middle + Vec3::X * sign * 15.0);
            put(corners[1], middle - Vec3::X * sign * 15.0);
            for &(_, [upper, lower]) in lids {
                put(upper, middle + Vec3::Y * open * 15.0);
                put(lower, middle - Vec3::Y * open * 15.0);
            }
            let ball = EYEBALL * SCALE;
            let shift = iris.map(|d| ball * d.to_radians().sin());
            put(centre(side), middle + Vec3::new(shift[0], shift[1], 0.0));
        }
        out
    }

    fn read(iris: [f32; 2], head: [f32; 2]) -> Gaze {
        let face = eyes(iris, 0.3);
        Gaze::read(&face, &pose(head[0], head[1]), SIZE.0, SIZE.1).expect("open eyes")
    }

    fn near(g: Gaze, left: f32, up: f32) {
        assert!(
            (g.left - left).abs() < 0.1 && (g.up - up).abs() < 0.1,
            "{g:?}"
        );
    }

    #[test]
    fn straight_eyes_look_into_the_camera_and_turned_ones_beside_it() {
        near(read([0.0, LEVEL], [0.0; 2]), 0.0, 0.0);
        // To the subject's left is to the right of the picture.
        near(read([10.0, LEVEL], [0.0; 2]), 12.5, 0.0);
        near(read([0.0, LEVEL - 5.0], [0.0; 2]), 0.0, -11.4);
    }

    #[test]
    fn eyes_may_hold_the_camera_against_a_turned_head() {
        // What the landmarker showed: 0.52 / 1.25 of the turn comes back.
        near(read([-8.32, LEVEL], [20.0, 0.0]), 0.0, 0.0);
        // Eyes that turn along with the head look past it.
        assert!(read([5.0, LEVEL], [20.0, 0.0]).left > 16.0);
        near(read([0.0, LEVEL], [0.0, -20.0]), 0.0, -3.6);
    }

    #[test]
    fn a_tilted_head_changes_nothing() {
        for (iris, head) in [
            ([0.0, LEVEL], [0.0, 0.0]),
            ([-8.0, 3.0], [20.0, -10.0]),
            ([6.0, 14.0], [-15.0, 12.0]),
        ] {
            let straight = read(iris, head);
            for tilt in [-30.0f32, -10.0, 20.0, 45.0] {
                let turn = Quat::from_rotation_z(tilt.to_radians());
                let mut face = eyes(iris, 0.3);
                for l in &mut face {
                    let (w, h) = (SIZE.0 as f32, SIZE.1 as f32);
                    let p = turn * Vec3::new((l.x - 0.5) * w, (0.5 - l.y) * h, 0.0);
                    (l.x, l.y) = (0.5 + p.x / w, 0.5 - p.y / h);
                }
                let mut pose = pose(head[0], head[1]);
                pose.rotation = turn * pose.rotation;
                let tilted = Gaze::read(&face, &pose, SIZE.0, SIZE.1).expect("open eyes");
                near(tilted, straight.left, straight.up);
            }
        }
    }

    #[test]
    fn what_cannot_be_seen_is_not_a_look_away() {
        let straight = pose(0.0, 0.0);
        let level = [0.0, LEVEL];
        let see = |face: &[Landmark], pose: &AvatarPose| Gaze::read(face, pose, SIZE.0, SIZE.1);
        assert!(see(&eyes(level, 0.1), &straight).is_none(), "closed");
        let open = eyes(level, 0.3);
        assert!(see(&open, &pose(40.0, 0.0)).is_none(), "one eye is hidden");
        assert!(see(&open, &pose(0.0, -40.0)).is_none());
        assert!(see(&open[..400], &straight).is_none(), "no irises");
        for broken in [centre(Left), 33, 385] {
            let mut face = open.clone();
            face[broken].x = f32::NAN;
            assert!(see(&face, &straight).is_none(), "{broken}");
        }
        let nowhere = AvatarPose {
            scale: f32::NAN,
            ..straight
        };
        assert!(see(&open, &nowhere).is_none());
    }

    #[test]
    fn the_limit_is_wider_for_a_gaze_that_was_there() {
        let g = |left, up| Gaze { left, up };
        assert!(g(0.0, 0.0).into_camera(false));
        assert!(g(7.9, 0.0).into_camera(false) && g(0.0, -9.9).into_camera(false));
        assert!(!g(7.0, 7.0).into_camera(false), "both together are too far");
        assert!(g(7.0, 7.0).into_camera(true));
        assert!(!g(0.0, 15.0).into_camera(true));
        assert!(!g(f32::NAN, 0.0).into_camera(true));
    }

    /// Somebody whose eyes rest on the face, with jumps, and who looks elsewhere for `away` of the time. Gives how
    /// often a look at the face counted as one, and how often one elsewhere did, after the first `skip` seconds.
    fn looks(start: Gaze, scatter: f32, away: fn(f32) -> Option<Gaze>, skip: f32) -> [f32; 2] {
        let mut place = Place::beginning(start);
        let (mut counted, mut all) = ([0.0; 2], [0.0f32; 2]);
        for k in 0..1_200u32 {
            let t = k as f32 * 0.1;
            let jump = |s: f32| scatter * ((k as f32 * s).sin() + (k as f32 * s * 1.7).cos());
            let other = away(t);
            let at = other.unwrap_or(Gaze {
                left: 14.0,
                up: -9.0,
            });
            let read = Gaze {
                left: at.left + jump(1.3),
                up: at.up + jump(2.1),
            };
            let there = place.sees(read, 0.1).1;
            if t >= skip {
                let which = usize::from(other.is_some());
                all[which] += 1.0;
                counted[which] += f32::from(u8::from(there));
            }
        }
        [0, 1].map(|i| counted[i] / all[i].max(1.0))
    }

    #[test]
    fn a_click_beside_the_face_is_made_good() {
        let button = Gaze {
            left: -12.0,
            up: 8.0,
        };
        let (never, never_ones) = (|_: f32| None, looks(button, 0.0, |_| None, 10.0));
        assert!(never_ones[0] > 0.99, "{never_ones:?}");
        let glasses = looks(button, 4.0, never, 10.0);
        assert!(glasses[0] > 0.9, "{glasses:?}");
        // A third of the time at something else on the screen, five seconds at once.
        let reads = looks(
            button,
            1.0,
            |t| {
                (t % 15.0 > 10.0).then_some(Gaze {
                    left: -16.0,
                    up: 0.0,
                })
            },
            15.0,
        );
        assert!(reads[0] > 0.9 && reads[1] < 0.1, "{reads:?}");
    }

    #[test]
    fn half_a_minute_elsewhere_does_not_move_it() {
        let long = looks(
            Gaze {
                left: 14.0,
                up: -9.0,
            },
            1.0,
            |t| {
                (60.0..90.0).contains(&t).then_some(Gaze {
                    left: -16.0,
                    up: 0.0,
                })
            },
            30.0,
        );
        assert!(long[0] > 0.95 && long[1] < 0.05, "{long:?}");
    }

    #[test]
    fn what_is_no_number_does_not_move_it() {
        let g = Gaze { left: 3.0, up: 2.0 };
        let mut place = Place::beginning(g);
        assert!(
            !place
                .sees(
                    Gaze {
                        left: f32::NAN,
                        up: 0.0
                    },
                    0.1
                )
                .1
        );
        place.sees(g, f32::NAN);
        assert!(place.sees(g, 0.1).1);
    }

    #[test]
    fn a_reference_takes_out_what_belongs_to_the_face() {
        // An iris that sits lower than most looks down while it does not.
        let usual = read([1.0, 6.0], [0.0; 2]);
        assert!(!usual.into_camera(false), "{usual:?}");
        near(usual.against(usual), 0.0, 0.0);
        let away = read([13.0, 6.0], [0.0; 2]).against(usual);
        assert!((away.left - 15.0).abs() < 0.2 && away.up.abs() < 0.1 && !away.into_camera(true));
    }
}
