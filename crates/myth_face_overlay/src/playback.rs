//! The face at the moment a picture is drawn.
//!
//! The landmarker answers for a few camera frames a second, a display draws
//! many more pictures. The answers lie in a [`FaceMailbox`]; a picture reads
//! the two around its moment and glides between them.
//!
//! ```text
//! camera frame sent     lend(observed)          its row moves out
//! answer                lease.cast(face)        the row moves home
//!                       arrived(observed, now)  how far behind to draw
//! every picture         at(now)                 the face at now - delay
//! ```
//!
//! # The delay
//!
//! A glide needs the answer after its moment as well, so the face is drawn a
//! little behind the camera: just far enough that the next answer is there
//! when the moment reaches it. The delay follows from the answers themselves,
//! grows at once when they get slower and shrinks slowly. The moment never
//! goes back.
//!
//! The mailbox reaches back two seconds and has to hold both answers. With less
//! than one and a half answers a second the older one can be gone for a picture
//! or two when a new one comes, and the face stands still that long. With less
//! than one a second there is no glide: the delay fades, and an answer shows as
//! soon as it is there.

use myth_face_landmarker::readings::{BLENDSHAPES, Columns, LANDMARKS, Lease};
use myth_face_landmarker::{FaceMailbox, Landmark, Moment, Reading, Timestamp};

/// Rows of the mailbox per second. It reaches back 64 of them, two seconds.
const ROWS_PER_SECOND: u32 = 30;
const SECOND: u64 = 1_000_000_000;
/// How far behind the newest frame the mailbox surely holds an answer.
const REACH: u64 = 62 * SECOND / ROWS_PER_SECOND as u64;

/// The landmarks and the scores of one moment.
pub type Cells<'a> = (&'a [Landmark; LANDMARKS], &'a [f32; BLENDSHAPES]);

/// The answers about one face and what a picture shows of them.
#[derive(Debug)]
pub struct FacePlayback<'c> {
    mailbox: FaceMailbox<'c>,
    /// The camera time of the last answer.
    last: Option<u64>,
    delay: u64,
    /// The moment of the last picture.
    moment: u64,
    /// What the last picture showed.
    landmarks: [Landmark; LANDMARKS],
    scores: [f32; BLENDSHAPES],
    shown: bool,
    /// The row it stood still on.
    still: Option<u64>,
}

fn moment(ns: u64) -> Option<Moment> {
    Moment::at(Timestamp::from_ns(ns), (ROWS_PER_SECOND, 1))
}

impl<'c> FacePlayback<'c> {
    #[must_use]
    pub fn new(columns: &'c mut Columns) -> Self {
        Self {
            mailbox: FaceMailbox::new(0, columns),
            last: None,
            delay: 0,
            moment: 0,
            landmarks: [Landmark::default(); LANDMARKS],
            scores: [0.0; BLENDSHAPES],
            shown: false,
            still: None,
        }
    }

    /// The row for a camera frame, to be cast with the answer about it. `None`
    /// if an earlier frame of the same thirtieth of a second has it.
    pub fn lend(&mut self, observed: Timestamp) -> Option<Lease<'c>> {
        self.mailbox.lend(moment(observed.ns())?.frame)
    }

    /// The answer about the frame `observed` came in at `now` and was cast.
    pub fn arrived(&mut self, observed: Timestamp, now: Timestamp) {
        let behind = match self.last.replace(observed.ns()) {
            Some(last) => now.ns().saturating_sub(last),
            // The next answer takes about as long again.
            None => 2 * now.ns().saturating_sub(observed.ns()),
        };
        // An answer lies at the start of its row, up to a row too early.
        let behind = behind + SECOND / u64::from(ROWS_PER_SECOND);
        self.delay = if behind <= REACH {
            behind.max(self.delay - self.delay / 8)
        } else {
            self.delay / 2
        };
    }

    /// How far behind the camera the face is drawn, in nanoseconds.
    #[must_use]
    pub fn delay_ns(&self) -> u64 {
        self.delay
    }

    /// The face for a picture drawn at `now`, or `None` if it is the one of the
    /// last picture: it stands still, nobody is there, or nothing is known.
    pub fn at(&mut self, now: Timestamp) -> Option<Cells<'_>> {
        self.mailbox.apply_casts();
        self.moment = self.moment.max(now.ns().saturating_sub(self.delay));
        let at = moment(self.moment)?;
        let (landmarks, scores) = self.mailbox.published().borrow_all();
        let still = match landmarks.at(at) {
            Reading::Between { .. } => None,
            Reading::Held { since, .. } if self.still != Some(since) => Some(since),
            Reading::Held { .. } | Reading::Nobody { .. } | Reading::Unknown => return None,
        };
        landmarks.glide(at, &mut self.landmarks);
        scores.glide(at, &mut self.scores);
        self.still = still;
        self.shown = true;
        self.last_shown()
    }

    /// The face of the last picture, if there was one.
    #[must_use]
    pub fn last_shown(&self) -> Option<Cells<'_>> {
        self.shown.then_some((&self.landmarks, &self.scores))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    use super::*;
    use myth_face_landmarker::{Blendshapes, Face, NormRect, RoiSource};

    const MS: u64 = 1_000_000;

    fn t(ns: u64) -> Timestamp {
        Timestamp::from_ns(ns)
    }

    /// A face that shows the time everywhere, in seconds.
    fn face(v: f32) -> Face {
        let names = vec![String::new(); BLENDSHAPES].into();
        Face {
            landmarks: vec![Landmark { x: v, y: v, z: v }; LANDMARKS],
            unsmoothed_landmarks: None,
            presence: 1.0,
            tongue_out: None,
            roi: NormRect {
                x_center: 0.5,
                y_center: 0.5,
                width: 1.0,
                height: 1.0,
                rotation: 0.0,
            },
            roi_source: RoiSource::Tracking,
            detection: None,
            blendshapes: Some(Blendshapes::new(names, vec![v; BLENDSHAPES])),
        }
    }

    /// Runs a display at 60 pictures a second against answers that take
    /// `takes(i)` ns, one at a time. Gives every new picture: when, and the
    /// value it shows.
    fn run(answers: usize, takes: impl Fn(usize) -> u64) -> (Vec<(u64, f32)>, u64) {
        let mut columns = Columns::new();
        let mut p = FacePlayback::new(&mut columns);
        let mut pictures = Vec::new();
        let (mut now, mut done) = (5 * SECOND, 0);
        let mut out: Option<(u64, u64, Option<Lease<'_>>)> = None;
        while done < answers {
            now += SECOND / 60;
            if let Some((observed, _, lease)) = out.take_if(|o| o.1 <= now) {
                if let Some(lease) = lease {
                    let row = lease.frame() as f32 / ROWS_PER_SECOND as f32;
                    lease.cast(Some(&face(row))).unwrap();
                }
                p.arrived(t(observed), t(now));
                done += 1;
            }
            if out.is_none() {
                let lease = p.lend(t(now));
                out = Some((now, now + takes(done), lease));
            }
            if let Some((landmarks, scores)) = p.at(t(now)) {
                assert_eq!(landmarks[477].z, scores[51]);
                pictures.push((now, scores[0]));
            }
        }
        (pictures, p.delay_ns())
    }

    #[test]
    fn every_picture_moves_on_at_the_pace_of_the_film() {
        for takes in [40 * MS, 140 * MS, 300 * MS, 600 * MS] {
            let (pictures, delay) = run(20, |_| takes);
            // The first two answers find the delay.
            let from = 5 * SECOND + 4 * (takes + 40 * MS);
            let steady: Vec<_> = pictures.iter().filter(|p| p.0 > from).collect();
            for w in steady.windows(2) {
                assert_eq!(w[1].0 - w[0].0, SECOND / 60, "no picture stands still");
                let step = w[1].1 - w[0].1;
                assert!((step - 1.0 / 60.0).abs() < 1e-4, "{takes}: {step}");
            }
            assert!(steady.len() > 20, "{}", steady.len());
            // Two answers and the row they are rounded to.
            assert!(delay <= 2 * takes + 90 * MS, "{takes}: {delay}");
        }
    }

    #[test]
    fn uneven_answers_never_turn_the_face_back() {
        let (pictures, _) = run(60, |i| [60, 200, 90, 350, 70][i % 5] * MS);
        assert!(pictures.windows(2).all(|w| w[1].1 >= w[0].1));
        // It never waits longer than for the slowest answer.
        let longest = pictures.windows(2).map(|w| w[1].0 - w[0].0).max();
        assert!(longest.unwrap() < 400 * MS, "{longest:?}");
    }

    #[test]
    fn slow_answers_glide_with_a_blink_between_them() {
        let (pictures, _) = run(16, |_| 900 * MS);
        let from = 5 * SECOND + 4 * 940 * MS;
        let steady: Vec<_> = pictures.iter().filter(|p| p.0 > from).collect();
        for w in steady.windows(2) {
            assert!(w[1].0 - w[0].0 <= 3 * SECOND / 60, "{w:?}");
            assert!(w[1].1 - w[0].1 < 3.1 / 60.0, "{w:?}");
        }
        assert!(steady.len() > 500, "{}", steady.len());
    }

    #[test]
    fn answers_too_slow_to_glide_are_shown_at_once() {
        let slow = |fast: usize| run(fast + 14, move |i| if i < fast { 200 } else { 1500 } * MS);
        assert_eq!(slow(0).1, 0);
        assert!(slow(6).1 < 100 * MS, "{}", slow(6).1);
    }

    #[test]
    fn a_long_break_does_not_hold_the_face_back() {
        let (_, delay) = run(12, |i| if i == 6 { 3 * SECOND } else { 100 * MS });
        assert!(delay < 400 * MS, "{delay}");
    }

    #[test]
    fn a_lost_face_leaves_the_last_picture() {
        let mut columns = Columns::new();
        let mut p = FacePlayback::new(&mut columns);
        assert!(p.at(t(SECOND)).is_none() && p.last_shown().is_none());
        p.lend(t(SECOND)).unwrap().cast(Some(&face(0.5))).unwrap();
        assert_eq!(p.at(t(SECOND)).unwrap().1[0], 0.5);
        assert!(p.at(t(SECOND + MS)).is_none(), "it stands still");
        p.lend(t(2 * SECOND)).unwrap().cast(None).unwrap();
        assert!(p.at(t(2 * SECOND)).is_none());
        assert_eq!(p.last_shown().unwrap().1[0], 0.5);
        // An inference that failed says nothing.
        drop(p.lend(t(2 * SECOND + 100 * MS)));
        assert!(p.at(t(2 * SECOND + 100 * MS)).is_none());
    }
}
