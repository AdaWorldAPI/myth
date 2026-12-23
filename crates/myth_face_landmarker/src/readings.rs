//! Face readings at fixed addresses, written on behalf of their owner.
//!
//! An expensive reading exists for some film frames, and a picture is drawn at
//! any moment. Between them lies one mailbox per face:
//!
//! ```text
//! row(frame) = frame mod 64         the address, never stored
//! looked, found, scored : u64       which rows hold what
//! columns : landmarks, blendshapes  the readings, one row per frame
//! ```
//!
//! # Who owns what
//!
//! ```text
//! owner       lend(frame)     -> Lease        the row of this frame moves out
//! inference   lease.cast(face)                fills it, reports, is free again
//! owner       apply_casts()                   all reported rows move back in
//! picture     published()     -> Published    borrows the mailbox
//!             borrow_all()    -> Lane, Lane   every column with its presence plane
//!             lane.at(moment) -> Reading      the two rows around it, where they lie
//! ```
//!
//! A row has one owner at any time: the mailbox, or the lease of the inference
//! that writes it. A cast hands over the row itself, not a copy of its cells.
//! A mailbox changes only through `&mut`, a picture holds a shared borrow, and
//! so a picture that sees a half written row does not compile:
//!
//! ```compile_fail
//! # use myth_face_landmarker::readings::{Columns, FaceMailbox};
//! let mut columns = Columns::new();
//! let mut mailbox = FaceMailbox::new(0, &mut columns);
//! let picture = mailbox.published();
//! mailbox.apply_casts(); // still borrowed by the picture
//! picture.newest();
//! ```
//!
//! Casts come in any order. The frame is the address, so nothing is sorted. Only
//! what is drawn is computed: [`Lane::glide`] writes it to the caller's buffer.
//!
//! # Memory
//!
//! The columns are allocated once, by whoever makes the mailbox. After that no
//! lease, cast, apply or picture allocates, and none waits for another.
//!
//! # What a glide costs
//!
//! A glide needs the reading after the moment as well, so the picture has to be
//! drawn that much later than the film. Without it the last reading is held.
//!
//! Threads need shared memory. A browser worker without it still has to send its
//! readings over; the page can cast them on arrival.

use std::fmt;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use crate::blendshapes::Blendshapes;
use crate::frame::Timestamp;
use crate::landmarker::Face;
use crate::landmarks::Landmark;

/// Film frames a mailbox reaches back, one bit each.
pub const ROWS: usize = 64;
const SPAN: u64 = ROWS as u64;
/// Landmarks of a row.
pub const LANDMARKS: usize = 478;
/// Blendshape scores of a row.
pub const BLENDSHAPES: usize = 52;

/// Which face a mailbox holds.
pub type MailboxId = u32;

/// The cells of one film frame.
#[derive(Clone, Copy, Debug)]
struct Row {
    landmarks: [Landmark; LANDMARKS],
    blendshapes: [f32; BLENDSHAPES],
}

/// The memory of one mailbox.
#[derive(Clone, Debug)]
pub struct Columns(Box<[Row]>);

impl Columns {
    #[must_use]
    pub fn new() -> Self {
        let empty = Row {
            landmarks: [Landmark::default(); LANDMARKS],
            blendshapes: [0.0; BLENDSHAPES],
        };
        Self(vec![empty; ROWS].into_boxed_slice())
    }
}

impl Default for Columns {
    fn default() -> Self {
        Self::new()
    }
}

/// A moment of the film: a frame, and how far it is to the next one, `0..1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    pub frame: u64,
    pub part: f32,
}

impl Moment {
    /// The moment `t` of a film with `frames` frames in `seconds` seconds, such
    /// as `(24, 1)` or `(30_000, 1_001)`. `None` if either is `0`.
    #[must_use]
    pub fn at(t: Timestamp, (frames, seconds): (u32, u32)) -> Option<Self> {
        if frames == 0 || seconds == 0 {
            return None;
        }
        let unit = u128::from(seconds) * 1_000_000_000;
        let ticks = u128::from(t.ns()) * u128::from(frames);
        Some(Self {
            frame: u64::try_from(ticks / unit).ok()?,
            part: ((ticks % unit) as f32 / unit as f32).min(1.0 - f32::EPSILON),
        })
    }
}

/// What a lane holds at a moment, borrowed where it lies. The frames say how old
/// it is and how wide the gap was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reading<'m, T> {
    /// `way` of the way from one reading to the next.
    Between {
        before: u64,
        after: u64,
        from: &'m T,
        to: &'m T,
        way: f32,
    },
    /// Exactly on a reading, or the last one held because none follows yet or
    /// the next one saw nobody.
    Held { since: u64, row: &'m T },
    /// The last reading saw nobody.
    Nobody { since: u64 },
    /// No reading reaches this moment.
    Unknown,
}

/// What came of a cast.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    Face {
        scored: bool,
    },
    Nobody,
    /// The lease was given up without a reading.
    Nothing,
}

#[derive(Debug)]
struct Cast<'c> {
    frame: u64,
    row: &'c mut Row,
    seen: Seen,
}

/// The row of one film frame, owned by the inference that fills it.
///
/// Dropped without a cast, the row goes home and holds no reading.
#[derive(Debug)]
pub struct Lease<'c> {
    on_behalf: MailboxId,
    frame: u64,
    row: Option<&'c mut Row>,
    writer: SyncSender<Cast<'c>>,
}

/// A face that does not fit a row; see [`Lease::cast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Misfit {
    pub landmarks: usize,
    pub blendshapes: Option<usize>,
}

impl fmt::Display for Misfit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} landmarks and {:?} scores do not fit a row of {LANDMARKS} and {BLENDSHAPES}",
            self.landmarks, self.blendshapes
        )
    }
}

impl std::error::Error for Misfit {}

impl Lease<'_> {
    /// The mailbox this row belongs to.
    #[must_use]
    pub fn on_behalf(&self) -> MailboxId {
        self.on_behalf
    }

    /// The film frame to look at.
    #[must_use]
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// Reports the face of this frame, or that nobody was there, and is done.
    ///
    /// # Errors
    /// [`Misfit`] if the face has other numbers of cells than a row. The row
    /// goes home without a reading.
    pub fn cast(mut self, face: Option<&Face>) -> Result<(), Misfit> {
        let seen = match (face, &mut self.row) {
            (Some(face), Some(row)) => {
                let scores = face.blendshapes.as_ref().map(Blendshapes::scores);
                if face.landmarks.len() != LANDMARKS
                    || scores.is_some_and(|s| s.len() != BLENDSHAPES)
                {
                    return Err(Misfit {
                        landmarks: face.landmarks.len(),
                        blendshapes: scores.map(<[f32]>::len),
                    });
                }
                row.landmarks.copy_from_slice(&face.landmarks);
                if let Some(s) = scores {
                    row.blendshapes.copy_from_slice(s);
                }
                Seen::Face {
                    scored: scores.is_some(),
                }
            }
            _ => Seen::Nobody,
        };
        self.home(seen);
        Ok(())
    }

    fn home(&mut self, seen: Seen) {
        if let Some(row) = self.row.take() {
            // There is a place for every row, so this fails only if the mailbox
            // is gone, and then nobody misses the reading.
            let _ = self.writer.try_send(Cast {
                frame: self.frame,
                row,
                seen,
            });
        }
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.home(Seen::Nothing);
    }
}

const fn bit(frame: u64) -> u64 {
    1 << (frame % SPAN)
}

/// What a picture may see: the rows at home and what they hold.
#[derive(Debug)]
struct Table<'c> {
    /// `None` while an inference owns the row.
    rows: [Option<&'c mut Row>; ROWS],
    /// The newest frame lent, plus one; `0` before the first.
    head: u64,
    looked: u64,
    found: u64,
    scored: u64,
}

/// The readings of one face over the last [`ROWS`] film frames; see the module.
///
/// Frames count the stream and never go back; after a jump in the film, go on
/// counting or make a new mailbox.
#[derive(Debug)]
pub struct FaceMailbox<'c> {
    id: MailboxId,
    table: Table<'c>,
    casts: Receiver<Cast<'c>>,
    writer: SyncSender<Cast<'c>>,
}

impl<'c> FaceMailbox<'c> {
    #[must_use]
    pub fn new(id: MailboxId, columns: &'c mut Columns) -> Self {
        let (writer, casts) = sync_channel(ROWS);
        let mut rows = columns.0.iter_mut();
        Self {
            id,
            table: Table {
                rows: std::array::from_fn(|_| rows.next()),
                head: 0,
                looked: 0,
                found: 0,
                scored: 0,
            },
            casts,
            writer,
        }
    }

    #[must_use]
    pub fn id(&self) -> MailboxId {
        self.id
    }

    /// Lends the row of this film frame to whoever will look at it.
    ///
    /// `None` if the frame is out of reach, was looked at, or its row is still
    /// out, for this frame or the one 64 earlier.
    pub fn lend(&mut self, frame: u64) -> Option<Lease<'c>> {
        let t = &mut self.table;
        let next = frame.checked_add(1)?;
        if next > t.head {
            let passed = next - t.head;
            let gone = if passed >= SPAN {
                u64::MAX
            } else {
                ((1u64 << passed) - 1).rotate_left((t.head % SPAN) as u32)
            };
            t.looked &= !gone;
            t.head = next;
        } else if t.head - next >= SPAN || t.looked & bit(frame) != 0 {
            return None;
        }
        let row = t.rows[(frame % SPAN) as usize].take()?;
        Some(Lease {
            on_behalf: self.id,
            frame,
            row: Some(row),
            writer: self.writer.clone(),
        })
    }

    /// Takes home every row that was cast since the last time.
    pub fn apply_casts(&mut self) {
        let t = &mut self.table;
        for Cast { frame, row, seen } in self.casts.try_iter() {
            t.rows[(frame % SPAN) as usize] = Some(row);
            // Too late: the frame is out of reach.
            if t.head - frame > SPAN {
                continue;
            }
            let (looked, found, scored) = match seen {
                Seen::Face { scored } => (true, true, scored),
                Seen::Nobody => (true, false, false),
                Seen::Nothing => (false, false, false),
            };
            for (mask, on) in [
                (&mut t.looked, looked),
                (&mut t.found, found),
                (&mut t.scored, scored),
            ] {
                *mask = *mask & !bit(frame) | if on { bit(frame) } else { 0 };
            }
        }
    }

    /// The mailbox as it is now, for any number of pictures on any threads. It
    /// cannot change while one of them is alive.
    #[must_use]
    pub fn published(&self) -> Published<'_, 'c> {
        Published(&self.table)
    }
}

/// A shared borrow of the owner; see [`FaceMailbox::published`].
#[derive(Clone, Copy, Debug)]
pub struct Published<'m, 'c>(&'m Table<'c>);

/// The column of the landmarks.
pub type LandmarkLane<'m, 'c> = Lane<'m, 'c, [Landmark; LANDMARKS]>;
/// The column of the blendshape scores.
pub type BlendshapeLane<'m, 'c> = Lane<'m, 'c, [f32; BLENDSHAPES]>;

impl<'m, 'c> Published<'m, 'c> {
    /// The newest film frame lent.
    #[must_use]
    pub fn newest(self) -> Option<u64> {
        self.0.head.checked_sub(1)
    }

    /// Every column with its own presence plane, in place.
    #[must_use]
    pub fn borrow_all(self) -> (LandmarkLane<'m, 'c>, BlendshapeLane<'m, 'c>) {
        let t = self.0;
        let found = t.looked & t.found;
        let scored = found & t.scored;
        (
            Lane {
                table: t,
                cells: |row| &row.landmarks,
                looked: t.looked,
                present: found,
            },
            // A face without scores is no reading of this column.
            Lane {
                table: t,
                cells: |row| &row.blendshapes,
                looked: t.looked & !t.found | scored,
                present: scored,
            },
        )
    }
}

/// One column of a mailbox; see [`Published::borrow_all`].
#[derive(Clone, Copy, Debug)]
pub struct Lane<'m, 'c, T> {
    table: &'m Table<'c>,
    cells: fn(&Row) -> &T,
    looked: u64,
    present: u64,
}

impl<'m, T> Lane<'m, '_, T> {
    /// Which rows hold cells: bit `frame mod 64`.
    #[must_use]
    pub fn presence(&self) -> &u64 {
        &self.present
    }

    /// The cells at this address, if there are any.
    #[must_use]
    pub fn row(&self, frame: u64) -> Option<&'m T> {
        let row = self.table.rows[(frame % SPAN) as usize].as_deref();
        row.filter(|_| self.present & bit(frame) != 0)
            .map(self.cells)
    }

    /// What this column holds at a moment.
    #[must_use]
    pub fn at(&self, moment: Moment) -> Reading<'m, T> {
        let Some((before, after)) = self
            .table
            .head
            .checked_sub(1)
            .and_then(|newest| around(self.looked, newest, moment))
        else {
            return Reading::Unknown;
        };
        let Some(from) = self.row(before) else {
            return Reading::Nobody { since: before };
        };
        match after.and_then(|f| Some((f, self.row(f)?))) {
            Some((after, to)) => Reading::Between {
                before,
                after,
                from,
                to,
                way: ((moment.frame - before) as f32 + moment.part) / (after - before) as f32,
            },
            None => Reading::Held {
                since: before,
                row: from,
            },
        }
    }
}

/// Cells that can be drawn between two readings.
pub trait Mix: Copy {
    /// `way` of the way from `self` to `to`.
    #[must_use]
    fn mix(self, to: Self, way: f32) -> Self;
}

impl Mix for f32 {
    fn mix(self, to: Self, way: f32) -> Self {
        self + (to - self) * way
    }
}

impl Mix for Landmark {
    fn mix(self, to: Self, way: f32) -> Self {
        Self {
            x: self.x.mix(to.x, way),
            y: self.y.mix(to.y, way),
            z: self.z.mix(to.z, way),
        }
    }
}

impl<'m, C: Mix, const N: usize> Lane<'m, '_, [C; N]> {
    /// Writes the cells of this moment to `out`; without any, `out` stays.
    pub fn glide(&self, moment: Moment, out: &mut [C; N]) -> Reading<'m, [C; N]> {
        let reading = self.at(moment);
        match reading {
            Reading::Between { from, to, way, .. } => {
                for (o, (a, b)) in out.iter_mut().zip(from.iter().zip(to)) {
                    *o = a.mix(*b, way);
                }
            }
            Reading::Held { row, .. } => *out = *row,
            Reading::Nobody { .. } | Reading::Unknown => {}
        }
        reading
    }
}

/// The last frame looked at up to this moment and the first one after it, out
/// of the 64 frames that end with `newest`.
fn around(looked: u64, newest: u64, moment: Moment) -> Option<(u64, Option<u64>)> {
    // The newest frame at the highest bit, one frame per bit below.
    let line = looked.rotate_left((SPAN - 1 - newest % SPAN) as u32);
    let back = newest.saturating_sub(moment.frame);
    if back >= SPAN {
        return None;
    }
    let upto = line << back;
    if upto == 0 {
        return None;
    }
    let before = newest - back - u64::from(upto.leading_zeros());
    let later = if back == 0 { 0 } else { line >> (SPAN - back) };
    let on_it = before == moment.frame && moment.part == 0.0;
    let after =
        (later != 0 && !on_it).then(|| newest - back + 1 + u64::from(later.trailing_zeros()));
    Some((before, after))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    use super::*;
    use crate::geometry::NormRect;
    use crate::tracking::RoiSource;
    use std::sync::Arc;

    fn on(frame: u64, part: f32) -> Moment {
        Moment { frame, part }
    }

    /// A face with the same value everywhere.
    fn face(v: f32, scored: bool) -> Face {
        let names: Arc<[String]> = vec![String::new(); BLENDSHAPES].into();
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
            blendshapes: scored.then(|| Blendshapes::new(names, vec![v; BLENDSHAPES])),
        }
    }

    fn look(m: &mut FaceMailbox<'_>, frame: u64, v: f32) {
        m.lend(frame).unwrap().cast(Some(&face(v, true))).unwrap();
        m.apply_casts();
    }

    /// A reading by its frames alone.
    #[derive(Debug, PartialEq)]
    enum Glide {
        Between { before: u64, after: u64 },
        Held { since: u64 },
        Nobody { since: u64 },
        Unknown,
    }

    fn short<T>(r: &Reading<'_, T>) -> Glide {
        match *r {
            Reading::Between { before, after, .. } => Glide::Between { before, after },
            Reading::Held { since, .. } => Glide::Held { since },
            Reading::Nobody { since } => Glide::Nobody { since },
            Reading::Unknown => Glide::Unknown,
        }
    }

    /// The glide and the one value all scores have.
    fn see(m: &FaceMailbox<'_>, at: Moment) -> (Glide, f32) {
        let mut out = [-1.0; BLENDSHAPES];
        let glide = short(&m.published().borrow_all().1.glide(at, &mut out));
        assert!(out.iter().all(|v| *v == out[0]));
        (glide, out[0])
    }

    /// What `around` says, found by looking at every frame.
    fn slowly(have: &[u64], m: Moment, newest: u64) -> Option<(u64, Option<u64>)> {
        if newest.saturating_sub(m.frame) >= SPAN {
            return None;
        }
        let near = || have.iter().copied().filter(|&f| newest - f < SPAN);
        let before = near().filter(|&f| f <= m.frame).max()?;
        let after = near().filter(|&f| f > m.frame).min();
        Some((before, after.filter(|_| before != m.frame || m.part != 0.0)))
    }

    #[test]
    fn the_neighbours_are_the_nearest_readings_for_every_cadence_and_moment() {
        for step in [1, 2, 3, 4, 8, 31, 63, 64, 65, 200] {
            let mut columns = Columns::new();
            let mut m = FaceMailbox::new(0, &mut columns);
            let mut have = Vec::new();
            for frame in (5..300).step_by(step) {
                look(&mut m, frame, frame as f32);
                have.push(frame);
                for at in frame.saturating_sub(70)..frame + 3 {
                    for part in [0.0, 0.25] {
                        let (got, v) = see(&m, on(at, part));
                        match slowly(&have, on(at, part), frame) {
                            None => assert_eq!(got, Glide::Unknown, "{step} {frame} {at}"),
                            Some((since, None)) => {
                                assert_eq!((got, v), (Glide::Held { since }, since as f32));
                            }
                            Some((before, Some(after))) => {
                                assert_eq!(got, Glide::Between { before, after });
                                assert!((v - (at as f32 + part)).abs() < 1e-3);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn casts_in_any_order_land_at_their_frame() {
        let mut columns = Columns::new();
        let mut m = FaceMailbox::new(7, &mut columns);
        assert_eq!(see(&m, on(0, 0.0)).0, Glide::Unknown);
        let [a, b, c] = [0, 4, 8].map(|f| m.lend(f).unwrap());
        assert_eq!((b.on_behalf(), b.frame()), (7, 4));
        c.cast(Some(&face(8.0, true))).unwrap();
        a.cast(Some(&face(0.0, true))).unwrap();
        assert_eq!(see(&m, on(2, 0.0)).0, Glide::Unknown, "not yet applied");
        m.apply_casts();
        let wide = Glide::Between {
            before: 0,
            after: 8,
        };
        assert_eq!(see(&m, on(2, 0.0)), (wide, 2.0));
        b.cast(Some(&face(40.0, true))).unwrap();
        m.apply_casts();
        let near = Glide::Between {
            before: 0,
            after: 4,
        };
        assert_eq!(see(&m, on(2, 0.0)), (near, 20.0));
    }

    #[test]
    fn a_row_has_one_owner_and_always_comes_home() {
        let mut columns = Columns::new();
        let mut m = FaceMailbox::new(0, &mut columns);
        let slow = m.lend(3).unwrap();
        assert!(m.lend(3).is_none(), "one frame, one inference");
        assert!(m.lend(67).is_none(), "its row is still out");
        slow.cast(Some(&face(1.0, true))).unwrap();
        m.apply_casts();
        assert_eq!(see(&m, on(67, 0.0)).0, Glide::Unknown, "it came too late");
        look(&mut m, 67, 2.0);
        assert!(m.lend(67).is_none(), "read already");
        assert!(m.lend(3).is_none(), "out of reach");
        // An inference that fails gives the row back, and can look again.
        drop(m.lend(68).unwrap());
        m.apply_casts();
        assert_eq!(see(&m, on(68, 0.0)), (Glide::Held { since: 67 }, 2.0));
        let mut short = face(1.0, true);
        short.landmarks.pop();
        assert_eq!(
            m.lend(68).unwrap().cast(Some(&short)),
            Err(Misfit {
                landmarks: 477,
                blendshapes: Some(52)
            })
        );
        m.apply_casts();
        look(&mut m, 68, 3.0);
        assert_eq!(see(&m, on(68, 0.0)), (Glide::Held { since: 68 }, 3.0));
        // A lease may outlive its mailbox.
        let late = m.lend(70).unwrap();
        drop(m);
        late.cast(None).unwrap();
    }

    #[test]
    fn nothing_glides_into_or_out_of_an_empty_picture() {
        let mut columns = Columns::new();
        let mut m = FaceMailbox::new(0, &mut columns);
        look(&mut m, 0, 1.0);
        m.lend(4).unwrap().cast(None).unwrap();
        look(&mut m, 8, 3.0);
        assert_eq!(see(&m, on(2, 0.5)), (Glide::Held { since: 0 }, 1.0));
        assert_eq!(see(&m, on(6, 0.0)), (Glide::Nobody { since: 4 }, -1.0));
        assert_eq!(see(&m, on(8, 0.0)), (Glide::Held { since: 8 }, 3.0));
        look(&mut m, 68, 5.0);
        assert_eq!(see(&m, on(68, 0.0)), (Glide::Held { since: 68 }, 5.0));
    }

    #[test]
    fn a_face_without_scores_is_a_reading_of_its_landmarks_only() {
        let mut columns = Columns::new();
        let mut m = FaceMailbox::new(0, &mut columns);
        look(&mut m, 0, 0.0);
        m.lend(4).unwrap().cast(Some(&face(40.0, false))).unwrap();
        look(&mut m, 8, 8.0);
        let mut points = [Landmark::default(); LANDMARKS];
        let glide = short(&m.published().borrow_all().0.glide(on(2, 0.0), &mut points));
        assert_eq!(
            (glide, points[477].z),
            (
                Glide::Between {
                    before: 0,
                    after: 4
                },
                20.0
            )
        );
        let wide = Glide::Between {
            before: 0,
            after: 8,
        };
        assert_eq!(see(&m, on(2, 0.0)), (wide, 2.0));
    }

    #[test]
    fn a_borrowed_reading_is_the_row_itself() {
        let mut columns = Columns::new();
        let home: Vec<*const Row> = columns.0.iter().map(std::ptr::from_ref).collect();
        let mut m = FaceMailbox::new(0, &mut columns);
        look(&mut m, 60, 1.0);
        look(&mut m, 70, 2.0);
        let _out = m.lend(72).unwrap();
        let (landmarks, scores) = m.published().borrow_all();
        assert_eq!(*landmarks.presence(), bit(60) | bit(6));
        let Reading::Between { from, to, way, .. } = landmarks.at(on(65, 0.0)) else {
            panic!("between two readings");
        };
        assert_eq!(way, 0.5);
        // Inside the row the mailbox was given, not a copy of it.
        let inside = |cells: *const [Landmark; LANDMARKS], row: usize| {
            let at = cells.addr() - home[row].addr();
            at < size_of::<Row>()
        };
        assert!(inside(from, 60) && inside(to, 6));
        assert!(scores.row(72).is_none(), "out on a lease");
    }

    #[test]
    fn the_address_follows_from_the_time() {
        let at = |ns, rate| Moment::at(Timestamp::from_ns(ns), rate).unwrap();
        assert_eq!(at(0, (24, 1)), on(0, 0.0));
        assert_eq!(at(1_000_000_000, (24, 1)), on(24, 0.0));
        assert_eq!(at(62_500_000, (24, 1)), on(1, 0.5));
        assert_eq!(at(1_001_000_000, (30_000, 1_001)), on(30, 0.0));
        assert!(at(u64::MAX, (24, 1)).part < 1.0);
        assert_eq!(Moment::at(Timestamp::from_ns(1), (0, 1)), None);
    }

    /// Three inferences of different speed, one owner that never waits for them,
    /// and two pictures at once.
    #[test]
    fn inferences_and_pictures_run_side_by_side() {
        const ENOUGH: u32 = 2_000;
        let mut columns = Columns::new();
        let mut m = FaceMailbox::new(0, &mut columns);
        let (task, tasks) = sync_channel::<Lease<'_>>(8);
        let tasks = std::sync::Mutex::new(tasks);
        let mut glides = 0u32;
        std::thread::scope(|s| {
            for speed in 0..3u32 {
                let tasks = &tasks;
                s.spawn(move || {
                    let mut f = face(0.0, true);
                    loop {
                        let Ok(lease) = tasks.lock().unwrap().recv() else {
                            break;
                        };
                        let v = lease.frame() as f32;
                        f.landmarks.fill(Landmark { x: v, y: v, z: v });
                        for _ in 0..speed * 200 {
                            std::hint::spin_loop();
                        }
                        lease.cast(Some(&f)).unwrap();
                    }
                });
            }
            for frame in (0..100_000).step_by(2) {
                if glides >= ENOUGH {
                    break;
                }
                // The film has a pace; without one it is over before a thread runs.
                std::thread::sleep(std::time::Duration::from_micros(20));
                if let Some(lease) = m.lend(frame) {
                    // A full line of tasks: this frame is not looked at.
                    let _ = task.try_send(lease);
                }
                m.apply_casts();
                let (landmarks, _) = m.published().borrow_all();
                for back in [10, 30] {
                    let mut out = [Landmark::default(); LANDMARKS];
                    let at = on(frame.saturating_sub(back), 0.5);
                    match short(&landmarks.glide(at, &mut out)) {
                        Glide::Between { .. } => {
                            glides += 1;
                            let want = at.frame as f32 + 0.5;
                            assert!(out.iter().all(|p| (p.x - want).abs() < 0.02 && p.x == p.z));
                        }
                        Glide::Held { since } => assert!(out.iter().all(|p| p.y == since as f32)),
                        Glide::Unknown => {}
                        Glide::Nobody { .. } => panic!("there was a face in every frame"),
                    }
                }
            }
            drop(task);
        });
        assert!(glides >= ENOUGH, "{glides}");
        m.apply_casts();
        assert!(m.table.rows.iter().all(Option::is_some), "all rows at home");
    }

    #[test]
    fn a_picture_can_be_drawn_on_any_thread() {
        fn sync<T: Send + Sync>(_: T) {}
        let mut columns = Columns::new();
        sync(FaceMailbox::new(0, &mut columns).published());
    }
}
