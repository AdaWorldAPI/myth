//! Once a mailbox stands, a stream through it never touches the heap.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use myth_face_landmarker::readings::{
    BLENDSHAPES, Columns, FaceMailbox, LANDMARKS, Moment, Reading,
};
use myth_face_landmarker::{Blendshapes, Face, Landmark, NormRect, RoiSource};

struct Counted;

thread_local!(static TAKEN: Cell<u64> = const { Cell::new(0) });

// SAFETY: hands every call to the system allocator unchanged.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        TAKEN.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static HEAP: Counted = Counted;

#[test]
fn a_stream_of_readings_and_pictures_takes_nothing_from_the_heap() {
    let names = vec![String::new(); BLENDSHAPES].into();
    let face = Face {
        landmarks: vec![Landmark::default(); LANDMARKS],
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
        blendshapes: Some(Blendshapes::new(names, vec![0.5; BLENDSHAPES])),
    };
    let mut columns = Columns::new();
    let mut mailbox = FaceMailbox::new(0, &mut columns);
    let mut scores = [0.0; BLENDSHAPES];
    let mut points = [Landmark::default(); LANDMARKS];
    let before = TAKEN.with(Cell::get);
    assert!(before > 0, "the count works");

    let mut glides = 0;
    for frame in (0..2_000u64).step_by(4) {
        let lease = mailbox.lend(frame).unwrap();
        lease.cast(Some(&face)).unwrap();
        mailbox.apply_casts();
        for quarter in 0..16u8 {
            let moment = Moment {
                frame: (frame + u64::from(quarter / 4)).saturating_sub(4),
                part: f32::from(quarter % 4) / 4.0,
            };
            let (landmarks, blendshapes) = mailbox.published().borrow_all();
            let a = landmarks.glide(moment, &mut points);
            let b = blendshapes.glide(moment, &mut scores);
            glides += u32::from(matches!(a, Reading::Between { .. }));
            glides += u32::from(matches!(b, Reading::Between { .. }));
        }
    }
    assert_eq!(TAKEN.with(Cell::get) - before, 0);
    assert!(glides > 10_000, "{glides}");
}
