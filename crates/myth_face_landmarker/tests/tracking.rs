//! G3 tracking (EXO-640) on the oracle lane, feature `lance-graph`.
//!
//! What the G3 gate asks of the composition, measured on a real face:
//!
//! * no full detection on every frame: the detector runs on the first frame
//!   and again only after the face was lost;
//! * separate per-stage timing (preprocess, detection, landmarks,
//!   blendshapes; presentation is the consumer's and is measured there);
//! * models and scratch state stay resident: per-frame allocation is counted
//!   and attributed to each neural stage and to the composition;
//! * bounded latest-wins processing (LIVE_STREAM) and explicit invalidation
//!   of lost faces (presence) and stale tracking (`max_tracking_gap_ns`).
//!
//! The models and the face image are not committed, so the test is ignored:
//!
//! ```text
//! MYTH_FACE_MODELS=<dir with the three .tflite files>
//! MYTH_FACE_E2E_IMAGE=<binary PPM (P6) of one real face>
//! cargo test --release -p myth_face_landmarker --features lance-graph --test tracking -- --include-ignored --nocapture --test-threads=1
//! ```
//!
//! One thread, because the allocation counter sees the whole process: beside
//! other tests it counts theirs too, and its limit fails.
#![cfg(feature = "lance-graph")]
// Short names mirror image notation (w, h, x, y); counters are reported as
// plain integers.
#![allow(clippy::many_single_char_names, clippy::cast_possible_wrap)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use myth_face_landmarker::oracle::{DecodedModels, ModelSet, prepare_stage};
use myth_face_landmarker::{
    ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig, FaceLandmarkerResult, NeuralStage,
    OwnedRgbFrame, RgbFrame, RoiSource, RunningMode, StageError, StageTensor, Stages, Timestamp,
};

/// Counts every allocation (and growth) in this test binary.
struct Counting;

static BYTES: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

// SAFETY: every method forwards to the system allocator unchanged; the
// counters are relaxed atomics and never affect what is allocated.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size() as u64, Relaxed);
        CALLS.fetch_add(1, Relaxed);
        // SAFETY: the caller's contract for `alloc` is passed through.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was returned by `System` with this `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        BYTES.fetch_add(new_size as u64, Relaxed);
        CALLS.fetch_add(1, Relaxed);
        // SAFETY: the caller's contract for `realloc` is passed through.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Allocated bytes and allocation calls so far.
fn counters() -> (u64, u64) {
    (BYTES.load(Relaxed), CALLS.load(Relaxed))
}

const FRAME_NS: u64 = 33_333_333;

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

/// A binary PPM (P6, maxval 255) → (width, height, RGB8).
fn read_ppm(p: &std::path::Path) -> (usize, usize, Vec<u8>) {
    let b = std::fs::read(p).unwrap();
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while b[i].is_ascii_whitespace() {
            i += 1;
        }
        if b[i] == b'#' {
            while b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let s = i;
        while !b[i].is_ascii_whitespace() {
            i += 1;
        }
        fields.push(String::from_utf8(b[s..i].to_vec()).unwrap());
    }
    assert_eq!((fields[0].as_str(), fields[3].as_str()), ("P6", "255"));
    let (w, h): (usize, usize) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
    (w, h, b[i + 1..i + 1 + w * h * 3].to_vec())
}

/// The face moved sideways by `dx` pixels (edge pixels repeated): motion
/// for the tracker without new content.
fn shifted(w: usize, h: usize, rgb: &[u8], dx: isize) -> Vec<u8> {
    let mut out = vec![0u8; rgb.len()];
    for y in 0..h {
        for x in 0..w {
            let sx = (x as isize - dx).clamp(0, w as isize - 1) as usize;
            out[(y * w + x) * 3..][..3].copy_from_slice(&rgb[(y * w + sx) * 3..][..3]);
        }
    }
    out
}

fn config(mode: RunningMode, gap_ns: Option<u64>) -> FaceLandmarkerConfig {
    let mut c = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
    c.options.running_mode = mode;
    c.options.output_face_blendshapes = true;
    c.options.max_tracking_gap_ns = gap_ns;
    c
}

fn models(cfg: &FaceLandmarkerConfig) -> ModelSet {
    ModelSet::read_dir(&env_path("MYTH_FACE_MODELS"), cfg).unwrap()
}

fn median(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

/// A real oracle stage, wrapped to count what its `run` allocates.
struct Measured<'m> {
    inner: Box<dyn NeuralStage + 'm>,
    bytes: Cell<u64>,
    calls: Cell<u64>,
}

impl NeuralStage for Measured<'_> {
    fn policy(&self) -> ExecutionPolicy {
        self.inner.policy()
    }

    fn run(&self, inputs: Vec<StageTensor>) -> Result<Vec<StageTensor>, StageError> {
        let (b0, c0) = counters();
        let out = self.inner.run(inputs);
        let (b1, c1) = counters();
        self.bytes.set(self.bytes.get() + b1 - b0);
        self.calls.set(self.calls.get() + c1 - c0);
        out
    }
}

/// Shares a [`Measured`] stage between the landmarker and the test.
struct Shared<'m>(Rc<Measured<'m>>);

impl NeuralStage for Shared<'_> {
    fn policy(&self) -> ExecutionPolicy {
        self.0.policy()
    }

    fn run(&self, inputs: Vec<StageTensor>) -> Result<Vec<StageTensor>, StageError> {
        self.0.run(inputs)
    }
}

struct Row {
    input: &'static str,
    result: FaceLandmarkerResult,
}

#[test]
#[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_E2E_IMAGE"]
fn tracking_skips_the_detector_and_recovers_lost_faces() {
    let (w, h, rgb) = read_ppm(&env_path("MYTH_FACE_E2E_IMAGE"));
    let blank = vec![40u8; rgb.len()];
    let cfg = config(RunningMode::Video, None);
    let set = models(&cfg);
    let decoded = DecodedModels::decode(&cfg, &set).unwrap();
    let mut lm = FaceLandmarker::prepare(cfg, &decoded).unwrap();

    // 24 frames of a drifting face, 3 without it, then the face again.
    let drift = |k: usize| ((k as f64 / 24.0 * std::f64::consts::TAU).sin() * 12.0) as isize;
    let script: Vec<(&'static str, Vec<u8>)> = (0..24)
        .map(|k| ("face", shifted(w, h, &rgb, drift(k))))
        .chain((0..3).map(|_| ("blank", blank.clone())))
        .chain((0..6).map(|k| ("face", shifted(w, h, &rgb, k as isize * 2))))
        .collect();
    let mut rows = Vec::new();
    for (i, (input, px)) in script.iter().enumerate() {
        let frame = RgbFrame::packed(w, h, px).unwrap();
        let t = Timestamp::from_ns((i as u64 + 1) * FRAME_NS);
        rows.push(Row {
            input,
            result: lm.detect_for_video(&frame, t).unwrap(),
        });
    }
    println!("G3 VIDEO, frame interval {FRAME_NS} ns:");
    for (i, r) in rows.iter().enumerate() {
        let x = &r.result;
        println!(
            "  {i:2} {:5} detector {:7} faces {} roi {:9} | {}",
            r.input,
            if x.detector_ran { "ran" } else { "skipped" },
            x.faces.len(),
            x.faces
                .first()
                .map_or("-".to_string(), |f| format!("{:?}", f.roi_source)),
            x.timings
        );
    }

    // The detector runs on the first frame only while the face is tracked.
    let ran: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.result.detector_ran)
        .map(|(i, _)| i)
        .collect();
    println!("  detector ran on frames {ran:?} of {}", rows.len());
    assert!(rows[0].result.detector_ran);
    for (i, r) in rows.iter().enumerate().take(24).skip(1) {
        assert!(!r.result.detector_ran, "frame {i} re-ran the detector");
        assert_eq!(r.result.faces.len(), 1, "frame {i} lost the face");
        assert_eq!(r.result.faces[0].roi_source, RoiSource::Tracking);
    }
    // Lost: the tracked ROI finds no face, which drops the track, and the
    // next frames run the detector (and find nothing).
    assert!(!rows[24].result.detector_ran);
    assert_eq!(rows[24].result.faces.len(), 0);
    for r in &rows[25..27] {
        assert!(r.result.detector_ran);
        assert_eq!(r.result.faces.len(), 0);
    }
    // Back: detected once, then tracked again.
    assert!(rows[27].result.detector_ran);
    assert_eq!(rows[27].result.faces[0].roi_source, RoiSource::Detection);
    for (i, r) in rows.iter().enumerate().skip(28) {
        assert!(!r.result.detector_ran, "frame {i} re-ran the detector");
        assert_eq!(r.result.faces[0].roi_source, RoiSource::Tracking);
    }
    let face_frames = rows.iter().filter(|r| r.input == "face").count();
    let face_detections = rows
        .iter()
        .filter(|r| r.input == "face" && r.result.detector_ran)
        .count();
    assert_eq!(face_detections, 2, "of {face_frames} face frames");

    let tracked: Vec<_> = rows
        .iter()
        .filter(|r| r.input == "face" && !r.result.detector_ran)
        .map(|r| r.result.timings)
        .collect();
    let med =
        |f: fn(&myth_face_landmarker::FrameTimings) -> u64| median(tracked.iter().map(f).collect());
    println!(
        "  tracked frames, median of {} [oracle]: preprocess {} ns, detection {} ns, landmarks {} ns, blendshapes {} ns, total {} ns",
        tracked.len(),
        med(|t| t.preprocess_ns),
        med(|t| t.detection_ns),
        med(|t| t.landmarks_ns),
        med(|t| t.blendshapes_ns),
        med(|t| t.total_ns),
    );
    assert_eq!(med(|t| t.detection_ns), 0);
}

#[test]
#[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_E2E_IMAGE"]
fn a_stale_track_is_invalidated_after_the_configured_gap() {
    let (w, h, rgb) = read_ppm(&env_path("MYTH_FACE_E2E_IMAGE"));
    let frame = RgbFrame::packed(w, h, &rgb).unwrap();
    let cfg = config(RunningMode::Video, Some(200_000_000));
    let set = models(&cfg);
    let decoded = DecodedModels::decode(&cfg, &set).unwrap();
    let mut lm = FaceLandmarker::prepare(cfg, &decoded).unwrap();
    let a = lm.detect_for_video(&frame, Timestamp(FRAME_NS)).unwrap();
    let b = lm
        .detect_for_video(&frame, Timestamp(2 * FRAME_NS))
        .unwrap();
    // A 1 000 000 000 ns pause exceeds the 200 000 000 ns limit.
    let c = lm
        .detect_for_video(&frame, Timestamp(2 * FRAME_NS + 1_000_000_000))
        .unwrap();
    println!(
        "G3 stale gap (limit 200000000 ns): detector {} / {} / {} after a 1000000000 ns pause",
        a.detector_ran, b.detector_ran, c.detector_ran
    );
    assert!(a.detector_ran && !b.detector_ran && c.detector_ran);
    assert_eq!(c.faces[0].roi_source, RoiSource::Detection);
}

#[test]
#[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_E2E_IMAGE"]
fn live_stream_keeps_only_the_newest_frame() {
    let (w, h, rgb) = read_ppm(&env_path("MYTH_FACE_E2E_IMAGE"));
    let cfg = config(RunningMode::LiveStream, None);
    let set = models(&cfg);
    let decoded = DecodedModels::decode(&cfg, &set).unwrap();
    let mut lm = FaceLandmarker::prepare(cfg, &decoded).unwrap();
    let own = || OwnedRgbFrame::new(w, h, w * 3, rgb.clone()).unwrap();
    assert_eq!(lm.submit(own(), Timestamp(10)), Ok(None));
    assert_eq!(lm.submit(own(), Timestamp(20)), Ok(Some(Timestamp(10))));
    assert_eq!(lm.submit(own(), Timestamp(30)), Ok(Some(Timestamp(20))));
    let r = lm.process_pending().expect("a pending frame").unwrap();
    assert_eq!(r.timestamp, Some(Timestamp(30)));
    assert!(lm.process_pending().is_none(), "the slot is one deep");
    assert!(
        lm.submit(own(), Timestamp(25)).is_err(),
        "older frames are refused"
    );
    println!(
        "G3 LIVE_STREAM: 3 offers, processed t=30, superseded {}",
        lm.superseded_frames()
    );
    assert_eq!(lm.superseded_frames(), 2);
}

#[test]
#[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_E2E_IMAGE"]
fn per_frame_allocation_is_attributed_to_each_stage() {
    let (w, h, rgb) = read_ppm(&env_path("MYTH_FACE_E2E_IMAGE"));
    let frame = RgbFrame::packed(w, h, &rgb).unwrap();
    let cfg = config(RunningMode::Video, None);
    let set = models(&cfg);
    let decoded = DecodedModels::decode(&cfg, &set).unwrap();
    let wrap = |s| {
        Rc::new(Measured {
            inner: s,
            bytes: Cell::new(0),
            calls: Cell::new(0),
        })
    };
    let p = ExecutionPolicy::Oracle;
    let det = wrap(prepare_stage(p, &decoded.detector, &cfg.detector.stage_spec()).unwrap());
    let lmk = wrap(prepare_stage(p, &decoded.landmarks, &cfg.landmarks.stage_spec()).unwrap());
    let bs = wrap(
        prepare_stage(
            p,
            decoded.blendshapes.as_ref().unwrap(),
            &cfg.blendshapes.stage_spec(),
        )
        .unwrap(),
    );
    let stages = Stages {
        detector: Box::new(Shared(Rc::clone(&det))),
        landmarks: Box::new(Shared(Rc::clone(&lmk))),
        blendshapes: Some(Box::new(Shared(Rc::clone(&bs)))),
    };
    let mut lm = FaceLandmarker::with_stages(cfg, stages).unwrap();

    // A detection frame, then tracked frames.
    let (b0, c0) = counters();
    lm.detect_for_video(&frame, Timestamp(FRAME_NS)).unwrap();
    let (b1, c1) = counters();
    let detection_frame = (b1 - b0, c1 - c0);
    let detector = (det.bytes.get(), det.calls.get());
    for m in [&det, &lmk, &bs] {
        m.bytes.set(0);
        m.calls.set(0);
    }
    let n = 5u64;
    let (b0, c0) = counters();
    for k in 0..n {
        let r = lm
            .detect_for_video(&frame, Timestamp((k + 2) * FRAME_NS))
            .unwrap();
        assert!(!r.detector_ran);
    }
    let (b1, c1) = counters();
    let total = ((b1 - b0) / n, (c1 - c0) / n);
    let landmarks = (lmk.bytes.get() / n, lmk.calls.get() / n);
    let blendshapes = (bs.bytes.get() / n, bs.calls.get() / n);
    let composition = (
        total.0 - landmarks.0 - blendshapes.0,
        total.1 - landmarks.1 - blendshapes.1,
    );
    println!("G3 allocation per frame [oracle] (bytes, calls):");
    println!("  detection frame total     {detection_frame:?}, of which detector run {detector:?}");
    println!("  tracked frame total       {total:?} (mean of {n})");
    println!("    landmarks stage run     {landmarks:?}");
    println!("    blendshapes stage run   {blendshapes:?}");
    println!("    composition (the rest)  {composition:?}");
    // The composition's own share stays small and bounded: the frame-sized
    // stage input tensor plus the crop buffers. What the stages allocate
    // inside `Prepared::infer` is lance-graph-tflite's, measured there by
    // AdaWorldAPI/lance-graph#2417; it is reported here, not asserted.
    assert!(
        composition.0 < 2_000_000 && composition.1 < 64,
        "the composition allocates {composition:?} per tracked frame"
    );
}
