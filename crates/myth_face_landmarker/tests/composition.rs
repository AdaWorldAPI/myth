//! The composition and the Tasks tracking contract with scripted stages (no
//! models): detector skip while tracked, ROI feedback, presence loss and
//! re-detection, smoothing feeding blendshapes, num_faces clipping, running
//! modes, timestamp order, latest-wins live input, and invalidation.
//!
//! The scripted stages report the oracle policy because the landmarker
//! refuses any stage whose lane differs from the configuration; they compute
//! nothing a model would.

#![allow(clippy::float_cmp)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use myth_face_landmarker::blendshapes::gather_pixels;
use myth_face_landmarker::detector::generate_anchors;
use myth_face_landmarker::{
    ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig, LandmarkerError, NeuralStage,
    OwnedRgbFrame, PrepareError, RgbFrame, RoiSource, RunningMode, StageError, StageKind,
    StageTensor, Stages, Timestamp,
};

/// Tensor-normalised face boxes `(cx, cy, w, h, logit)` the detector emits.
type Faces = Rc<RefCell<Vec<(f32, f32, f32, f32, f32)>>>;

struct ScriptedDetector {
    faces: Faces,
    calls: Rc<Cell<usize>>,
}

impl NeuralStage for ScriptedDetector {
    fn policy(&self) -> ExecutionPolicy {
        ExecutionPolicy::Oracle
    }
    fn run(&self, inputs: Vec<StageTensor>) -> Result<Vec<StageTensor>, StageError> {
        assert_eq!(inputs[0].shape, vec![1, 128, 128, 3]);
        self.calls.set(self.calls.get() + 1);
        let cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
        let anchors = generate_anchors(&cfg.detector.anchors);
        let mut boxes = vec![0f32; 896 * 16];
        let mut scores = vec![-50f32; 896];
        for &(cx, cy, w, h, logit) in self.faces.borrow().iter() {
            // The anchor nearest the centre on the 16×16 stride-8 grid.
            let i = (((cy * 16.0) as usize) * 16 + (cx * 16.0) as usize) * 2;
            let a = anchors[i];
            let b = &mut boxes[i * 16..i * 16 + 16];
            b[0] = (cx - a.x_center) * 128.0;
            b[1] = (cy - a.y_center) * 128.0;
            b[2] = w * 128.0;
            b[3] = h * 128.0;
            // Eyes level, a quarter width either side of the centre.
            b[4] = (cx - w / 4.0 - a.x_center) * 128.0;
            b[5] = (cy - h / 8.0 - a.y_center) * 128.0;
            b[6] = (cx + w / 4.0 - a.x_center) * 128.0;
            b[7] = (cy - h / 8.0 - a.y_center) * 128.0;
            scores[i] = logit;
        }
        Ok(vec![
            StageTensor::f32(vec![1, 896, 16], boxes),
            StageTensor::f32(vec![1, 896, 1], scores),
        ])
    }
}

/// A 478-point face in crop pixels (256²): a ring, 33/263 level.
fn crop_face() -> Vec<f32> {
    let mut v = Vec::with_capacity(478 * 3);
    for i in 0..478 {
        let t = i as f32 / 478.0 * std::f32::consts::TAU;
        v.extend_from_slice(&[128.0 + 64.0 * t.cos(), 128.0 + 80.0 * t.sin(), -3.0]);
    }
    v[33 * 3..33 * 3 + 2].copy_from_slice(&[96.0, 110.0]);
    v[263 * 3..263 * 3 + 2].copy_from_slice(&[160.0, 110.0]);
    v
}

struct ScriptedLandmarks {
    presence_logit: Rc<Cell<f32>>,
    calls: Rc<Cell<usize>>,
}

impl NeuralStage for ScriptedLandmarks {
    fn policy(&self) -> ExecutionPolicy {
        ExecutionPolicy::Oracle
    }
    fn run(&self, inputs: Vec<StageTensor>) -> Result<Vec<StageTensor>, StageError> {
        assert_eq!(inputs[0].shape, vec![1, 256, 256, 3]);
        let v = inputs[0].as_f32()?;
        assert!(
            v.iter().all(|x| (0.0..=1.0).contains(x)),
            "landmark input is [0, 1]"
        );
        self.calls.set(self.calls.get() + 1);
        if self.presence_logit.get().is_nan() {
            return Err(StageError::Execution("scripted failure".into()));
        }
        Ok(vec![
            StageTensor::f32(vec![1, 1, 1, 1434], crop_face()),
            StageTensor::f32(vec![1, 1, 1, 1], vec![self.presence_logit.get()]),
            StageTensor::f32(vec![1, 1], vec![0.25]),
        ])
    }
}

struct ScriptedBlendshapes {
    last_input: Rc<RefCell<Vec<f32>>>,
}

impl NeuralStage for ScriptedBlendshapes {
    fn policy(&self) -> ExecutionPolicy {
        ExecutionPolicy::Oracle
    }
    fn run(&self, inputs: Vec<StageTensor>) -> Result<Vec<StageTensor>, StageError> {
        assert_eq!(inputs[0].shape, vec![1, 146, 2]);
        *self.last_input.borrow_mut() = inputs[0].as_f32()?.to_vec();
        Ok(vec![StageTensor::f32(
            vec![52],
            (0..52).map(|i| i as f32 / 52.0).collect(),
        )])
    }
}

struct Rig {
    faces: Faces,
    detector_calls: Rc<Cell<usize>>,
    landmark_calls: Rc<Cell<usize>>,
    presence: Rc<Cell<f32>>,
    blend_input: Rc<RefCell<Vec<f32>>>,
}

impl Rig {
    fn new() -> Self {
        Self {
            faces: Rc::new(RefCell::new(vec![(0.5, 0.5, 0.25, 0.25, 8.0)])),
            detector_calls: Rc::default(),
            landmark_calls: Rc::default(),
            presence: Rc::new(Cell::new(4.0)),
            blend_input: Rc::default(),
        }
    }

    fn stages(&self, blendshapes: bool) -> Stages<'static> {
        Stages {
            detector: Box::new(ScriptedDetector {
                faces: Rc::clone(&self.faces),
                calls: Rc::clone(&self.detector_calls),
            }),
            landmarks: Box::new(ScriptedLandmarks {
                presence_logit: Rc::clone(&self.presence),
                calls: Rc::clone(&self.landmark_calls),
            }),
            blendshapes: blendshapes.then(|| {
                Box::new(ScriptedBlendshapes {
                    last_input: Rc::clone(&self.blend_input),
                }) as Box<dyn NeuralStage>
            }),
        }
    }

    fn landmarker(&self, mode: RunningMode, num_faces: usize) -> FaceLandmarker<'static> {
        let mut cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
        cfg.options.running_mode = mode;
        cfg.options.num_faces = num_faces;
        cfg.options.output_face_blendshapes = true;
        FaceLandmarker::with_stages(cfg, self.stages(true)).expect("prepare")
    }
}

const W: usize = 256;
const H: usize = 256;

fn pixels() -> Vec<u8> {
    (0..W * H * 3).map(|i| (i % 251) as u8).collect()
}

#[test]
fn image_mode_detects_every_image_and_projects_into_the_frame() {
    let rig = Rig::new();
    let mut lm = rig.landmarker(RunningMode::Image, 1);
    let px = pixels();
    let f = RgbFrame::packed(W, H, &px).unwrap();
    for n in 1..=2 {
        let r = lm.detect(&f).unwrap();
        assert!(r.detector_ran);
        assert_eq!(rig.detector_calls.get(), n);
        assert_eq!(r.policy(), ExecutionPolicy::Oracle);
        assert_eq!(r.timings.policy, ExecutionPolicy::Oracle);
        assert_eq!(r.faces.len(), 1);
        let face = &r.faces[0];
        assert_eq!(face.roi_source, RoiSource::Detection);
        let det = face.detection.as_ref().unwrap();
        assert!((det.width - 0.25).abs() < 1e-5 && (det.xmin - 0.375).abs() < 1e-5);
        // ROI = detection box ×1.5, level eyes → no rotation.
        assert!((face.roi.width - 0.375).abs() < 1e-5 && (face.roi.x_center - 0.5).abs() < 1e-5);
        assert!(face.roi.rotation.abs() < 1e-5);
        // Crop pixel (96, 110) of 256 → 0.3125 + 0.375 · (96/256) of the frame.
        let l33 = face.landmarks[33];
        assert!((l33.x - (0.3125 + 0.375 * 0.375)).abs() < 1e-5, "{l33:?}");
        assert!((l33.y - (0.3125 + 0.375 * 110.0 / 256.0)).abs() < 1e-5);
        // z = −3/256 of the crop, scaled by the ROI width fraction.
        assert!((l33.z - (-3.0 / 256.0 * 0.375)).abs() < 1e-6);
        assert!((face.presence - 1.0 / (1.0 + (-4.0f32).exp())).abs() < 1e-7);
        assert_eq!(face.tongue_out, Some(0.25));
        assert!(
            face.unsmoothed_landmarks.is_none(),
            "IMAGE mode never smooths"
        );
        let b = face.blendshapes.as_ref().unwrap();
        assert_eq!(b.get("_neutral"), Some(0.0));
        assert_eq!(b.scores().len(), 52);
    }
    // No tracking state is kept in IMAGE mode.
    assert_eq!(lm.tracked_rois().len(), 0);
}

#[test]
fn video_mode_tracks_skips_the_detector_and_redetects_when_lost() {
    let rig = Rig::new();
    let mut lm = rig.landmarker(RunningMode::Video, 1);
    let px = pixels();
    let f = RgbFrame::packed(W, H, &px).unwrap();
    let ms33 = 33_333_333;

    let r1 = lm.detect_for_video(&f, Timestamp(ms33)).unwrap();
    assert!(r1.detector_ran);
    assert_eq!(r1.faces[0].roi_source, RoiSource::Detection);
    assert_eq!(lm.tracked_rois().len(), 1);

    // Tracked faces ≥ num_faces: the detector is skipped, the ROI comes
    // from last frame's (unsmoothed) landmarks.
    let r2 = lm.detect_for_video(&f, Timestamp(2 * ms33)).unwrap();
    assert!(!r2.detector_ran);
    assert_eq!(rig.detector_calls.get(), 1);
    assert_eq!(r2.faces[0].roi_source, RoiSource::Tracking);
    assert!(r2.faces[0].detection.is_none());
    // The tracking ROI is the squared landmark bound ×1.5, from frame 1.
    let lms = r1.faces[0].unsmoothed_landmarks.as_ref().unwrap();
    let (x0, x1) = lms
        .iter()
        .fold((1f32, 0f32), |(a, b), l| (a.min(l.x), b.max(l.x)));
    let (y0, y1) = lms
        .iter()
        .fold((1f32, 0f32), |(a, b), l| (a.min(l.y), b.max(l.y)));
    let side = (x1 - x0).max(y1 - y0) * 1.5;
    assert!(
        (r2.faces[0].roi.width - side).abs() < 1e-5,
        "{:?} vs {side}",
        r2.faces[0].roi
    );

    // Presence lost: no face, no tracked ROI.
    rig.presence.set(-4.0);
    let r3 = lm.detect_for_video(&f, Timestamp(3 * ms33)).unwrap();
    assert!(!r3.detector_ran);
    assert_eq!(r3.faces.len(), 0);
    assert_eq!(lm.tracked_rois().len(), 0);

    // Next frame re-detects.
    rig.presence.set(4.0);
    let r4 = lm.detect_for_video(&f, Timestamp(4 * ms33)).unwrap();
    assert!(r4.detector_ran);
    assert_eq!(rig.detector_calls.get(), 2);
    assert_eq!(r4.faces[0].roi_source, RoiSource::Detection);
}

#[test]
fn smoothed_landmarks_feed_blendshapes_only_with_one_face() {
    let rig = Rig::new();
    let mut lm = rig.landmarker(RunningMode::Video, 1);
    let px = pixels();
    let f = RgbFrame::packed(W, H, &px).unwrap();
    for k in 1..=3u64 {
        let r = lm.detect_for_video(&f, Timestamp(k * 33_333_333)).unwrap();
        let face = &r.faces[0];
        assert!(face.unsmoothed_landmarks.is_some());
        let cfg = lm.config();
        let want = gather_pixels(&face.landmarks, &cfg.blendshapes.landmark_indices, W, H).unwrap();
        assert_eq!(
            *rig.blend_input.borrow(),
            want,
            "blendshapes read the smoothed landmarks"
        );
    }
    // num_faces = 2: no smoothing (FLG:462-474).
    let rig = Rig::new();
    let mut lm = rig.landmarker(RunningMode::Video, 2);
    let r = lm.detect_for_video(&f, Timestamp(1)).unwrap();
    assert!(r.faces[0].unsmoothed_landmarks.is_none());
}

#[test]
fn num_faces_clips_after_nms_and_fewer_tracked_faces_trigger_detection() {
    let rig = Rig::new();
    *rig.faces.borrow_mut() = vec![(0.3, 0.3, 0.2, 0.2, 6.0), (0.7, 0.7, 0.2, 0.2, 9.0)];
    let px = pixels();
    let f = RgbFrame::packed(W, H, &px).unwrap();
    let mut one = rig.landmarker(RunningMode::Image, 1);
    let r = one.detect(&f).unwrap();
    assert_eq!(r.faces.len(), 1);
    // The best score survives the clip.
    assert!((r.faces[0].roi.x_center - 0.7).abs() < 1e-4);
    // Two tracked faces with num_faces = 2: the detector is skipped.
    let mut two = rig.landmarker(RunningMode::Video, 2);
    let r = two.detect_for_video(&f, Timestamp(10)).unwrap();
    assert_eq!(r.faces.len(), 2);
    let r = two.detect_for_video(&f, Timestamp(20)).unwrap();
    assert!(!r.detector_ran);
    assert!(r.faces.iter().all(|f| f.roi_source == RoiSource::Tracking));

    // One tracked face with num_faces = 2: the detector runs every frame,
    // and its detection replaces the overlapping tracked ROI (IoU > 0.5)
    // instead of duplicating the face.
    let rig = Rig::new();
    let mut lm = rig.landmarker(RunningMode::Video, 2);
    assert_eq!(
        lm.detect_for_video(&f, Timestamp(10)).unwrap().faces.len(),
        1
    );
    let r = lm.detect_for_video(&f, Timestamp(20)).unwrap();
    assert!(r.detector_ran);
    assert_eq!(r.faces.len(), 1);
    assert_eq!(r.faces[0].roi_source, RoiSource::Detection);
}

#[test]
fn no_detection_means_no_landmark_inference() {
    let rig = Rig::new();
    rig.faces.borrow_mut().clear();
    let mut lm = rig.landmarker(RunningMode::Image, 1);
    let px = pixels();
    let r = lm.detect(&RgbFrame::packed(W, H, &px).unwrap()).unwrap();
    assert_eq!(r.faces.len(), 0);
    assert_eq!(rig.landmark_calls.get(), 0);
}

#[test]
fn stream_timestamps_must_increase_and_calls_must_match_the_mode() {
    let rig = Rig::new();
    let px = pixels();
    let f = RgbFrame::packed(W, H, &px).unwrap();
    let mut lm = rig.landmarker(RunningMode::Video, 1);
    lm.detect_for_video(&f, Timestamp(5)).unwrap();
    for t in [5, 4] {
        assert!(matches!(
            lm.detect_for_video(&f, Timestamp(t)),
            Err(LandmarkerError::OutOfOrder(_))
        ));
    }
    assert!(matches!(
        lm.detect(&f),
        Err(LandmarkerError::WrongRunningMode { .. })
    ));
    let mut img = rig.landmarker(RunningMode::Image, 1);
    assert!(matches!(
        img.detect_for_video(&f, Timestamp(1)),
        Err(LandmarkerError::WrongRunningMode { .. })
    ));
}

#[test]
fn a_failed_stream_frame_consumes_its_timestamp_and_drops_the_track() {
    let rig = Rig::new();
    let px = pixels();
    let f = RgbFrame::packed(W, H, &px).unwrap();
    let mut lm = rig.landmarker(RunningMode::Video, 1);
    lm.detect_for_video(&f, Timestamp(10)).unwrap();
    assert_eq!(lm.tracked_rois().len(), 1);
    rig.presence.set(f32::NAN);
    assert!(matches!(
        lm.detect_for_video(&f, Timestamp(20)),
        Err(LandmarkerError::Stage {
            stage: StageKind::Landmarks,
            ..
        })
    ));
    assert_eq!(lm.tracked_rois().len(), 0);
    assert!(matches!(
        lm.detect_for_video(&f, Timestamp(20)),
        Err(LandmarkerError::OutOfOrder(_))
    ));
    rig.presence.set(4.0);
    assert!(lm.detect_for_video(&f, Timestamp(30)).unwrap().detector_ran);
}

#[test]
fn live_stream_is_latest_wins_and_never_out_of_order() {
    let rig = Rig::new();
    let mut lm = rig.landmarker(RunningMode::LiveStream, 1);
    let frame = || OwnedRgbFrame::new(W, H, W * 3, pixels()).unwrap();
    assert_eq!(lm.submit(frame(), Timestamp(10)).unwrap(), None);
    assert_eq!(
        lm.submit(frame(), Timestamp(20)).unwrap(),
        Some(Timestamp(10))
    );
    assert_eq!(
        lm.submit(frame(), Timestamp(30)).unwrap(),
        Some(Timestamp(20))
    );
    assert_eq!(lm.superseded_frames(), 2);
    let r = lm.process_pending().unwrap().unwrap();
    assert_eq!(r.timestamp, Some(Timestamp(30)));
    assert_eq!(
        rig.landmark_calls.get(),
        1,
        "superseded frames are never processed"
    );
    assert!(lm.process_pending().is_none());
    assert!(matches!(
        lm.submit(frame(), Timestamp(25)),
        Err(LandmarkerError::OutOfOrder(_))
    ));
    assert!(lm.submit(frame(), Timestamp(40)).is_ok());
    let r = lm.process_pending().unwrap().unwrap();
    assert!(!r.detector_ran, "tracking carries over between live frames");
}

#[test]
fn stale_observations_are_invalidated() {
    let rig = Rig::new();
    let px = pixels();
    let f = RgbFrame::packed(W, H, &px).unwrap();
    let mut cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
    cfg.options.running_mode = RunningMode::Video;
    cfg.options.max_tracking_gap_ns = Some(100_000_000);
    let mut lm = FaceLandmarker::with_stages(cfg, rig.stages(false)).unwrap();
    assert!(lm.detect_for_video(&f, Timestamp(0)).unwrap().detector_ran);
    assert!(
        !lm.detect_for_video(&f, Timestamp(33_000_000))
            .unwrap()
            .detector_ran
    );
    // A gap beyond 100 000 000 ns drops the tracked ROI.
    assert!(
        lm.detect_for_video(&f, Timestamp(1_000_000_000))
            .unwrap()
            .detector_ran
    );
    // Explicit invalidation does the same.
    assert!(
        !lm.detect_for_video(&f, Timestamp(1_033_000_000))
            .unwrap()
            .detector_ran
    );
    lm.invalidate_tracking();
    assert_eq!(lm.tracked_rois().len(), 0);
    assert!(
        lm.detect_for_video(&f, Timestamp(1_066_000_000))
            .unwrap()
            .detector_ran
    );
}

#[test]
fn preparation_refuses_inconsistent_setups() {
    let rig = Rig::new();
    let mut cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
    cfg.options.output_face_blendshapes = true;
    assert!(matches!(
        FaceLandmarker::with_stages(cfg.clone(), rig.stages(false)),
        Err(PrepareError::MissingStage(StageKind::Blendshapes))
    ));
    let mut bad = cfg.clone();
    bad.blendshapes.landmark_indices[0] = 478;
    assert!(matches!(
        FaceLandmarker::with_stages(bad, rig.stages(true)),
        Err(PrepareError::Config(_))
    ));
    let mut bad = cfg.clone();
    bad.blendshapes.output_names.pop();
    assert!(matches!(
        FaceLandmarker::with_stages(bad, rig.stages(true)),
        Err(PrepareError::Config(_))
    ));
    let mut bad = cfg;
    bad.options.num_faces = 0;
    assert!(matches!(
        FaceLandmarker::with_stages(bad, rig.stages(true)),
        Err(PrepareError::Config(_))
    ));
}

#[test]
fn the_policy_is_explicit_and_labelled_oracle() {
    let p = ExecutionPolicy::Oracle;
    assert_eq!(p.label(), "oracle");
    assert!(!p.is_production());
    assert!(format!("{p}").starts_with("oracle"));
    assert!(format!("{p:?}").contains("oracle"));
    let cfg = FaceLandmarkerConfig::float16_v1(p);
    assert_eq!(cfg.execution, ExecutionPolicy::Oracle);
}
