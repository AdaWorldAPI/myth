//! The Face Landmarker composition (FLG:422-574): detector → ROI → landmarks
//! → presence → (tracking, smoothing) → blendshapes.

use std::fmt;
use std::sync::Arc;

use web_time::Instant;

use crate::blendshapes::{Blendshapes, gather_pixels};
use crate::config::{FaceLandmarkerConfig, Fit, RunningMode};
use crate::detector::{
    Anchor, Detection, decode_detections, detection_to_roi, generate_anchors, project_detection,
    weighted_nms,
};
use crate::frame::{FrameError, OwnedRgbFrame, RgbFrame, Timestamp};
use crate::geometry::{NormRect, PixelRect, SubRectTransform, encode_image, pad_roi, warp_rgb};
use crate::identity::IdentityMismatch;
use crate::landmarks::{
    Landmark, decode_landmarks, is_present, landmarks_to_roi, project_landmarks, remove_letterbox,
    sigmoid,
};
use crate::policy::ExecutionPolicy;
use crate::smoothing::LandmarkSmoother;
use crate::stage::{NeuralStage, StageError, StageKind, StageSpec, check_outputs};
use crate::timing::{FrameTimings, ns_since};
use crate::tracking::{Candidate, LatestFrameSlot, OutOfOrder, RoiSource, associate};

/// The three prepared neural stages. Blendshapes may be absent unless the
/// options request them (FLG:161-163).
pub struct Stages<'m> {
    pub detector: Box<dyn NeuralStage + 'm>,
    pub landmarks: Box<dyn NeuralStage + 'm>,
    pub blendshapes: Option<Box<dyn NeuralStage + 'm>>,
}

/// Why a landmarker could not be prepared.
#[derive(Clone, PartialEq)]
pub enum PrepareError {
    /// The configuration is inconsistent with itself.
    Config(String),
    /// Model bytes do not match the configured SHA-256.
    Identity(IdentityMismatch),
    /// A stage runs on a different lane than the configuration demands.
    PolicyMismatch {
        stage: StageKind,
        expected: ExecutionPolicy,
        got: ExecutionPolicy,
    },
    /// A stage the configuration needs was not supplied.
    MissingStage(StageKind),
    /// The model does not have the configured tensor (name, shape or type).
    Binding { stage: StageKind, message: String },
    /// The executor could not decode or prepare the model.
    Executor { stage: StageKind, message: String },
}

impl fmt::Debug for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(m) => write!(f, "configuration: {m}"),
            Self::Identity(e) => write!(f, "model identity: {e}"),
            Self::PolicyMismatch {
                stage,
                expected,
                got,
            } => {
                write!(
                    f,
                    "{stage:?} stage runs on {got}, configuration requires {expected}"
                )
            }
            Self::MissingStage(s) => write!(f, "{s:?} stage missing"),
            Self::Binding { stage, message } => write!(f, "{stage:?} binding: {message}"),
            Self::Executor { stage, message } => write!(f, "{stage:?} executor: {message}"),
        }
    }
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for PrepareError {}

impl From<IdentityMismatch> for PrepareError {
    fn from(e: IdentityMismatch) -> Self {
        Self::Identity(e)
    }
}

/// Why a frame could not be processed.
#[derive(Clone, PartialEq)]
pub enum LandmarkerError {
    /// The call does not belong to the configured running mode.
    WrongRunningMode {
        configured: RunningMode,
        call: &'static str,
    },
    /// A stream frame is not newer than the last one.
    OutOfOrder(OutOfOrder),
    Frame(FrameError),
    Stage {
        stage: StageKind,
        error: StageError,
    },
}

impl fmt::Debug for LandmarkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongRunningMode { configured, call } => {
                write!(f, "{call} is not available in running mode {configured:?}")
            }
            Self::OutOfOrder(e) => write!(f, "{e}"),
            Self::Frame(e) => write!(f, "frame: {e}"),
            Self::Stage { stage, error } => write!(f, "{stage:?} stage: {error}"),
        }
    }
}

impl fmt::Display for LandmarkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for LandmarkerError {}

/// One detected face.
#[derive(Clone, Debug, PartialEq)]
pub struct Face {
    /// 478 landmarks, image-normalised (x, y in `[0, 1]` inside the frame,
    /// z on the x scale). Smoothed when stream-mode smoothing applies to this
    /// face (face 0, `num_faces == 1`); these are what blendshapes read.
    pub landmarks: Vec<Landmark>,
    /// The unsmoothed landmarks when `landmarks` were smoothed (they feed the
    /// next-frame ROI, FLDG:349-372).
    pub unsmoothed_landmarks: Option<Vec<Landmark>>,
    /// `sigmoid(presence logit)`; always `> min_face_presence_confidence`.
    pub presence: f32,
    /// FaceMesh V2's tongue-out probability, when bound.
    pub tongue_out: Option<f32>,
    /// The ROI the landmark crop used.
    pub roi: NormRect,
    pub roi_source: RoiSource,
    /// The detection behind the ROI (image-normalised), when it came from
    /// this frame's detector.
    pub detection: Option<Detection>,
    /// Blendshape V2 scores, when requested.
    pub blendshapes: Option<Blendshapes>,
}

/// One frame's result.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceLandmarkerResult {
    /// The frame timestamp (stream modes).
    pub timestamp: Option<Timestamp>,
    pub image_width: usize,
    pub image_height: usize,
    pub faces: Vec<Face>,
    /// Whether the detector ran on this frame.
    pub detector_ran: bool,
    /// Stage timings, labelled with the execution policy.
    pub timings: FrameTimings,
}

impl FaceLandmarkerResult {
    /// The lane every neural stage of this frame ran on.
    #[must_use]
    pub fn policy(&self) -> ExecutionPolicy {
        self.timings.policy
    }
}

/// The Face Landmarker. Holds the prepared stages (resident for every frame)
/// and the stream-mode tracking state.
pub struct FaceLandmarker<'m> {
    config: FaceLandmarkerConfig,
    stages: Stages<'m>,
    specs: [StageSpec; 3],
    anchors: Vec<Anchor>,
    names: Arc<[String]>,
    /// `FACE_RECTS_NEXT_FRAME` of the last processed frame.
    tracked: Vec<NormRect>,
    last_timestamp: Option<Timestamp>,
    smoother: LandmarkSmoother,
    live: LatestFrameSlot<OwnedRgbFrame>,
}

impl fmt::Debug for FaceLandmarker<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FaceLandmarker")
            .field("policy", &self.config.execution)
            .field("running_mode", &self.config.options.running_mode)
            .field("tracked", &self.tracked.len())
            .finish_non_exhaustive()
    }
}

fn config_err<T>(m: impl Into<String>) -> Result<T, PrepareError> {
    Err(PrepareError::Config(m.into()))
}

/// Check the configuration against itself (shapes, indices, counts).
#[allow(clippy::many_single_char_names)] // one letter per config section
pub fn validate_config(c: &FaceLandmarkerConfig) -> Result<(), PrepareError> {
    let o = &c.options;
    if o.num_faces == 0 {
        return config_err("num_faces must be at least 1");
    }
    let d = &c.detector;
    let a = generate_anchors(&d.anchors);
    if a.len() != d.decode.num_boxes {
        return config_err(format!(
            "{} anchors for {} boxes",
            a.len(),
            d.decode.num_boxes
        ));
    }
    if d.input.shape != [1, d.preprocess.height, d.preprocess.width, 3] {
        return config_err("detector input shape does not match its preprocessing");
    }
    if d.boxes.len() != d.decode.num_boxes * d.decode.num_coords {
        return config_err("detector box tensor size");
    }
    if d.scores.len() != d.decode.num_boxes * d.decode.num_classes {
        return config_err("detector score tensor size");
    }
    let kp_end =
        d.decode.keypoint_coord_offset + d.decode.num_keypoints * d.decode.num_values_per_keypoint;
    if kp_end > d.decode.num_coords || d.decode.box_coord_offset + 4 > d.decode.num_coords {
        return config_err("detector coordinates exceed num_coords");
    }
    if d.decode.num_values_per_keypoint < 2 {
        return config_err("keypoints need x and y");
    }
    if d.roi.rotation_start.max(d.roi.rotation_end) >= d.decode.num_keypoints {
        return config_err("detector rotation keypoints out of range");
    }
    let l = &c.landmarks;
    if l.input.shape != [1, l.preprocess.height, l.preprocess.width, 3] {
        return config_err("landmark input shape does not match its preprocessing");
    }
    if l.num_dimensions < 2 || l.landmarks.len() != l.num_landmarks * l.num_dimensions {
        return config_err("landmark tensor size");
    }
    if l.presence.len() != 1 || l.tongue_out.as_ref().is_some_and(|t| t.len() != 1) {
        return config_err("presence / tongue tensors hold one value");
    }
    if l.tracking_roi
        .rotation_start
        .max(l.tracking_roi.rotation_end)
        >= l.num_landmarks
    {
        return config_err("tracking rotation landmarks out of range");
    }
    let b = &c.blendshapes;
    if b.input.shape != [1, b.landmark_indices.len(), 2] {
        return config_err("blendshape input shape does not match the landmark selection");
    }
    if b.output.len() != b.output_names.len() {
        return config_err("blendshape output size does not match the names");
    }
    if b.landmark_indices.iter().any(|&i| i >= l.num_landmarks) {
        return config_err("blendshape landmark index out of range");
    }
    Ok(())
}

impl<'m> FaceLandmarker<'m> {
    /// Assemble a landmarker from already prepared stages. Every stage must
    /// run on `config.execution`; a mismatch is refused, never adapted.
    pub fn with_stages(
        config: FaceLandmarkerConfig,
        stages: Stages<'m>,
    ) -> Result<Self, PrepareError> {
        validate_config(&config)?;
        let check = |stage: StageKind, s: &dyn NeuralStage| {
            if s.policy() == config.execution {
                Ok(())
            } else {
                Err(PrepareError::PolicyMismatch {
                    stage,
                    expected: config.execution,
                    got: s.policy(),
                })
            }
        };
        check(StageKind::Detector, stages.detector.as_ref())?;
        check(StageKind::Landmarks, stages.landmarks.as_ref())?;
        match &stages.blendshapes {
            Some(b) => check(StageKind::Blendshapes, b.as_ref())?,
            None if config.options.output_face_blendshapes => {
                return Err(PrepareError::MissingStage(StageKind::Blendshapes));
            }
            None => {}
        }
        let specs = [
            config.detector.stage_spec(),
            config.landmarks.stage_spec(),
            config.blendshapes.stage_spec(),
        ];
        Ok(Self {
            anchors: generate_anchors(&config.detector.anchors),
            names: config.blendshapes.output_names.iter().cloned().collect(),
            smoother: LandmarkSmoother::new(config.smoothing.clone()),
            specs,
            stages,
            config,
            tracked: Vec::new(),
            last_timestamp: None,
            live: LatestFrameSlot::default(),
        })
    }

    #[must_use]
    pub fn config(&self) -> &FaceLandmarkerConfig {
        &self.config
    }

    /// The lane every neural stage runs on.
    #[must_use]
    pub fn policy(&self) -> ExecutionPolicy {
        self.config.execution
    }

    /// IMAGE mode: detect on one independent image (FLG:516-527).
    pub fn detect(
        &mut self,
        frame: &RgbFrame<'_>,
    ) -> Result<FaceLandmarkerResult, LandmarkerError> {
        self.require(RunningMode::Image, "detect")?;
        self.process(frame, None)
    }

    /// VIDEO mode: process the next frame; `timestamp` must increase strictly.
    pub fn detect_for_video(
        &mut self,
        frame: &RgbFrame<'_>,
        timestamp: Timestamp,
    ) -> Result<FaceLandmarkerResult, LandmarkerError> {
        self.require(RunningMode::Video, "detect_for_video")?;
        self.check_order(timestamp)?;
        self.process(frame, Some(timestamp))
    }

    /// LIVE_STREAM mode: offer a frame. A newer frame supersedes one not yet
    /// processed (returned as `Some(superseded timestamp)`); a frame not
    /// newer than every frame offered or processed before is refused.
    pub fn submit(
        &mut self,
        frame: OwnedRgbFrame,
        timestamp: Timestamp,
    ) -> Result<Option<Timestamp>, LandmarkerError> {
        self.require(RunningMode::LiveStream, "submit")?;
        self.check_order(timestamp)?;
        self.live
            .offer(timestamp, frame)
            .map_err(LandmarkerError::OutOfOrder)
    }

    /// LIVE_STREAM mode: process the newest offered frame, if any.
    pub fn process_pending(&mut self) -> Option<Result<FaceLandmarkerResult, LandmarkerError>> {
        if let Err(e) = self.require(RunningMode::LiveStream, "process_pending") {
            return Some(Err(e));
        }
        let (t, frame) = self.live.take()?;
        Some(self.process(&frame.as_frame(), Some(t)))
    }

    /// How many live-stream frames were superseded before processing.
    #[must_use]
    pub fn superseded_frames(&self) -> u64 {
        self.live.superseded()
    }

    /// Drop the tracked ROIs and the smoothing state: the next stream frame
    /// runs the detector from scratch. For a scene cut, a camera switch, or
    /// any caller-side knowledge that the previous observation is stale.
    pub fn invalidate_tracking(&mut self) {
        self.tracked.clear();
        self.smoother.reset();
    }

    /// The ROIs the next stream frame will start from.
    #[must_use]
    pub fn tracked_rois(&self) -> &[NormRect] {
        &self.tracked
    }

    fn require(&self, mode: RunningMode, call: &'static str) -> Result<(), LandmarkerError> {
        if self.config.options.running_mode == mode {
            Ok(())
        } else {
            Err(LandmarkerError::WrongRunningMode {
                configured: self.config.options.running_mode,
                call,
            })
        }
    }

    fn check_order(&self, t: Timestamp) -> Result<(), LandmarkerError> {
        match self.last_timestamp {
            Some(latest) if t <= latest => Err(LandmarkerError::OutOfOrder(OutOfOrder {
                latest,
                offered: t,
            })),
            _ => Ok(()),
        }
    }

    /// Process one frame. A failed stream frame still consumes its timestamp
    /// and invalidates the tracking state: its observation is lost, so the
    /// previous ROIs are not carried past it.
    fn process(
        &mut self,
        frame: &RgbFrame<'_>,
        t: Option<Timestamp>,
    ) -> Result<FaceLandmarkerResult, LandmarkerError> {
        let result = self.process_frame(frame, t);
        if result.is_err() && self.config.options.running_mode.is_stream() {
            self.invalidate_tracking();
            self.last_timestamp = t.or(self.last_timestamp);
        }
        result
    }

    fn process_frame(
        &mut self,
        frame: &RgbFrame<'_>,
        t: Option<Timestamp>,
    ) -> Result<FaceLandmarkerResult, LandmarkerError> {
        let start = Instant::now();
        let mut tm = FrameTimings::new(self.config.execution);
        let (w, h) = (frame.width(), frame.height());
        let o = self.config.options.clone();
        let stream = o.running_mode.is_stream();

        if stream
            && let (Some(gap), Some(last), Some(now)) =
                (o.max_tracking_gap_ns, self.last_timestamp, t)
            && now.ns().saturating_sub(last.ns()) > gap
        {
            self.invalidate_tracking();
        }

        // FLG:482-498: skip the detector iff enough faces are tracked.
        let run_detector = !stream || self.tracked.len() < o.num_faces;
        let detected = if run_detector {
            self.detect_faces(frame, &mut tm)?
        } else {
            Vec::new()
        };
        let det_rects: Vec<NormRect> = detected.iter().map(|(_, r)| *r).collect();
        let mut candidates = if stream {
            associate(&self.tracked, &det_rects, o.min_tracking_confidence)
        } else {
            det_rects
                .iter()
                .enumerate()
                .map(|(i, &rect)| Candidate {
                    rect,
                    source: RoiSource::Detection,
                    detection: Some(i),
                })
                .collect()
        };
        // FLG:436-440.
        candidates.truncate(o.num_faces);

        let mut faces = Vec::new();
        let mut next = Vec::new();
        for c in candidates {
            if !c.rect.is_valid() {
                continue;
            }
            let (landmarks, presence, tongue_out) = self.run_landmarks(frame, &c.rect, &mut tm)?;
            // FLDG:320-324, 343-345, 370-372: absent faces emit nothing.
            if !is_present(presence, o.min_face_presence_confidence) {
                continue;
            }
            let t0 = Instant::now();
            if stream
                && let Some(r) =
                    landmarks_to_roi(&landmarks, &self.config.landmarks.tracking_roi, w, h)
            {
                next.push(r);
            }
            tm.landmarks_ns += ns_since(t0);
            faces.push(Face {
                landmarks,
                unsmoothed_landmarks: None,
                presence,
                tongue_out,
                roi: c.rect,
                roi_source: c.source,
                detection: c.detection.map(|i| detected[i].0.clone()),
                blendshapes: None,
            });
        }
        self.tracked = next;

        // FLG:462-474, FLDG:587-619: smooth face 0 in stream mode with one face.
        if stream && o.num_faces == 1 && self.config.smoothing.enabled {
            match (faces.first_mut(), t) {
                (Some(face), Some(t)) => {
                    let smoothed = self.smoother.apply(&face.landmarks, t, w, h);
                    face.unsmoothed_landmarks =
                        Some(std::mem::replace(&mut face.landmarks, smoothed));
                }
                _ => self.smoother.reset(),
            }
        }

        // FLDG:623-640: blendshapes on the (smoothed) landmarks.
        if o.output_face_blendshapes {
            for face in &mut faces {
                face.blendshapes = Some(self.run_blendshapes(&face.landmarks, w, h, &mut tm)?);
            }
        }

        self.last_timestamp = t.or(self.last_timestamp);
        tm.total_ns = ns_since(start);
        Ok(FaceLandmarkerResult {
            timestamp: t,
            image_width: w,
            image_height: h,
            faces,
            detector_ran: run_detector,
            timings: tm,
        })
    }

    /// Detector stage: letterbox → infer → decode → weighted NMS → letterbox
    /// removal → `num_faces` clip → ROIs (FDG:350-455).
    fn detect_faces(
        &self,
        frame: &RgbFrame<'_>,
        tm: &mut FrameTimings,
    ) -> Result<Vec<(Detection, NormRect)>, LandmarkerError> {
        let cfg = &self.config.detector;
        let (w, h) = (frame.width(), frame.height());
        let t0 = Instant::now();
        let pre = &cfg.preprocess;
        let mut roi = PixelRect::whole_image(w, h);
        // The padding is carried by the letterboxed ROI and so by its matrix.
        let _padding = pad_roi(pre.width, pre.height, pre.fit == Fit::Letterbox, &mut roi);
        let pixels = warp_rgb(frame, &roi, pre.width, pre.height, pre.border);
        let input = encode_image(&pixels, pre, self.stages.detector.input_encoding());
        tm.preprocess_ns += ns_since(t0);

        let t1 = Instant::now();
        let stage = |error| LandmarkerError::Stage {
            stage: StageKind::Detector,
            error,
        };
        let outs = self.stages.detector.run(vec![input]).map_err(stage)?;
        check_outputs(&self.specs[0].outputs, &outs).map_err(stage)?;
        let raw = decode_detections(
            &cfg.decode,
            &self.anchors,
            outs[0].as_f32().map_err(stage)?,
            outs[1].as_f32().map_err(stage)?,
            self.config.options.min_face_detection_confidence,
        );
        let kept = weighted_nms(&raw, &cfg.nms);
        // MATRIX of the letterboxed ROI: tensor → image (I2T:174-179, FDG:406-410).
        let m = SubRectTransform::new(&roi, w, h);
        let out: Vec<(Detection, NormRect)> = kept
            .iter()
            .map(|d| project_detection(d, &m))
            .take(self.config.options.num_faces)
            .filter_map(|d| detection_to_roi(&d, &cfg.roi, w, h).map(|r| (d, r)))
            .collect();
        tm.detection_ns += ns_since(t1);
        Ok(out)
    }

    /// Landmark stage on one ROI: crop → infer → landmarks, presence, tongue.
    fn run_landmarks(
        &self,
        frame: &RgbFrame<'_>,
        rect: &NormRect,
        tm: &mut FrameTimings,
    ) -> Result<(Vec<Landmark>, f32, Option<f32>), LandmarkerError> {
        let cfg = &self.config.landmarks;
        let (w, h) = (frame.width(), frame.height());
        let t0 = Instant::now();
        let pre = &cfg.preprocess;
        let mut roi = rect.to_pixels(w, h);
        let padding = pad_roi(pre.width, pre.height, pre.fit == Fit::Letterbox, &mut roi);
        let pixels = warp_rgb(frame, &roi, pre.width, pre.height, pre.border);
        let input = encode_image(&pixels, pre, self.stages.landmarks.input_encoding());
        tm.preprocess_ns += ns_since(t0);

        let t1 = Instant::now();
        let stage = |error| LandmarkerError::Stage {
            stage: StageKind::Landmarks,
            error,
        };
        let outs = self.stages.landmarks.run(vec![input]).map_err(stage)?;
        check_outputs(&self.specs[1].outputs, &outs).map_err(stage)?;
        let crop = remove_letterbox(
            &decode_landmarks(outs[0].as_f32().map_err(stage)?, cfg),
            &padding,
        );
        let landmarks = project_landmarks(&crop, rect, w, h);
        let presence = sigmoid(outs[1].as_f32().map_err(stage)?[0]);
        let tongue = match outs.get(2) {
            Some(t) => Some(t.as_f32().map_err(stage)?[0]),
            None => None,
        };
        tm.landmarks_ns += ns_since(t1);
        Ok((landmarks, presence, tongue))
    }

    /// Blendshape stage on one face's image-normalised landmarks.
    fn run_blendshapes(
        &self,
        landmarks: &[Landmark],
        w: usize,
        h: usize,
        tm: &mut FrameTimings,
    ) -> Result<Blendshapes, LandmarkerError> {
        let t0 = Instant::now();
        let stage = |error| LandmarkerError::Stage {
            stage: StageKind::Blendshapes,
            error,
        };
        let cfg = &self.config.blendshapes;
        let Some(model) = &self.stages.blendshapes else {
            // with_stages refuses this combination.
            return Err(stage(StageError::Execution(
                "blendshape stage missing".into(),
            )));
        };
        let points = gather_pixels(landmarks, &cfg.landmark_indices, w, h)
            .ok_or_else(|| stage(StageError::Execution("landmark index out of range".into())))?;
        let input = crate::stage::StageTensor::f32(cfg.input.shape.clone(), points);
        let outs = model.run(vec![input]).map_err(stage)?;
        check_outputs(&self.specs[2].outputs, &outs).map_err(stage)?;
        let scores = outs[0].as_f32().map_err(stage)?.to_vec();
        tm.blendshapes_ns += ns_since(t0);
        Ok(Blendshapes::new(Arc::clone(&self.names), scores))
    }
}
