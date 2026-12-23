//! Native MediaPipe **Face Landmarker** (Tasks API) composition for the
//! `face_landmarker.task` float16/1 bundle: our own polyfill of the Tasks
//! graph, with every neural stage executed by lance-graph-tflite.
//!
//! The pipeline (FLG:422-574, cited against MediaPipe `c2dfc22b`):
//!
//! 1. **Detector** (BlazeFace short range, 128×128): letterbox, infer,
//!    decode against 896 SSD anchors, weighted NMS, letterbox removal,
//!    clip to `num_faces`, detection → rotated ROI ×1.5 ([`detector`]).
//! 2. **Landmarks** (FaceMesh V2, 256×256): stretch-crop the rotated ROI,
//!    infer, project 478×3 landmarks back to the frame, presence gate,
//!    tongue-out ([`landmarks`]).
//! 3. **Tracking** (VIDEO / LIVE_STREAM): the next frame's ROI comes from
//!    the unsmoothed landmarks; the detector is skipped while enough faces are
//!    tracked; fresh detections de-duplicate tracked ROIs by IoU; OneEuro
//!    smoothing of face 0 when `num_faces == 1` ([`tracking`], [`smoothing`]).
//! 4. **Blendshapes** (Blendshape V2): gather 146 landmarks as frame pixels,
//!    infer, 52 named scores ([`blendshapes`]).
//! 5. **Playback**: readings of some film frames, glided to any moment
//!    ([`readings`]).
//!
//! # Configuration, not code
//!
//! Model identity (SHA-256), tensor bindings (name + shape), preprocessing,
//! the landmark gather, the output names and the execution policy are data in
//! [`FaceLandmarkerConfig`]; [`FaceLandmarkerConfig::float16_v1`] is the
//! bundle's configuration with each value cited.
//!
//! # Execution policy (EXO-630)
//!
//! The composition talks to stages only through [`NeuralStage`]. The only
//! lane today is [`ExecutionPolicy::Oracle`]: lance-graph-tflite
//! `Config::parity(Rounding::Double)` + `exec::Reference`, bit-exact with
//! LiteRT `BUILTIN_REF`. It is an evidence lane, not production; it must be
//! chosen explicitly and every result and timing record names it. A future
//! admitted lane is one new [`ExecutionPolicy`] variant plus one arm in
//! `oracle::prepare_stage`.
//!
//! The executor is behind the non-default `lance-graph` feature; without it
//! the crate is the pure composition (stages can be supplied through
//! [`FaceLandmarker::with_stages`]).
//!
//! # Left and right
//!
//! Topology names sides from the **subject's** view ([`topology`]). Nothing
//! is mirrored inside the pipeline; display mirroring is the consumer's job.
//! Blendshape names are MediaPipe's verbatim; the source does not say
//! whether `…Left` means the subject's or the image's left (spec OPEN-7).

pub mod blendshapes;
pub mod config;
pub mod detector;
pub mod frame;
pub mod geometry;
pub mod identity;
pub mod landmarker;
pub mod landmarks;
#[cfg(feature = "lance-graph")]
pub mod oracle;
pub mod policy;
pub mod readings;
pub mod smoothing;
pub mod stage;
pub mod timing;
pub mod topology;
pub mod tracking;

pub use blendshapes::Blendshapes;
pub use config::{FaceLandmarkerConfig, RunningMode, TaskOptions};
pub use detector::Detection;
pub use frame::{FrameError, OwnedRgbFrame, RgbFrame, Timestamp};
pub use geometry::NormRect;
pub use identity::{IdentityMismatch, ModelIdentity};
pub use landmarker::{
    Face, FaceLandmarker, FaceLandmarkerResult, LandmarkerError, PrepareError, Stages,
    validate_config,
};
pub use landmarks::Landmark;
pub use policy::{ExecutionPolicy, InputEncoding};
pub use readings::{FaceMailbox, Moment, Reading};
pub use stage::{
    NeuralStage, StageError, StageKind, StageSpec, StageTensor, TensorBinding, TensorData,
};
pub use timing::FrameTimings;
pub use topology::{ImageSide, SubjectSide};
pub use tracking::RoiSource;
