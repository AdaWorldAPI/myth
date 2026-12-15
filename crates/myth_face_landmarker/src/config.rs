//! Configuration: every model-, preprocessing- and composition-specific
//! number lives here as data. Code paths read these values; none of them is
//! hard-coded elsewhere.
//!
//! Citations are `ALIAS:line` from the harvested MediaPipe source at commit
//! `c2dfc22bda174386a193cb22a4db8145df602454` (aliases as in the composition
//! spec, e.g. FDG = `mediapipe/tasks/cc/vision/face_detector/face_detector_graph.cc`),
//! or "bundle metadata" for values read from the verified `face_landmarker.task`
//! float16/1 (SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`).

use crate::identity::ModelIdentity;
use crate::policy::ExecutionPolicy;
use crate::stage::{StageKind, StageSpec, TensorBinding};

/// SHA-256 of the `face_landmarker.task` float16/1 bundle the default
/// configuration was resolved from.
pub const BUNDLE_SHA256: &str = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff";

/// The whole Face Landmarker configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceLandmarkerConfig {
    pub options: TaskOptions,
    pub detector: DetectorConfig,
    pub landmarks: LandmarksConfig,
    pub blendshapes: BlendshapesConfig,
    pub smoothing: SmoothingConfig,
    /// The lane every neural stage must run on. Explicit; no default.
    pub execution: ExecutionPolicy,
}

impl FaceLandmarkerConfig {
    /// The MediaPipe Face Landmarker Tasks configuration for the
    /// `face_landmarker.task` float16/1 bundle, with the Task API defaults
    /// (FLH:50-75) and the given execution policy.
    #[must_use]
    pub fn float16_v1(execution: ExecutionPolicy) -> Self {
        Self {
            options: TaskOptions::default(),
            detector: DetectorConfig::float16_v1(),
            landmarks: LandmarksConfig::float16_v1(),
            blendshapes: BlendshapesConfig::float16_v1(),
            smoothing: SmoothingConfig::default(),
            execution,
        }
    }
}

/// Running mode (FLH:50; FL:116-117 `use_stream_mode = running_mode != IMAGE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RunningMode {
    /// Every image independently: detector every time, no tracking, no smoothing (FLG:516-527).
    Image,
    /// Synchronous frames with monotonically increasing timestamps (FL:232-251, FLH:154-155).
    Video,
    /// Asynchronous frames; a newer frame supersedes one not yet processed
    /// (FlowLimiter, FL:98-101, 200; FLH:168-169).
    LiveStream,
}

impl RunningMode {
    /// FL:116-117.
    #[must_use]
    pub const fn is_stream(self) -> bool {
        !matches!(self, Self::Image)
    }
}

/// Task API options.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskOptions {
    /// FLH:50 (default IMAGE).
    pub running_mode: RunningMode,
    /// FLH:53 (default 1). Detector output clip (FDG:412-422, FL:122) and
    /// tracked-rect clip (FLG:436-440).
    pub num_faces: usize,
    /// FLH:57 (default 0.5). Detector `min_score_thresh` (FL:123-124, FDG:218).
    pub min_face_detection_confidence: f32,
    /// FLH:61 (default 0.5). Presence threshold, strictly greater (FL:130-131,
    /// FLDG:320-324, THR:123-124).
    pub min_face_presence_confidence: f32,
    /// FLH:65 (default 0.5). The IoU threshold that de-duplicates tracked rects
    /// against fresh detections (FL:127, FLG:504-507); not a landmark score.
    pub min_tracking_confidence: f32,
    /// FLH:69 (default false). Run Blendshape V2 on each face (FL:90-93).
    pub output_face_blendshapes: bool,
    /// Myth extension, off by default (MediaPipe has none): in stream mode,
    /// drop tracked rects and smoothing state when the gap since the last
    /// processed frame exceeds this many nanoseconds, so a stale ROI is never
    /// reused after a long pause.
    pub max_tracking_gap_ns: Option<u64>,
}

impl Default for TaskOptions {
    fn default() -> Self {
        Self {
            running_mode: RunningMode::Image,
            num_faces: 1,
            min_face_detection_confidence: 0.5,
            min_face_presence_confidence: 0.5,
            min_tracking_confidence: 0.5,
            output_face_blendshapes: false,
            max_tracking_gap_ns: None,
        }
    }
}

/// How the ROI is fitted into the model input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fit {
    /// Keep aspect ratio; the ROI is padded symmetrically (I2TU:54-90).
    Letterbox,
    /// Stretch the ROI to the input (`keep_aspect_ratio = false`, I2TU:58-60).
    Stretch,
}

/// What a sample outside the frame reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Border {
    /// Zero (`BORDER_ZERO` → `cv::BORDER_CONSTANT`, I2TCV:44-51).
    Zero,
    /// Nearest edge pixel (`BORDER_UNSPECIFIED`/`REPLICATE`, I2TU:242-253).
    Replicate,
}

/// Image → tensor preprocessing of one stage.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePreprocess {
    pub width: usize,
    pub height: usize,
    /// Per-channel mean and std from the model's NormalizationOptions; the
    /// f32 range is `[(0-mean)/std, (255-mean)/std]` (IPG:105-110).
    pub mean: f32,
    pub std: f32,
    pub fit: Fit,
    pub border: Border,
}

impl ImagePreprocess {
    /// `(scale, offset)` with `f32 = u8 · scale + offset`
    /// (GetValueRangeTransformation, I2TU:104-114; applied by I2TCV:166-173).
    #[must_use]
    pub fn value_transform(&self) -> (f32, f32) {
        let min = (0.0 - self.mean) / self.std;
        let max = (255.0 - self.mean) / self.std;
        let scale = (max - min) / (255.0 - 0.0);
        let offset = min - 0.0 * scale;
        (scale, offset)
    }
}

/// SSD anchor options (`SsdAnchorsCalculatorOptions`).
#[derive(Clone, Debug, PartialEq)]
pub struct SsdAnchorConfig {
    pub num_layers: usize,
    pub min_scale: f32,
    pub max_scale: f32,
    pub input_width: usize,
    pub input_height: usize,
    pub anchor_offset_x: f32,
    pub anchor_offset_y: f32,
    pub strides: Vec<usize>,
    pub aspect_ratios: Vec<f32>,
    pub fixed_anchor_size: bool,
    pub interpolated_scale_aspect_ratio: f32,
    /// Never set by the Tasks graph (SSDP:56).
    pub reduce_boxes_in_lowest_layer: bool,
}

/// Raw box layout (`TensorsToDetectionsCalculatorOptions.box_format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoxFormat {
    /// `[x_c, y_c, w, h]`, selected by `reverse_output_order = true` (T2D:136-143).
    Xywh,
    /// `[y_c, x_c, h, w]` (the calculator's default).
    Yxhw,
}

/// Detection tensor decoding (`TensorsToDetectionsCalculatorOptions`).
#[derive(Clone, Debug, PartialEq)]
pub struct DetectionDecodeConfig {
    pub num_classes: usize,
    pub num_boxes: usize,
    pub num_coords: usize,
    pub box_coord_offset: usize,
    pub keypoint_coord_offset: usize,
    pub num_keypoints: usize,
    pub num_values_per_keypoint: usize,
    pub box_format: BoxFormat,
    pub x_scale: f32,
    pub y_scale: f32,
    pub w_scale: f32,
    pub h_scale: f32,
    pub sigmoid_score: bool,
    pub score_clipping_thresh: Option<f32>,
    pub apply_exponential_on_box_size: bool,
}

/// Overlap measure of the NMS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OverlapType {
    /// `INTERSECTION_OVER_UNION` (NMS:93-95).
    IntersectionOverUnion,
}

/// NMS algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NmsAlgorithm {
    /// Score-weighted box/keypoint mean of each suppressed cluster (NMS:336-420).
    Weighted,
}

/// Non-maximum suppression options.
#[derive(Clone, Debug, PartialEq)]
pub struct NmsConfig {
    /// Overlap strictly greater than this joins the cluster (NMS:362).
    pub min_suppression_threshold: f32,
    pub overlap: OverlapType,
    pub algorithm: NmsAlgorithm,
}

/// Detection/landmarks → ROI: `DetectionsToRectsCalculator` rotation plus
/// `RectTransformationCalculator` expansion.
#[derive(Clone, Debug, PartialEq)]
pub struct RoiConfig {
    /// Rotation vector start keypoint.
    pub rotation_start: usize,
    /// Rotation vector end keypoint.
    pub rotation_end: usize,
    /// `rotation_vector_target_angle_degrees`.
    pub target_angle_degrees: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    /// Square on the longer side in pixels before scaling (RT:232-236).
    pub square_long: bool,
}

/// BlazeFace short-range detector stage.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectorConfig {
    pub identity: ModelIdentity,
    pub input: TensorBinding,
    /// Output 0: boxes + keypoints, `[1, num_boxes, num_coords]` (T2D:325-333, 375-404).
    pub boxes: TensorBinding,
    /// Output 1: score logits, `[1, num_boxes, num_classes]`.
    pub scores: TensorBinding,
    pub preprocess: ImagePreprocess,
    pub anchors: SsdAnchorConfig,
    pub decode: DetectionDecodeConfig,
    pub nms: NmsConfig,
    pub roi: RoiConfig,
}

impl DetectorConfig {
    /// face_detector.tflite of the float16/1 bundle.
    #[must_use]
    pub fn float16_v1() -> Self {
        Self {
            // Bundle member (FLG:102-107); SHA-256 of the verified extraction.
            identity: ModelIdentity::new(
                "face_detector.tflite",
                "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
            ),
            // Bundle metadata (spec OPEN-1 resolved): `input` [1,128,128,3] f32.
            input: TensorBinding::new("input", &[1, 128, 128, 3]),
            // Bundle metadata (OPEN-3 resolved): `regressors` is output 0.
            boxes: TensorBinding::new("regressors", &[1, 896, 16]),
            // Bundle metadata: `classificators` is output 1 (T2D:325-333).
            scores: TensorBinding::new("classificators", &[1, 896, 1]),
            preprocess: ImagePreprocess {
                // Bundle metadata (OPEN-1): 128×128.
                width: 128,
                height: 128,
                // Bundle metadata (OPEN-2): mean 127.5, std 127.5 → [-1, 1].
                mean: 127.5,
                std: 127.5,
                // FDG:359 keep_aspect_ratio = true.
                fit: Fit::Letterbox,
                // FDG:360-361 BORDER_ZERO.
                border: Border::Zero,
            },
            // No FACE_DETECTOR_METADATA in the bundle (OPEN-3), so the
            // in-source short-range fallback applies: FDG:128-142.
            anchors: SsdAnchorConfig {
                num_layers: 4,
                min_scale: 0.148_437_5,
                max_scale: 0.75,
                input_width: 128,
                input_height: 128,
                anchor_offset_x: 0.5,
                anchor_offset_y: 0.5,
                strides: vec![8, 16, 16, 16],
                aspect_ratios: vec![1.0],
                fixed_anchor_size: true,
                interpolated_scale_aspect_ratio: 1.0,
                // SSDP:56 default.
                reduce_boxes_in_lowest_layer: false,
            },
            // FDG:207-222 (short-range fallback decoding).
            decode: DetectionDecodeConfig {
                num_classes: 1,
                num_boxes: 896,
                num_coords: 16,
                box_coord_offset: 0,
                keypoint_coord_offset: 4,
                num_keypoints: 6,
                num_values_per_keypoint: 2,
                // FDG:216 reverse_output_order = true → XYWH (T2D:136-143).
                box_format: BoxFormat::Xywh,
                x_scale: 128.0,
                y_scale: 128.0,
                w_scale: 128.0,
                h_scale: 128.0,
                sigmoid_score: true,
                score_clipping_thresh: Some(100.0),
                // T2DP:52 default false.
                apply_exponential_on_box_size: false,
            },
            nms: NmsConfig {
                // FDG:231-232, FDGO:41 default 0.5.
                min_suppression_threshold: 0.5,
                // FDG:233-234.
                overlap: OverlapType::IntersectionOverUnion,
                // FDG:235-236.
                algorithm: NmsAlgorithm::Weighted,
            },
            roi: RoiConfig {
                // FDG:239-246: keypoint 0 → 1, target 0°.
                rotation_start: 0,
                rotation_end: 1,
                target_angle_degrees: 0.0,
                // FDG:248-252: scale 1.5, no square_long, no shift.
                scale_x: 1.5,
                scale_y: 1.5,
                square_long: false,
            },
        }
    }

    /// The stage spec handed to the executor.
    #[must_use]
    pub fn stage_spec(&self) -> StageSpec {
        StageSpec {
            kind: StageKind::Detector,
            identity: self.identity.clone(),
            inputs: vec![self.input.clone()],
            outputs: vec![self.boxes.clone(), self.scores.clone()],
        }
    }
}

/// FaceMesh V2 landmark stage.
#[derive(Clone, Debug, PartialEq)]
pub struct LandmarksConfig {
    pub identity: ModelIdentity,
    pub input: TensorBinding,
    /// `num_landmarks × num_dimensions` interleaved landmark tensor (FLDG:91-92).
    pub landmarks: TensorBinding,
    /// Presence logit, one value (FLDG:123-131, T2F:99).
    pub presence: TensorBinding,
    /// Tongue-out probability (in-graph LOGISTIC); not consumed by MediaPipe
    /// (FLDG:91-92 splits only tensors 0 and 1) but exposed here.
    pub tongue_out: Option<TensorBinding>,
    pub preprocess: ImagePreprocess,
    /// T2FL:46 (478 = 468 mesh + 10 iris).
    pub num_landmarks: usize,
    /// `num_elements / num_landmarks` (T2L:145-146).
    pub num_dimensions: usize,
    /// T2LP:58 default 1.0.
    pub normalize_z: f32,
    /// Next-frame ROI from the landmarks (FLDG:140-156).
    pub tracking_roi: RoiConfig,
}

impl LandmarksConfig {
    /// face_landmarks_detector.tflite of the float16/1 bundle.
    #[must_use]
    pub fn float16_v1() -> Self {
        Self {
            identity: ModelIdentity::new(
                "face_landmarks_detector.tflite",
                "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5",
            ),
            // Bundle metadata (OPEN-4 resolved): `input_12` [1,256,256,3].
            input: TensorBinding::new("input_12", &[1, 256, 256, 3]),
            // Bundle metadata (OPEN-5 resolved).
            landmarks: TensorBinding::new("Identity", &[1, 1, 1, 1434]),
            presence: TensorBinding::new("Identity_1", &[1, 1, 1, 1]),
            tongue_out: Some(TensorBinding::new("Identity_2", &[1, 1])),
            preprocess: ImagePreprocess {
                width: 256,
                height: 256,
                // Bundle metadata (OPEN-4): mean 0, std 255 → [0, 1].
                mean: 0.0,
                std: 255.0,
                // I2TP:68 keep_aspect_ratio unset → false (FLDG:265-280).
                fit: Fit::Stretch,
                // I2TP:88 border unset → replicate (I2TU:242-253).
                border: Border::Replicate,
            },
            num_landmarks: 478,
            num_dimensions: 3,
            normalize_z: 1.0,
            tracking_roi: RoiConfig {
                // FLDG:140-147: 33 → 263, target 0°.
                rotation_start: 33,
                rotation_end: 263,
                target_angle_degrees: 0.0,
                // FLDG:149-156: scale 1.5 with square_long.
                scale_x: 1.5,
                scale_y: 1.5,
                square_long: true,
            },
        }
    }

    /// The stage spec handed to the executor; outputs are landmarks,
    /// presence, then tongue-out when bound.
    #[must_use]
    pub fn stage_spec(&self) -> StageSpec {
        let mut outputs = vec![self.landmarks.clone(), self.presence.clone()];
        outputs.extend(self.tongue_out.clone());
        StageSpec {
            kind: StageKind::Landmarks,
            identity: self.identity.clone(),
            inputs: vec![self.input.clone()],
            outputs,
        }
    }
}

/// Blendshape V2 stage.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendshapesConfig {
    pub identity: ModelIdentity,
    /// `[1, landmark_indices.len(), 2]` pixel coordinates (FBG:137-148).
    pub input: TensorBinding,
    /// Only output 0 is used (FBG:150-160).
    pub output: TensorBinding,
    /// The landmark gather, in order (FBG:53-63).
    pub landmark_indices: Vec<usize>,
    /// Output channel names, in order (FBG:64-116).
    pub output_names: Vec<String>,
}

impl BlendshapesConfig {
    /// face_blendshapes.tflite of the float16/1 bundle.
    #[must_use]
    pub fn float16_v1() -> Self {
        Self {
            identity: ModelIdentity::new(
                "face_blendshapes.tflite",
                "4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082",
            ),
            input: TensorBinding::new("serving_default_input_points:0", &[1, 146, 2]),
            output: TensorBinding::new("StatefulPartitionedCall:0", &[52]),
            landmark_indices: BLENDSHAPE_LANDMARK_INDICES.to_vec(),
            output_names: BLENDSHAPE_NAMES.iter().map(|&s| s.to_owned()).collect(),
        }
    }

    #[must_use]
    pub fn stage_spec(&self) -> StageSpec {
        StageSpec {
            kind: StageKind::Blendshapes,
            identity: self.identity.clone(),
            inputs: vec![self.input.clone()],
            outputs: vec![self.output.clone()],
        }
    }
}

/// OneEuro landmark smoothing (`LandmarksSmoothingCalculator`).
#[derive(Clone, Debug, PartialEq)]
pub struct SmoothingConfig {
    /// Whether stream mode smooths. MediaPipe: iff stream mode and
    /// `num_faces == 1` (FLG:462-474); this flag can only turn it off.
    pub enabled: bool,
    /// FLDG:158-169.
    pub min_cutoff: f64,
    /// FLDG:158-169.
    pub beta: f64,
    /// FLDG:158-169.
    pub derivate_cutoff: f64,
    /// LSCP:55 default 30.
    pub frequency: f64,
    /// LSCP:74-80 default 1e-6.
    pub min_allowed_object_scale: f32,
    /// LSCP:74-80 default false.
    pub disable_value_scaling: bool,
}

impl Default for SmoothingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_cutoff: 0.05,
            beta: 80.0,
            derivate_cutoff: 1.0,
            frequency: 30.0,
            min_allowed_object_scale: 1e-6,
            disable_value_scaling: false,
        }
    }
}

/// The 146 landmarks Blendshape V2 reads, in order (FBG:53-63). Equal
/// element-wise to `landmark_indices` in
/// `tests/fixtures/blendshape-v2-bridge/golden.json`.
pub const BLENDSHAPE_LANDMARK_INDICES: [usize; 146] = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65,
    66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136,
    144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172,
    173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283,
    284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324,
    332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385,
    386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472,
    473, 474, 475, 476, 477,
];

/// The 52 Blendshape V2 output names, in model order (FBG:64-116, FLG:233-285).
///
/// The `Left`/`Right` suffixes are MediaPipe's names, kept verbatim. Whether
/// they mean the subject's side or the image side is not stated in source
/// (spec OPEN-7). One synthetic witness points to the subject's side:
/// in `myth_face_oracle`'s `one_sided_lid_refinement_identifies_the_model_side`,
/// closing only the 33/133/159 lids (the subject's right eye in CONN's
/// naming) raises `eyeBlinkRight` (0.67 vs 0.02), closing only 263/362/386
/// raises `eyeBlinkLeft` (0.81 vs 0.01). That is evidence, not a source
/// statement; an asymmetric real expression should confirm it.
pub const BLENDSHAPE_NAMES: [&str; 52] = [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
];
