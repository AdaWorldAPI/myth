//! The neural-stage seam: a prepared model that maps input tensors to output
//! tensors by the configured bindings. The composition depends only on this
//! trait; the executor (today: lance-graph-tflite's oracle lane, behind the
//! `lance-graph` feature) implements it.

use std::fmt;

use crate::identity::ModelIdentity;
use crate::policy::{ExecutionPolicy, InputEncoding};

/// Which of the three neural stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StageKind {
    /// BlazeFace short range (`face_detector.tflite`).
    Detector,
    /// FaceMesh V2 (`face_landmarks_detector.tflite`).
    Landmarks,
    /// Blendshape V2 (`face_blendshapes.tflite`).
    Blendshapes,
}

/// A model tensor addressed by its name and expected shape.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorBinding {
    /// Tensor name in the model's main subgraph.
    pub name: String,
    /// Exact expected shape.
    pub shape: Vec<usize>,
}

impl TensorBinding {
    #[must_use]
    pub fn new(name: &str, shape: &[usize]) -> Self {
        Self {
            name: name.to_owned(),
            shape: shape.to_vec(),
        }
    }

    /// Number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Everything an executor needs to prepare one stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageSpec {
    pub kind: StageKind,
    pub identity: ModelIdentity,
    /// Model inputs, in the order [`NeuralStage::run`] receives them.
    pub inputs: Vec<TensorBinding>,
    /// Model outputs, in the order [`NeuralStage::run`] returns them.
    pub outputs: Vec<TensorBinding>,
}

/// Tensor elements.
#[derive(Clone, Debug, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    U8(Vec<u8>),
}

/// One stage input or output.
#[derive(Clone, Debug, PartialEq)]
pub struct StageTensor {
    pub shape: Vec<usize>,
    pub data: TensorData,
}

impl StageTensor {
    #[must_use]
    pub fn f32(shape: Vec<usize>, data: Vec<f32>) -> Self {
        Self {
            shape,
            data: TensorData::F32(data),
        }
    }

    /// The `f32` elements, or an error naming the actual type.
    pub fn as_f32(&self) -> Result<&[f32], StageError> {
        match &self.data {
            TensorData::F32(v) => Ok(v),
            TensorData::U8(_) => Err(StageError::ElementType {
                expected: "f32",
                got: "u8",
            }),
        }
    }

    /// Number of elements the data holds.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.data {
            TensorData::F32(v) => v.len(),
            TensorData::U8(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A prepared neural stage. Prepared once, reused for every frame.
pub trait NeuralStage {
    /// The lane executing this stage; recorded in every result.
    fn policy(&self) -> ExecutionPolicy;

    /// The element encoding the stage's image input takes.
    fn input_encoding(&self) -> InputEncoding {
        self.policy().input_encoding()
    }

    /// Run on `inputs` (ordered and shaped as [`StageSpec::inputs`]); returns
    /// the outputs ordered and shaped as [`StageSpec::outputs`].
    fn run(&self, inputs: Vec<StageTensor>) -> Result<Vec<StageTensor>, StageError>;
}

/// Why a stage refused or failed a run.
#[derive(Clone, PartialEq, Eq)]
pub enum StageError {
    InputCount {
        expected: usize,
        got: usize,
    },
    Shape {
        tensor: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    ElementType {
        expected: &'static str,
        got: &'static str,
    },
    /// The executor's own error, verbatim.
    Execution(String),
}

impl fmt::Debug for StageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputCount { expected, got } => {
                write!(f, "expected {expected} input tensors, got {got}")
            }
            Self::Shape {
                tensor,
                expected,
                got,
            } => write!(
                f,
                "tensor '{tensor}': expected shape {expected:?}, got {got:?}"
            ),
            Self::ElementType { expected, got } => {
                write!(f, "expected {expected} elements, got {got}")
            }
            Self::Execution(e) => write!(f, "executor: {e}"),
        }
    }
}

impl fmt::Display for StageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for StageError {}

/// Check that `outputs` match `spec` (count and shapes): the composition never
/// reads an output whose shape it did not configure.
pub(crate) fn check_outputs(
    spec: &[TensorBinding],
    outputs: &[StageTensor],
) -> Result<(), StageError> {
    if outputs.len() != spec.len() {
        return Err(StageError::Execution(format!(
            "expected {} outputs, got {}",
            spec.len(),
            outputs.len()
        )));
    }
    for (b, t) in spec.iter().zip(outputs) {
        if t.shape != b.shape || t.len() != b.len() {
            return Err(StageError::Shape {
                tensor: b.name.clone(),
                expected: b.shape.clone(),
                got: t.shape.clone(),
            });
        }
    }
    Ok(())
}
