//! The lance-graph-tflite executor (feature `lance-graph`).
//!
//! Each stage is the generic lance-graph-tflite surface, configured:
//! `model::decode(&bytes)` → `exec::Prepared::new(&model, Config)` →
//! `prepared.infer(inputs, &mut hook)`. Nothing here is face-specific
//! inference; the face specifics are the [`StageSpec`] bindings.
//!
//! # Ownership
//!
//! `Prepared<'m>` borrows `&'m Model<'m>`, and `Model<'b>` borrows the file
//! bytes. Instead of a self-referential struct (unsafe, or a leaked buffer),
//! the caller owns both layers and the landmarker borrows them:
//!
//! ```text
//! let bytes = ModelSet::read_dir(&dir, &config)?;          // owns the files
//! let models = DecodedModels::decode(&config, &bytes)?;    // identity check + decode
//! let mut lm = FaceLandmarker::prepare(config, &models)?;  // resident Prepared stages
//! ```
//!
//! Every stage is prepared once (constants decoded once) and reused for
//! every frame.

use std::path::Path;

use lance_graph_tflite::exec::{Prepared, Reference};
use lance_graph_tflite::kernels::{Config, Rounding};
use lance_graph_tflite::model::{DType, Model, decode};
use lance_graph_tflite::value::{Data, Value};

use crate::config::FaceLandmarkerConfig;
use crate::landmarker::{FaceLandmarker, PrepareError, Stages};
use crate::policy::ExecutionPolicy;
use crate::stage::{NeuralStage, StageError, StageKind, StageSpec, StageTensor, TensorData};

/// The lance-graph-tflite configuration of the oracle lane: LiteRT
/// `BUILTIN_REF` float kernels bit for bit, TFLM double rounding for any
/// int8 site.
pub const ORACLE_CONFIG: Config = Config::parity(Rounding::Double);

/// The model files, owned. The landmarker borrows them (through
/// [`DecodedModels`]) for its whole life.
#[derive(Clone, PartialEq, Eq)]
pub struct ModelSet {
    pub detector: Vec<u8>,
    pub landmarks: Vec<u8>,
    pub blendshapes: Option<Vec<u8>>,
}

impl std::fmt::Debug for ModelSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ModelSet(detector {} B, landmarks {} B, blendshapes {:?} B)",
            self.detector.len(),
            self.landmarks.len(),
            self.blendshapes.as_ref().map(Vec::len)
        )
    }
}

impl ModelSet {
    /// Read the configured model files from `dir` (file names from the
    /// configured identities). The blendshape model is read only when the
    /// options request blendshapes.
    pub fn read_dir(dir: &Path, config: &FaceLandmarkerConfig) -> std::io::Result<Self> {
        let read = |name: &str| std::fs::read(dir.join(name));
        Ok(Self {
            detector: read(&config.detector.identity.file_name)?,
            landmarks: read(&config.landmarks.identity.file_name)?,
            blendshapes: if config.options.output_face_blendshapes {
                Some(read(&config.blendshapes.identity.file_name)?)
            } else {
                None
            },
        })
    }
}

/// The decoded models, borrowing a [`ModelSet`]. Identities are checked
/// before decoding.
pub struct DecodedModels<'b> {
    pub detector: Model<'b>,
    pub landmarks: Model<'b>,
    pub blendshapes: Option<Model<'b>>,
}

impl<'b> DecodedModels<'b> {
    /// Verify each model's SHA-256 against the configuration, then decode.
    pub fn decode(config: &FaceLandmarkerConfig, set: &'b ModelSet) -> Result<Self, PrepareError> {
        Ok(Self {
            detector: decode_checked(
                StageKind::Detector,
                &config.detector.stage_spec(),
                &set.detector,
            )?,
            landmarks: decode_checked(
                StageKind::Landmarks,
                &config.landmarks.stage_spec(),
                &set.landmarks,
            )?,
            blendshapes: match &set.blendshapes {
                Some(b) => Some(decode_checked(
                    StageKind::Blendshapes,
                    &config.blendshapes.stage_spec(),
                    b,
                )?),
                None => None,
            },
        })
    }
}

/// Identity check, then `model::decode`.
pub fn decode_checked<'b>(
    stage: StageKind,
    spec: &StageSpec,
    bytes: &'b [u8],
) -> Result<Model<'b>, PrepareError> {
    spec.identity.verify(bytes)?;
    decode(bytes).map_err(|r| PrepareError::Executor {
        stage,
        message: format!("decode refused: {r:?}"),
    })
}

/// Prepare one stage on the lane `policy` names. A new lane is a new arm
/// here; the composition does not change.
pub fn prepare_stage<'m>(
    policy: ExecutionPolicy,
    model: &'m Model<'m>,
    spec: &StageSpec,
) -> Result<Box<dyn NeuralStage + 'm>, PrepareError> {
    match policy {
        ExecutionPolicy::Oracle => Ok(Box::new(OracleStage::new(model, spec)?)),
    }
}

impl<'m> FaceLandmarker<'m> {
    /// Prepare every stage on `config.execution` from decoded models and
    /// assemble the landmarker.
    pub fn prepare(
        config: FaceLandmarkerConfig,
        models: &'m DecodedModels<'_>,
    ) -> Result<Self, PrepareError> {
        let p = config.execution;
        let blendshapes = match &models.blendshapes {
            Some(m) => Some(prepare_stage(p, m, &config.blendshapes.stage_spec())?),
            None => None,
        };
        let stages = Stages {
            detector: prepare_stage(p, &models.detector, &config.detector.stage_spec())?,
            landmarks: prepare_stage(p, &models.landmarks, &config.landmarks.stage_spec())?,
            blendshapes,
        };
        Self::with_stages(config, stages)
    }
}

/// One stage on the oracle lane: `Prepared` with [`ORACLE_CONFIG`], run with
/// the `Reference` hook (no kernel replaced).
pub struct OracleStage<'m> {
    kind: StageKind,
    prepared: Prepared<'m>,
    inputs: Vec<crate::stage::TensorBinding>,
    /// For each configured output, its position in the subgraph's outputs.
    output_positions: Vec<usize>,
}

impl std::fmt::Debug for OracleStage<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "OracleStage({:?}, {})",
            self.kind,
            ExecutionPolicy::Oracle
        )
    }
}

impl<'m> OracleStage<'m> {
    /// Resolve the configured bindings by tensor name, check shapes and
    /// element types, and decode every constant once.
    pub fn new(model: &'m Model<'m>, spec: &StageSpec) -> Result<Self, PrepareError> {
        let kind = spec.kind;
        let bind = |m: String| PrepareError::Binding {
            stage: kind,
            message: m,
        };
        let g = model
            .subgraphs
            .first()
            .ok_or_else(|| bind("model has no subgraph".into()))?;
        let find = |list: &[i32],
                    b: &crate::stage::TensorBinding,
                    what: &str|
         -> Result<usize, PrepareError> {
            let pos = list
                .iter()
                .position(|&ti| g.tensors[ti as usize].name == b.name)
                .ok_or_else(|| bind(format!("no {what} tensor named '{}'", b.name)))?;
            let t = &g.tensors[list[pos] as usize];
            let shape: Vec<usize> = t
                .shape
                .iter()
                .map(|&d| usize::try_from(d).unwrap_or(0))
                .collect();
            if shape != b.shape {
                return Err(bind(format!(
                    "'{}' has shape {shape:?}, configured {:?}",
                    b.name, b.shape
                )));
            }
            if t.dtype != DType::F32 {
                return Err(bind(format!(
                    "'{}' is {:?}, the oracle lane takes f32",
                    b.name, t.dtype
                )));
            }
            Ok(pos)
        };
        if g.inputs.len() != spec.inputs.len() {
            return Err(bind(format!(
                "model takes {} inputs, configured {}",
                g.inputs.len(),
                spec.inputs.len()
            )));
        }
        for (k, b) in spec.inputs.iter().enumerate() {
            let pos = find(&g.inputs, b, "input")?;
            if pos != k {
                return Err(bind(format!(
                    "input '{}' is model input {pos}, configured {k}",
                    b.name
                )));
            }
        }
        let output_positions = spec
            .outputs
            .iter()
            .map(|b| find(&g.outputs, b, "output"))
            .collect::<Result<Vec<_>, _>>()?;
        let prepared = Prepared::new(model, ORACLE_CONFIG).map_err(|e| PrepareError::Executor {
            stage: kind,
            message: e.0,
        })?;
        Ok(Self {
            kind,
            prepared,
            inputs: spec.inputs.clone(),
            output_positions,
        })
    }
}

impl NeuralStage for OracleStage<'_> {
    fn policy(&self) -> ExecutionPolicy {
        ExecutionPolicy::Oracle
    }

    fn run(&self, inputs: Vec<StageTensor>) -> Result<Vec<StageTensor>, StageError> {
        if inputs.len() != self.inputs.len() {
            return Err(StageError::InputCount {
                expected: self.inputs.len(),
                got: inputs.len(),
            });
        }
        let values = inputs
            .into_iter()
            .zip(&self.inputs)
            .map(|(t, b)| {
                if t.shape != b.shape || t.len() != b.len() {
                    return Err(StageError::Shape {
                        tensor: b.name.clone(),
                        expected: b.shape.clone(),
                        got: t.shape,
                    });
                }
                match t.data {
                    TensorData::F32(v) => Ok(Value {
                        shape: t.shape,
                        data: Data::F32(v),
                    }),
                    TensorData::U8(_) => Err(StageError::ElementType {
                        expected: "f32",
                        got: "u8",
                    }),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut outs = self
            .prepared
            .infer(values, &mut Reference)
            .map_err(|e| StageError::Execution(e.0))?;
        self.output_positions
            .iter()
            .map(|&p| {
                let v = std::mem::replace(
                    &mut outs[p],
                    Value {
                        shape: Vec::new(),
                        data: Data::F32(Vec::new()),
                    },
                );
                match v.data {
                    Data::F32(d) => Ok(StageTensor::f32(v.shape, d)),
                    _ => Err(StageError::ElementType {
                        expected: "f32",
                        got: "non-f32 executor output",
                    }),
                }
            })
            .collect()
    }
}
