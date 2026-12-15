//! Execution policy: which lane runs the three neural stages.
//!
//! EXO-630: float execution is an **oracle** lane, never production. The only
//! lane that runs today is lance-graph-tflite's `Config::parity(Rounding::Double)`
//! with `exec::Reference`, i.e. LiteRT `BUILTIN_REF` bit for bit. It is
//! selected explicitly and every result and timing record carries it. There is
//! no default, no "auto" and no fallback: [`ExecutionPolicy`] does not
//! implement [`Default`].
//!
//! Adding a lane (an admitted LUT8 / LUT9 / Codec9 lane) is one new variant
//! here, its [`InputEncoding`], and one new arm in the feature-gated stage
//! preparation (`oracle::prepare_stage`). The composition reads only the
//! [`crate::NeuralStage`] trait and the encoding, so consumers do not change.

use std::fmt;

/// How the neural stages are executed. Chosen explicitly by the caller.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ExecutionPolicy {
    /// The float oracle lane (EXO-630): lance-graph-tflite
    /// `Config::parity(Rounding::Double)` + `exec::Reference`, bit-exact with
    /// LiteRT `BUILTIN_REF`. Evidence, not production.
    Oracle,
}

impl ExecutionPolicy {
    /// Short machine label, stable for logs and timing records.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Oracle => "oracle",
        }
    }

    /// Human description of what the lane is.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Oracle => {
                "oracle: lance-graph-tflite LiteRT BUILTIN_REF parity, f32 (EXO-630; not a production lane)"
            }
        }
    }

    /// Whether this lane is admitted for production use. No lane is yet.
    #[must_use]
    pub const fn is_production(self) -> bool {
        match self {
            Self::Oracle => false,
        }
    }

    /// The tensor element encoding this lane's stages consume.
    #[must_use]
    pub const fn input_encoding(self) -> InputEncoding {
        match self {
            Self::Oracle => InputEncoding::F32Normalized,
        }
    }
}

impl fmt::Debug for ExecutionPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ExecutionPolicy::{}", self.description())
    }
}

impl fmt::Display for ExecutionPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.description())
    }
}

/// How an image tensor is handed to a stage.
///
/// Frames and crops stay `u8` through the whole composition; the encoding is
/// applied only when the stage input tensor is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InputEncoding {
    /// `f32` after the model's normalisation (MediaPipe
    /// `GetValueRangeTransformation`, I2TU:104-114).
    F32Normalized,
    /// The resampled `u8` RGB values unchanged (for a future integer lane).
    U8,
}
