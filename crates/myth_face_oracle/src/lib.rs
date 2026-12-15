//! Scalar FP32 reference for Google MediaPipe **Blendshape V2** (face_landmarker float16/1).
//!
//! This crate is a *numerical witness*, not a runtime. It is intentionally plain:
//! nested loops, owned `Vec`s, no SIMD, no packing, no dispatch. Faster
//! implementations are checked against it; it must not be optimised into the
//! thing it verifies.
//!
//! Semantics follow the serialized TFLite graph, not a nominal formula:
//!
//! * Parameters are FP16 in the model and are widened exactly to FP32.
//! * The normalisation epsilon is the graph's FP16 constant (tensor 61,
//!   bits `0x0011`), i.e. `1.0132789611816406e-6`, read from the model bytes by
//!   [`ModelConstants::from_tflite`] — not the decimal literal `1e-6`.
//! * Arithmetic is FP32 throughout.
//!
//! Network (shapes from the SafeTensors header):
//! 146×2 pixel landmarks → centre, divide by mean radius, ×0.5 →
//! `token_reduce` (146→96 over landmarks) → `token_embed` (2→64) → prepend CLS
//! (97×64) → 4 × MLP-Mixer block (token MLP 97→384→97, channel MLP 64→256→64,
//! bias-free norms, ReLU, residuals) → `head` (64→52) on the CLS row → sigmoid.

use std::collections::HashMap;
use std::fmt;

use half::f16;
use sha2::{Digest, Sha256};

/// SHA-256 of the original `face_blendshapes.tflite` (Google face_landmarker float16/1).
pub const SOURCE_SHA256: &str = "4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082";
/// Number of selected landmarks the model consumes.
pub const LANDMARKS: usize = 146;
/// Number of expression outputs.
pub const OUTPUTS: usize = 52;
/// Byte offset of the epsilon constant's FP16 payload (tensor 61, buffer 62) in the source TFLite.
pub const EPSILON_FILE_OFFSET: usize = 3792;
/// FP16 bit pattern of the epsilon constant in the source graph.
pub const EPSILON_F16_BITS: u16 = 0x0011;
/// Byte offset of the FP16 radius scale constant 0.5 (tensor 58, buffer 59).
pub const HALF_FILE_OFFSET: usize = 3840;
/// FP16 bit pattern of 0.5.
pub const HALF_F16_BITS: u16 = 0x3800;

/// Typed rejections. Semantic mistakes that cannot be detected from an
/// unlabelled coordinate array (wrong landmark order, mirrored input) are *not*
/// errors here; they are covered as sensitivity witnesses in the tests.
#[derive(Debug, Clone, PartialEq)]
pub enum OracleError {
    /// Input length is not 146×2 (or 478×2/478×3 for [`select_landmarks`]).
    Shape { expected: &'static str, got: usize },
    /// An input coordinate is NaN or infinite.
    NonFinite { index: usize },
    /// Mean radius is zero, tiny or not finite.
    DegenerateFace,
    /// Model bytes do not hash to [`SOURCE_SHA256`].
    ModelIdentity { got: String },
    /// SafeTensors metadata names a different source model, or none.
    WeightsProvenance(String),
    /// Malformed SafeTensors file or unexpected tensor dtype/shape/name set.
    Weights(String),
    /// A pinned graph constant does not have the expected bits.
    Constant { name: &'static str, got: u16 },
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for OracleError {}

/// Constants recovered from the serialized model at preparation time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelConstants {
    /// Normalisation epsilon, widened from its FP16 graph constant.
    pub epsilon: f32,
    /// Radius scale, widened from its FP16 graph constant.
    pub half: f32,
}

impl ModelConstants {
    /// Read the FP16 constants from the original TFLite bytes after checking its identity.
    pub fn from_tflite(model: &[u8]) -> Result<Self, OracleError> {
        let got = hex(&Sha256::digest(model));
        if got != SOURCE_SHA256 {
            return Err(OracleError::ModelIdentity { got });
        }
        let read = |off: usize| u16::from_le_bytes([model[off], model[off + 1]]);
        let eps_bits = read(EPSILON_FILE_OFFSET);
        if eps_bits != EPSILON_F16_BITS {
            return Err(OracleError::Constant {
                name: "epsilon",
                got: eps_bits,
            });
        }
        let half_bits = read(HALF_FILE_OFFSET);
        if half_bits != HALF_F16_BITS {
            return Err(OracleError::Constant {
                name: "half",
                got: half_bits,
            });
        }
        Ok(Self {
            epsilon: f16::from_bits(eps_bits).to_f32(),
            half: f16::from_bits(half_bits).to_f32(),
        })
    }

    /// The nominal decimal reading (`1e-6`) used by the supplied Python reference.
    /// Kept only so tests can measure the difference; do not use for execution.
    #[must_use]
    pub fn nominal() -> Self {
        Self {
            epsilon: 1e-6,
            half: 0.5,
        }
    }
}

/// One named FP32 tensor (row-major) with its shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// The 47 parameter tensors, keyed without the `blendshapes.` prefix.
#[derive(Debug, Clone, PartialEq)]
pub struct Weights {
    tensors: HashMap<String, Tensor>,
    /// Dtype as stored in the file (`F16` or `F32`).
    pub stored_dtype: String,
}

impl Weights {
    /// Parse a Blendshape V2 SafeTensors file (FP16 or FP32) and check its provenance metadata.
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, OracleError> {
        let bad = |m: &str| OracleError::Weights(m.to_string());
        if bytes.len() < 8 {
            return Err(bad("file shorter than header length"));
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header = bytes.get(8..8 + n).ok_or_else(|| bad("truncated header"))?;
        let header: serde_json::Value =
            serde_json::from_slice(header).map_err(|e| OracleError::Weights(e.to_string()))?;
        let header = header
            .as_object()
            .ok_or_else(|| bad("header is not an object"))?;
        let meta_sha = header
            .get("__metadata__")
            .and_then(|m| m.get("source_sha256"))
            .and_then(|v| v.as_str());
        if meta_sha != Some(SOURCE_SHA256) {
            return Err(OracleError::WeightsProvenance(format!("{meta_sha:?}")));
        }
        let data = &bytes[8 + n..];
        let mut tensors = HashMap::new();
        let mut dtypes = std::collections::BTreeSet::new();
        for (name, info) in header {
            if name == "__metadata__" {
                continue;
            }
            let shape: Vec<usize> = info["shape"]
                .as_array()
                .ok_or_else(|| bad("shape"))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| bad("shape entry"))
                })
                .collect::<Result<_, _>>()?;
            let offs = info["data_offsets"]
                .as_array()
                .ok_or_else(|| bad("offsets"))?;
            let (a, b) = (
                offs[0].as_u64().ok_or_else(|| bad("offset"))? as usize,
                offs[1].as_u64().ok_or_else(|| bad("offset"))? as usize,
            );
            let raw = data.get(a..b).ok_or_else(|| bad("offset out of range"))?;
            let dtype = info["dtype"].as_str().ok_or_else(|| bad("dtype"))?;
            let values: Vec<f32> = match dtype {
                "F16" => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes(*c).to_f32())
                    .collect(),
                "F32" => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
                other => {
                    return Err(OracleError::Weights(format!(
                        "unexpected dtype {other} for {name}"
                    )));
                }
            };
            if values.len() != shape.iter().product::<usize>() {
                return Err(OracleError::Weights(format!("size mismatch for {name}")));
            }
            dtypes.insert(dtype.to_string());
            let key = name
                .strip_prefix("blendshapes.")
                .unwrap_or(name)
                .to_string();
            tensors.insert(
                key,
                Tensor {
                    shape,
                    data: values,
                },
            );
        }
        if dtypes.len() != 1 {
            return Err(bad("mixed dtypes"));
        }
        let weights = Self {
            tensors,
            stored_dtype: dtypes.into_iter().next().unwrap(),
        };
        weights.check_layout()?;
        Ok(weights)
    }

    fn check_layout(&self) -> Result<(), OracleError> {
        let mut expected: Vec<(String, Vec<usize>)> = vec![
            ("token_reduce.weight".into(), vec![96, 146]),
            ("token_reduce.bias".into(), vec![96]),
            ("token_embed.weight".into(), vec![64, 2]),
            ("token_embed.bias".into(), vec![64]),
            ("cls_token".into(), vec![1, 1, 64]),
            ("head.weight".into(), vec![52, 64]),
            ("head.bias".into(), vec![52]),
        ];
        for b in 0..4 {
            let p = format!("blocks.{b}.");
            for (n, s) in [
                ("ln1.weight", vec![64]),
                ("ln2.weight", vec![64]),
                ("token_mlp1.weight", vec![384, 97]),
                ("token_mlp1.bias", vec![384]),
                ("token_mlp2.weight", vec![97, 384]),
                ("token_mlp2.bias", vec![97]),
                ("channel_mlp1.weight", vec![256, 64]),
                ("channel_mlp1.bias", vec![256]),
                ("channel_mlp2.weight", vec![64, 256]),
                ("channel_mlp2.bias", vec![64]),
            ] {
                expected.push((format!("{p}{n}"), s));
            }
        }
        if expected.len() != self.tensors.len() {
            return Err(OracleError::Weights(format!(
                "expected 47 tensors, got {}",
                self.tensors.len()
            )));
        }
        for (name, shape) in expected {
            match self.tensors.get(&name) {
                Some(t) if t.shape == shape => {}
                Some(t) => {
                    return Err(OracleError::Weights(format!("{name}: shape {:?}", t.shape)));
                }
                None => return Err(OracleError::Weights(format!("missing {name}"))),
            }
        }
        Ok(())
    }

    /// Borrow a tensor by its unprefixed name.
    #[must_use]
    pub fn get(&self, name: &str) -> &Tensor {
        &self.tensors[name]
    }

    /// Total number of parameter values.
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.tensors.values().map(|t| t.data.len()).sum()
    }

    /// Iterate over `(name, tensor)` pairs in arbitrary order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Tensor)> {
        self.tensors.iter()
    }
}

/// Select the model's 146 landmarks (x, y only) from a refined 478-point
/// MediaPipe mesh in pixel space, using the index list from `golden.json`.
/// Accepts rows of 2 or 3 values. A 468-point mesh is rejected: it lacks the
/// iris points this model's selection uses.
pub fn select_landmarks(
    points: &[f32],
    stride: usize,
    indices: &[usize],
) -> Result<Vec<f32>, OracleError> {
    if !(stride == 2 || stride == 3) || points.len() != 478 * stride {
        return Err(OracleError::Shape {
            expected: "478x2 or 478x3",
            got: points.len(),
        });
    }
    if indices.len() != LANDMARKS {
        return Err(OracleError::Shape {
            expected: "146 indices",
            got: indices.len(),
        });
    }
    Ok(indices
        .iter()
        .flat_map(|&i| [points[i * stride], points[i * stride + 1]])
        .collect())
}

/// `y[r][o] = b[o] + Σ_i x[r][i]·W[o][i]` for `x: rows×in`, `W: out×in`.
fn linear(x: &[f32], rows: usize, w: &Weights, layer: &str) -> Vec<f32> {
    let wt = w.get(&format!("{layer}.weight"));
    let bias = &w.get(&format!("{layer}.bias")).data;
    let (out, inp) = (wt.shape[0], wt.shape[1]);
    let mut y = vec![0f32; rows * out];
    for r in 0..rows {
        for o in 0..out {
            let mut acc = 0f32;
            for i in 0..inp {
                acc += x[r * inp + i] * wt.data[o * inp + i];
            }
            y[r * out + o] = acc + bias[o];
        }
    }
    y
}

fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            y[c * rows + r] = x[r * cols + c];
        }
    }
    y
}

/// Bias-free normalisation over the last axis: `(x − mean)·rsqrt(var + ε)·γ`.
fn norm(x: &[f32], rows: usize, cols: usize, gamma: &[f32], eps: f32) -> Vec<f32> {
    let mut y = vec![0f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..cols {
            y[r * cols + c] = (row[c] - mean) * inv * gamma[c];
        }
    }
    y
}

fn mlp(x: &[f32], rows: usize, w: &Weights, layer: &str) -> Vec<f32> {
    let mut h = linear(x, rows, w, &format!("{layer}1"));
    for v in &mut h {
        *v = v.max(0.0);
    }
    linear(&h, rows, w, &format!("{layer}2"))
}

/// Run the model on 146 selected `[x, y]` pixel coordinates (row-major, 292 values).
/// Returns the 52 scores in the model's own output order (see `golden.json`).
#[allow(clippy::many_single_char_names)] // w, k, x, h, m, p mirror the model's own notation
pub fn forward(
    points: &[f32],
    w: &Weights,
    k: ModelConstants,
) -> Result<[f32; OUTPUTS], OracleError> {
    if points.len() != LANDMARKS * 2 {
        return Err(OracleError::Shape {
            expected: "146x2",
            got: points.len(),
        });
    }
    if let Some(index) = points.iter().position(|v| !v.is_finite()) {
        return Err(OracleError::NonFinite { index });
    }
    let (mut mx, mut my) = (0f32, 0f32);
    for p in points.as_chunks::<2>().0 {
        mx += p[0];
        my += p[1];
    }
    mx /= LANDMARKS as f32;
    my /= LANDMARKS as f32;
    let centred: Vec<f32> = points
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|p| [p[0] - mx, p[1] - my])
        .collect();
    let radius = centred
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0] * p[0] + p[1] * p[1]).sqrt())
        .sum::<f32>()
        / LANDMARKS as f32;
    if !(radius.is_finite() && radius > 1e-8) {
        return Err(OracleError::DegenerateFace);
    }
    let normalised: Vec<f32> = centred.iter().map(|v| v / radius * k.half).collect(); // 146×2

    let reduced = linear(&transpose(&normalised, LANDMARKS, 2), 2, w, "token_reduce"); // 2×96
    let tokens = w.get("token_reduce.weight").shape[0];
    let embedded = linear(&transpose(&reduced, 2, tokens), tokens, w, "token_embed"); // 96×64
    let dim = w.get("token_embed.weight").shape[0];
    let mut x = w.get("cls_token").data.clone();
    x.extend_from_slice(&embedded); // 97×64
    let rows = tokens + 1;

    for b in 0..4 {
        let p = format!("blocks.{b}.");
        let h = norm(
            &x,
            rows,
            dim,
            &w.get(&format!("{p}ln1.weight")).data,
            k.epsilon,
        );
        let m = transpose(
            &mlp(&transpose(&h, rows, dim), dim, w, &format!("{p}token_mlp")),
            dim,
            rows,
        );
        x.iter_mut().zip(m).for_each(|(a, v)| *a += v);
        let h = norm(
            &x,
            rows,
            dim,
            &w.get(&format!("{p}ln2.weight")).data,
            k.epsilon,
        );
        let m = mlp(&h, rows, w, &format!("{p}channel_mlp"));
        x.iter_mut().zip(m).for_each(|(a, v)| *a += v);
    }

    let logits = linear(&x[..dim], 1, w, "head");
    let mut out = [0f32; OUTPUTS];
    for (o, l) in out.iter_mut().zip(logits) {
        *o = logistic(l);
    }
    Ok(out)
}

/// LOGISTIC f32 as LiteRT `reference_ops::Logistic` defines it: saturate above
/// 16.619047, `exp(x)` below −9, else `1 / (1 + exp(−x))`. This model's logits
/// reach about −15.9 on the corpus, so the lower cutoff is exercised. Same
/// constants as `lance-graph-tflite`'s `kernels::logistic`.
#[must_use]
pub fn logistic(x: f32) -> f32 {
    const UPPER: f32 = 16.619_047;
    const LOWER: f32 = -9.0;
    if x > UPPER {
        1.0
    } else if x < LOWER {
        x.exp()
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// Textbook sigmoid without cutoffs, as the supplied NumPy reference computes
/// it. Kept only so tests can measure the difference.
#[must_use]
pub fn logistic_plain(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}
