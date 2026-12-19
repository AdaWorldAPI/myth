//! Research tool (EXO-631 `1cd8d12f` / `6cb7a696`, not a production lane): runs Myth's whole landmarker
//! on a frame sequence twice — the parity oracle, and FaceMesh + blendshapes on lance-graph-tflite's
//! IMPROVED lane (binary16 constants in place, exact f64 products, one narrowing) with only same-shape
//! f32 ADD replaced by `ndarray::simd::add_f32_inplace` (one IEEE op, bit-exact by construction).
//! Prints an FNV-1a output hash over every landmark and blendshape (round-trip Debug text): equal
//! hashes across native and wasm32+simd128 are the bit-exactness witness for browser offload.
//! The conv / depthwise / PReLU #467 paths below are kept for comparison runs but are disabled
//! (`simd_replace` returns early for everything except ADD).
//!
//! Lane provenance (Kimi review, myth #22): Myth's `ExecutionPolicy` has only `Oracle`, and
//! `FaceLandmarker::with_stages` requires every stage to report the config's policy, so the research
//! stage below reports `Oracle` and `FrameTimings` carries that label for every lane. The `lanes:` line
//! this tool prints is the authoritative label; a real research policy variant is a Myth API change.
//! The compared landmarker's detector runs on the parity oracle; FaceMesh (and blendshapes with
//! BS_SIMD=1) run on the improved lane.
//! usage: improved_witness MODEL_DIR FRAME_DIR FPS [MEDIAPIPE_LANDMARKS.f32]
//! env: BS_SIMD=1 also runs blendshapes on the improved stage.
use std::cell::RefCell;
use std::path::PathBuf;

use lance_graph_tflite::exec::{Hook, Prepared, Site};
use lance_graph_tflite::kernels::Operand;
use lance_graph_tflite::model::{Act, Builtin, Model, Op, Options, Padding, Tensor};
use lance_graph_tflite::value::{Data, KResult, Value};
use myth_face_landmarker::oracle::{DecodedModels, ModelSet, prepare_stage};
use myth_face_landmarker::stage::{StageSpec, TensorData};
use myth_face_landmarker::{
    ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig, NeuralStage, RgbFrame, RunningMode,
    StageError, StageTensor, Stages, Timestamp,
};
use nd467::hpc::linalg::conv_nhwc::{
    NhwcActivation, NhwcPadding, conv2d_nhwc_f32, depthwise_nhwc_f32, prelu_nhwc_f32_inplace,
};

/// The lance-graph-tflite improved lane: binary16 constants in place, exact f64 products, one narrowing.
const IMPROVED: lance_graph_tflite::kernels::Config = lance_graph_tflite::kernels::Config {
    rounding: lance_graph_tflite::kernels::Rounding::Double,
    math: lance_graph_tflite::kernels::Math::Improved,
};

/// Runs every op on the improved lane, replacing only same-shape f32 ADD with
/// `ndarray::simd::add_f32_inplace`. The #467 conv / depthwise / PReLU arms are disabled.
struct SimdHook {
    replaced: usize,
    simd: bool,
    prof: std::collections::BTreeMap<String, (u64, u128)>,
}

fn f32_of<'a>(o: Option<&'a Option<Operand<'a>>>) -> Option<&'a [f32]> {
    o.and_then(Option::as_ref).and_then(|o| o.value.f32().ok())
}

impl Hook for SimdHook {
    fn replace(
        &mut self,
        s: Site,
        op: &Op,
        ins: &[Option<Operand>],
        o: &[&Tensor],
    ) -> Option<KResult<Vec<Value>>> {
        let t0 = std::time::Instant::now();
        let r = if self.simd {
            self.simd_replace(s, op, ins, o)
        } else {
            None
        };
        let (r, tag) = match r {
            Some(v) => (v, format!("{:?} [simd]", op.op)),
            None => (
                lance_graph_tflite::kernels::eval(op, ins, o, IMPROVED),
                format!("{:?}", op.op),
            ),
        };
        let e = self.prof.entry(tag).or_insert((0, 0));
        e.0 += 1;
        e.1 += t0.elapsed().as_nanos();
        Some(r)
    }
}

impl SimdHook {
    fn simd_replace(
        &mut self,
        _s: Site,
        op: &Op,
        ins: &[Option<Operand>],
        _o: &[&Tensor],
    ) -> Option<KResult<Vec<Value>>> {
        let pad = |p: Padding| {
            if p == Padding::Same {
                NhwcPadding::Same
            } else {
                NhwcPadding::Valid
            }
        };
        let act = |a: Act| {
            if a == Act::Relu {
                NhwcActivation::Relu
            } else {
                NhwcActivation::None
            }
        };
        // Improved-lane run: only same-shape ADD (one IEEE op, bit-exact by construction) is replaced.
        if op.op != Builtin::Add {
            return None;
        }
        let xs = ins.first()?.as_ref()?.value.shape.clone();
        let x = f32_of(ins.first())?;
        let out = match (op.op, &op.options) {
            (
                Builtin::Conv2d,
                Options::Conv2d {
                    padding,
                    stride,
                    act: a,
                },
            )
            | (
                Builtin::DepthwiseConv2d,
                Options::Depthwise {
                    padding,
                    stride,
                    act: a,
                },
            ) => {
                let fv = f32_of(ins.get(1))?;
                let fs = ins[1].as_ref()?.value.shape.clone();
                let bias = f32_of(ins.get(2));
                let [n, h, w, c]: [usize; 4] = xs[..].try_into().ok()?;
                let [fo, fh, fw, fi]: [usize; 4] = fs[..].try_into().ok()?;
                let st = (stride.0 as usize, stride.1 as usize);
                let (oh, ow) = match padding {
                    Padding::Same => (h.div_ceil(st.0), w.div_ceil(st.1)),
                    Padding::Valid => ((h - fh + st.0) / st.0, (w - fw + st.1) / st.1),
                };
                let dw = op.op == Builtin::DepthwiseConv2d;
                let co = if dw { c } else { fo };
                let mut o = vec![0f32; n * oh * ow * co];
                if dw {
                    depthwise_nhwc_f32(
                        x,
                        (n, h, w, c),
                        fv,
                        (fo, fh, fw, fi),
                        bias,
                        st,
                        pad(*padding),
                        act(*a),
                        &mut o,
                    );
                } else {
                    conv2d_nhwc_f32(
                        x,
                        (n, h, w, c),
                        fv,
                        (fo, fh, fw, fi),
                        bias,
                        st,
                        pad(*padding),
                        act(*a),
                        &mut o,
                    );
                }
                Value {
                    shape: vec![n, oh, ow, co],
                    data: Data::F32(o),
                }
            }
            (Builtin::Add, Options::Elementwise { act: Act::None })
            | (Builtin::Add, Options::None) => {
                // Same-shape f32 ADD only (no broadcast): ndarray::simd::add_f32_inplace.
                let y = f32_of(ins.get(1))?;
                if ins[1].as_ref()?.value.shape != xs || y.len() != x.len() {
                    return None;
                }
                let mut v = x.to_vec();
                nd467::simd::add_f32_inplace(&mut v, y);
                Value {
                    shape: xs,
                    data: Data::F32(v),
                }
            }
            (Builtin::Prelu, _) => {
                let alpha = f32_of(ins.get(1))?;
                let [n, h, w, c]: [usize; 4] = xs[..].try_into().ok()?;
                if alpha.len() != c {
                    return None;
                } // per-channel only; anything else stays Reference
                let mut v = x.to_vec();
                prelu_nhwc_f32_inplace(&mut v, (n, h, w, c), alpha);
                Value {
                    shape: xs,
                    data: Data::F32(v),
                }
            }
            _ => return None,
        };
        self.replaced += 1;
        Some(Ok(vec![out]))
    }
}

/// An improved-lane stage on the SIMD hook; outputs located by name as the spec orders them.
struct SimdStage<'m> {
    prepared: Prepared<'m>,
    positions: Vec<usize>,
    replaced: RefCell<usize>,
}

impl<'m> SimdStage<'m> {
    fn new(model: &'m Model<'m>, spec: &StageSpec) -> Self {
        let g = &model.subgraphs[0];
        let positions = spec
            .outputs
            .iter()
            .map(|b| {
                g.outputs
                    .iter()
                    .position(|&t| g.tensors[t as usize].name == b.name)
                    .expect("output")
            })
            .collect();
        let p = Prepared::new(model, IMPROVED).expect("prepare");
        eprintln!(
            "improved lane: {} DEQUANTIZE ops folded at prepare",
            p.skipped_ops()
        );
        Self {
            prepared: p,
            positions,
            replaced: RefCell::new(0),
        }
    }
}

impl NeuralStage for SimdStage<'_> {
    /// NOT the lane's identity: Myth has no research policy variant and `with_stages` requires a
    /// match, so this reports `Oracle`. The printed `lanes:` line is the authoritative label.
    fn policy(&self) -> ExecutionPolicy {
        ExecutionPolicy::Oracle
    }
    fn run(&self, inputs: Vec<StageTensor>) -> Result<Vec<StageTensor>, StageError> {
        let values = inputs
            .into_iter()
            .map(|t| match t.data {
                TensorData::F32(v) => Ok(Value {
                    shape: t.shape,
                    data: Data::F32(v),
                }),
                TensorData::U8(_) => Err(StageError::ElementType {
                    expected: "f32",
                    got: "u8",
                }),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut hook = SimdHook {
            replaced: 0,
            simd: true,
            prof: Default::default(),
        };
        let outs = self
            .prepared
            .infer(values, &mut hook)
            .map_err(|e| StageError::Execution(e.0))?;
        *self.replaced.borrow_mut() += hook.replaced;
        let mut agg = PROF.lock().unwrap();
        for (k, (n, ns)) in hook.prof {
            let e = agg.entry(k).or_insert((0, 0));
            e.0 += n;
            e.1 += ns;
        }
        *CALLS.lock().unwrap() += 1;
        self.positions
            .iter()
            .map(|&p| match &outs[p].data {
                Data::F32(d) => Ok(StageTensor::f32(outs[p].shape.clone(), d.clone())),
                _ => Err(StageError::Execution("non-f32 output".into())),
            })
            .collect()
    }
}

static PROF: std::sync::Mutex<std::collections::BTreeMap<String, (u64, u128)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
static CALLS: std::sync::Mutex<u64> = std::sync::Mutex::new(0);

fn read_ppm(p: &PathBuf) -> (usize, usize, Vec<u8>) {
    let b = std::fs::read(p).unwrap();
    let parts: Vec<&[u8]> = b.splitn(4, |&c| c == b'\n').collect();
    let dims: Vec<usize> = std::str::from_utf8(parts[1])
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    (dims[0], dims[1], parts[3].to_vec())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (models_dir, frames_dir, fps): (PathBuf, PathBuf, f64) = (
        a[1].clone().into(),
        a[2].clone().into(),
        a[3].parse().unwrap(),
    );
    // Read every frame first: node's WASI can crash in path_open under GC pressure once wasm memory is large.
    let mut files: Vec<PathBuf> = std::fs::read_dir(&frames_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "ppm"))
        .collect();
    files.sort();
    let preloaded: Vec<(usize, usize, Vec<u8>)> = files.iter().map(read_ppm).collect();
    let mp: Option<Vec<f32>> = a.get(4).map(|f| {
        std::fs::read(f)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    });
    let bs_improved = std::env::var_os("BS_SIMD").is_some();
    println!(
        "lanes: reference = parity oracle (all stages) | compared = detector parity oracle, FaceMesh improved + simd ADD, blendshapes {} (stage policy() reports Oracle for every lane: Myth has no research variant)",
        if bs_improved {
            "improved + simd ADD"
        } else {
            "parity oracle"
        }
    );
    let mut cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
    cfg.options.running_mode = RunningMode::Video;
    cfg.options.output_face_blendshapes = true;
    let names = cfg.blendshapes.output_names.clone();
    let set = ModelSet::read_dir(&models_dir, &cfg).unwrap();
    let models = DecodedModels::decode(&cfg, &set).unwrap();
    let mut oracle = FaceLandmarker::prepare(cfg.clone(), &models).unwrap();
    let simd_stage = Box::new(SimdStage::new(
        &models.landmarks,
        &cfg.landmarks.stage_spec(),
    ));
    let replaced_ptr: *const RefCell<usize> = &simd_stage.replaced;
    let p = ExecutionPolicy::Oracle;
    let stages = Stages {
        detector: prepare_stage(p, &models.detector, &cfg.detector.stage_spec()).unwrap(),
        landmarks: simd_stage,
        blendshapes: Some(if bs_improved {
            Box::new(SimdStage::new(
                models.blendshapes.as_ref().unwrap(),
                &cfg.blendshapes.stage_spec(),
            )) as Box<dyn NeuralStage>
        } else {
            prepare_stage(
                p,
                models.blendshapes.as_ref().unwrap(),
                &cfg.blendshapes.stage_spec(),
            )
            .unwrap()
        }),
    };
    let mut simd = FaceLandmarker::with_stages(cfg.clone(), stages).unwrap();
    let (mut lm_err, mut bs_err, mut t_o, mut t_s, mut presence_split) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0);
    let (mut mp_o, mut mp_s, mut tot_o, mut tot_s) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut needle_diff = Vec::new();
    let mut out_hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, (w, h, rgb)) in preloaded.iter().enumerate() {
        let (w, h) = (*w, *h);
        let frame = RgbFrame::packed(w, h, rgb).unwrap();
        let ts = Timestamp(((i as f64 * 1000.0 / fps).round() as u64) * 1_000_000);
        let ro = oracle.detect_for_video(&frame, ts).unwrap();
        let rs = simd.detect_for_video(&frame, ts).unwrap();
        if ro.faces.len() != rs.faces.len() {
            presence_split += 1;
            continue;
        }
        let (Some(fo), Some(fs)) = (ro.faces.first(), rs.faces.first()) else {
            continue;
        };
        // Bit-exact witness of the hooked landmarker's output: FNV-1a over the round-trip Debug text
        // (Rust prints the shortest string that parses back to the same f32 bits).
        for b in format!("{:?}{:?}", fs.landmarks, fs.blendshapes).bytes() {
            out_hash = (out_hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
        for (p, q) in fo.landmarks.iter().zip(&fs.landmarks) {
            let (a, b) = (p.to_pixels(w, h), q.to_pixels(w, h));
            lm_err.push(((a.0 - b.0) as f64).hypot((a.1 - b.1) as f64));
        }
        if let Some(mp) = &mp {
            for (k, (p, q)) in fo.landmarks.iter().zip(&fs.landmarks).enumerate() {
                let (mx, my) = (
                    mp[(i * 478 + k) * 2] as f64,
                    mp[(i * 478 + k) * 2 + 1] as f64,
                );
                let (a, b) = (p.to_pixels(w, h), q.to_pixels(w, h));
                mp_o.push((a.0 as f64 - mx).hypot(a.1 as f64 - my));
                mp_s.push((b.0 as f64 - mx).hypot(b.1 as f64 - my));
            }
        }
        if !ro.detector_ran {
            tot_o.push(ro.timings.total_ns);
            tot_s.push(rs.timings.total_ns);
        }
        let (bo, bs) = (
            fo.blendshapes.as_ref().unwrap(),
            fs.blendshapes.as_ref().unwrap(),
        );
        for n in &names {
            let (x, y) = (bo.get(n).unwrap(), bs.get(n).unwrap());
            bs_err.push((x - y).abs() as f64);
            needle_diff.push(((x * 255.0).round() - (y * 255.0).round()).abs() as u32);
        }
        if !ro.detector_ran {
            t_o.push(ro.timings.landmarks_ns);
            t_s.push(rs.timings.landmarks_ns);
        }
    }
    println!(
        "output hash (compared landmarker, landmarks + blendshapes, all frames): {out_hash:016x}"
    );
    let q = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f64 * p) as usize]
    };
    let med = |v: &mut Vec<u64>| {
        v.sort_unstable();
        v[v.len() / 2]
    };
    let replaced = unsafe { *(*replaced_ptr).borrow() };
    println!(
        "frames {} | presence split {presence_split} | ADDs replaced by simd::add_f32_inplace over the run: {replaced}",
        files.len()
    );
    println!(
        "landmarks, compared vs reference: mean {:.5} p95 {:.5} max {:.5} px",
        lm_err.iter().sum::<f64>() / lm_err.len() as f64,
        q(&mut lm_err, 0.95),
        q(&mut lm_err, 1.0)
    );
    println!(
        "blendshapes |score diff|: mean {:.2e} max {:.2e}; needles (x255) differing: {} of {} (max diff {})",
        bs_err.iter().sum::<f64>() / bs_err.len() as f64,
        q(&mut bs_err, 1.0),
        needle_diff.iter().filter(|&&d| d > 0).count(),
        needle_diff.len(),
        needle_diff.iter().max().unwrap()
    );
    println!(
        "FaceMesh stage, tracked frames, median: reference {} ns, compared {} ns",
        med(&mut t_o),
        med(&mut t_s)
    );
    println!(
        "whole tracked frame, median: reference {} ns, compared {} ns",
        med(&mut tot_o),
        med(&mut tot_s)
    );
    if !mp_o.is_empty() {
        println!(
            "vs MediaPipe landmarks: reference mean {:.4} p95 {:.4} max {:.4} px | compared mean {:.4} p95 {:.4} max {:.4} px",
            mp_o.iter().sum::<f64>() / mp_o.len() as f64,
            q(&mut mp_o, 0.95),
            q(&mut mp_o, 1.0),
            mp_s.iter().sum::<f64>() / mp_s.len() as f64,
            q(&mut mp_s, 0.95),
            q(&mut mp_s, 1.0)
        );
    }
    let calls = *CALLS.lock().unwrap() as u128;
    let mut rows: Vec<(String, (u64, u128))> = PROF.lock().unwrap().clone().into_iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1.1));
    let total: u128 = rows.iter().map(|r| r.1.1).sum();
    println!(
        "per improved-stage inference ({calls} inferences), compared landmarker: ops by time (ns per inference):"
    );
    for (k, (n, ns)) in rows {
        println!(
            "  {k:28} {:>12} ns  {:>5.1}%  ({} ops/inference)",
            ns / calls,
            ns as f64 / total as f64 * 100.0,
            n as u128 / calls
        );
    }
}
