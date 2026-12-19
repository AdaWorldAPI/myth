//! Scratch measurement (EXO-631, not committed): approximate sparse (delta) update of FaceMesh's
//! CONV_2D / DEPTHWISE_CONV_2D, judged by the accuracy budget against MediaPipe, not by bit identity.
//!
//! Per conv site the stage keeps a REFERENCE input. A spatial position takes the new input only when
//! some channel moved by more than tau x the layer's absmax since its reference; otherwise it keeps
//! the reference value, so sub-threshold drift ACCUMULATES. The improved kernel then runs on that
//! effective input: outputs whose window saw no update reproduce their previous value exactly, so
//! this is the sparse update's result, computed densely. Recompute work = MACs of outputs whose
//! window covers an updated position. Every M-th FaceMesh call is a dense keyframe (reference := input).
//!
//! Lane provenance (Kimi review, myth #22): detector = parity oracle; FaceMesh = improved lane with the
//! delta update; blendshapes = dense improved lane. Myth's `ExecutionPolicy` has only `Oracle` and
//! `with_stages` requires a match, so the research stages report `Oracle`; the printed `lanes:` line
//! is the authoritative label.
//! usage: delta_lane MODEL_DIR FRAME_DIR FPS MP_LANDMARKS.f32 MP_NEEDLES.u8 TAU KEYFRAME_M
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;

use lance_graph_tflite::exec::{Hook, Prepared, Site};
use lance_graph_tflite::kernels::{Config, Math, Operand, Rounding};
use lance_graph_tflite::model::{Builtin, Model, Op, Options, Padding, Tensor};
use lance_graph_tflite::value::{Data, KResult, Value};
use myth_face_landmarker::oracle::{DecodedModels, ModelSet, prepare_stage};
use myth_face_landmarker::stage::{StageSpec, TensorData};
use myth_face_landmarker::{
    ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig, NeuralStage, RgbFrame, RunningMode,
    StageError, StageTensor, Stages, Timestamp,
};

const IMPROVED: Config = Config {
    rounding: Rounding::Double,
    math: Math::Improved,
};

struct SiteState {
    reference: Vec<f32>,
}

#[derive(Default)]
struct Work {
    done: f64,
    dense: f64,
}

struct DeltaHook<'a> {
    tau: f32,
    keyframe: bool,
    state: &'a mut HashMap<Site, SiteState>,
    work: &'a mut Work,
}

impl Hook for DeltaHook<'_> {
    fn replace(
        &mut self,
        site: Site,
        op: &Op,
        ins: &[Option<Operand>],
        outs: &[&Tensor],
    ) -> Option<KResult<Vec<Value>>> {
        let (padding, stride) = match (&op.op, &op.options) {
            (
                Builtin::Conv2d,
                Options::Conv2d {
                    padding, stride, ..
                },
            )
            | (
                Builtin::DepthwiseConv2d,
                Options::Depthwise {
                    padding, stride, ..
                },
            ) => (*padding, *stride),
            _ => return Some(lance_graph_tflite::kernels::eval(op, ins, outs, IMPROVED)),
        };
        let x0 = ins.first()?.as_ref()?;
        let Data::F32(x) = &x0.value.data else {
            return Some(lance_graph_tflite::kernels::eval(op, ins, outs, IMPROVED));
        };
        let [_, h, w, c]: [usize; 4] = x0.value.shape[..].try_into().ok()?;
        let fshape = &ins.get(1)?.as_ref()?.value.shape;
        let [fo, fh, fw, fi]: [usize; 4] = fshape[..].try_into().ok()?;
        let mac_per_out = if op.op == Builtin::DepthwiseConv2d {
            fh * fw * fi
        } else {
            fh * fw * fi * fo
        };
        let (sy, sx) = (stride.0 as usize, stride.1 as usize);
        let (oh, ow, pt, pl) = if padding == Padding::Same {
            let (oh, ow) = (h.div_ceil(sy), w.div_ceil(sx));
            (
                oh,
                ow,
                ((oh - 1) * sy + fh).saturating_sub(h) / 2,
                ((ow - 1) * sx + fw).saturating_sub(w) / 2,
            )
        } else {
            ((h - fh) / sy + 1, (w - fw) / sx + 1, 0, 0)
        };
        self.work.dense += (oh * ow * mac_per_out) as f64;
        let st = self
            .state
            .get_mut(&site)
            .filter(|s| s.reference.len() == x.len() && !self.keyframe);
        let Some(st) = st else {
            self.state.insert(
                site,
                SiteState {
                    reference: x.clone(),
                },
            );
            self.work.done += (oh * ow * mac_per_out) as f64;
            return Some(lance_graph_tflite::kernels::eval(op, ins, outs, IMPROVED));
        };
        let absmax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let thr = self.tau * absmax;
        // Update positions whose change exceeds the threshold; prefix sums of the update mask.
        let mut mark = vec![0u32; (h + 1) * (w + 1)];
        for y in 0..h {
            for xx in 0..w {
                let o = (y * w + xx) * c;
                let upd = (0..c).any(|ch| (x[o + ch] - st.reference[o + ch]).abs() > thr);
                if upd {
                    st.reference[o..o + c].copy_from_slice(&x[o..o + c]);
                }
                mark[(y + 1) * (w + 1) + xx + 1] =
                    u32::from(upd) + mark[y * (w + 1) + xx + 1] + mark[(y + 1) * (w + 1) + xx]
                        - mark[y * (w + 1) + xx];
            }
        }
        let rect = |y0: isize, x0: isize| -> u32 {
            let (ya, xa) = (y0.max(0) as usize, x0.max(0) as usize);
            let (yb, xb) = (
                ((y0 + fh as isize - 1).min(h as isize - 1) + 1) as usize,
                ((x0 + fw as isize - 1).min(w as isize - 1) + 1) as usize,
            );
            if yb <= ya || xb <= xa {
                return 0;
            }
            mark[yb * (w + 1) + xb] + mark[ya * (w + 1) + xa]
                - mark[ya * (w + 1) + xb]
                - mark[yb * (w + 1) + xa]
        };
        let mut affected = 0usize;
        for oy in 0..oh {
            for ox in 0..ow {
                if rect(
                    (oy * sy) as isize - pt as isize,
                    (ox * sx) as isize - pl as isize,
                ) > 0
                {
                    affected += 1;
                }
            }
        }
        self.work.done += (affected * mac_per_out) as f64;
        let eff = Value {
            shape: x0.value.shape.clone(),
            data: Data::F32(st.reference.clone()),
        };
        let mut ins2: Vec<Option<Operand>> = Vec::with_capacity(ins.len());
        ins2.push(Some(Operand {
            value: &eff,
            tensor: x0.tensor,
        }));
        for o in &ins[1..] {
            ins2.push(o.as_ref().map(|o| Operand {
                value: o.value,
                tensor: o.tensor,
            }));
        }
        Some(lance_graph_tflite::kernels::eval(op, &ins2, outs, IMPROVED))
    }
}

struct DeltaStage<'m> {
    prepared: Prepared<'m>,
    positions: Vec<usize>,
    tau: f32,
    m: usize,
    calls: RefCell<usize>,
    state: RefCell<HashMap<Site, SiteState>>,
    work: RefCell<Work>,
}

impl<'m> DeltaStage<'m> {
    fn new(model: &'m Model<'m>, spec: &StageSpec, tau: f32, m: usize) -> Self {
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
        Self {
            prepared: Prepared::new(model, IMPROVED).unwrap(),
            positions,
            tau,
            m,
            calls: RefCell::new(0),
            state: RefCell::new(HashMap::new()),
            work: RefCell::new(Work::default()),
        }
    }
}

impl NeuralStage for DeltaStage<'_> {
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
        let n = {
            let mut c = self.calls.borrow_mut();
            *c += 1;
            *c
        };
        let (mut state, mut work) = (self.state.borrow_mut(), self.work.borrow_mut());
        let mut hook = DeltaHook {
            tau: self.tau,
            keyframe: self.m > 0 && (n - 1) % self.m == 0,
            state: &mut state,
            work: &mut work,
        };
        let outs = self
            .prepared
            .infer(values, &mut hook)
            .map_err(|e| StageError::Execution(e.0))?;
        self.positions
            .iter()
            .map(|&p| match &outs[p].data {
                Data::F32(d) => Ok(StageTensor::f32(outs[p].shape.clone(), d.clone())),
                _ => Err(StageError::Execution("non-f32 output".into())),
            })
            .collect()
    }
}

fn read_ppm(p: &PathBuf) -> (usize, usize, Vec<u8>) {
    let b = std::fs::read(p).unwrap();
    let parts: Vec<&[u8]> = b.splitn(4, |&c| c == b'\n').collect();
    let d: Vec<usize> = std::str::from_utf8(parts[1])
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    (d[0], d[1], parts[3].to_vec())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (models_dir, frames_dir, fps): (PathBuf, PathBuf, f64) = (
        a[1].clone().into(),
        a[2].clone().into(),
        a[3].parse().unwrap(),
    );
    let mp: Vec<f32> = std::fs::read(&a[4])
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    println!(
        "lanes: detector parity oracle | FaceMesh improved + delta update | blendshapes dense improved (stage policy() reports Oracle: Myth has no research variant)"
    );
    let mp_nd = std::fs::read(&a[5]).unwrap();
    let (tau, m): (f32, usize) = (a[6].parse().unwrap(), a[7].parse().unwrap());
    let mut cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
    cfg.options.running_mode = RunningMode::Video;
    cfg.options.output_face_blendshapes = true;
    let names = cfg.blendshapes.output_names.clone();
    let set = ModelSet::read_dir(&models_dir, &cfg).unwrap();
    let models = DecodedModels::decode(&cfg, &set).unwrap();
    let stage = Box::new(DeltaStage::new(
        &models.landmarks,
        &cfg.landmarks.stage_spec(),
        tau,
        m,
    ));
    let work_ptr: *const RefCell<Work> = &stage.work;
    let p = ExecutionPolicy::Oracle;
    let stages = Stages {
        detector: prepare_stage(p, &models.detector, &cfg.detector.stage_spec()).unwrap(),
        landmarks: stage,
        // Blendshapes on the dense improved lane (tau 0, every call a keyframe).
        blendshapes: Some(Box::new(DeltaStage::new(
            models.blendshapes.as_ref().unwrap(),
            &cfg.blendshapes.stage_spec(),
            0.0,
            1,
        ))),
    };
    let mut lm = FaceLandmarker::with_stages(cfg.clone(), stages).unwrap();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&frames_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "ppm"))
        .collect();
    files.sort();
    let (mut err, mut nd_diff, mut blink_frames_mp, mut blink_frames_hit) =
        (Vec::new(), Vec::new(), 0, 0);
    let mut late_err = Vec::new(); // error on the last frame before each keyframe: accumulated drift
    for (i, f) in files.iter().enumerate() {
        let (w, h, rgb) = read_ppm(f);
        let frame = RgbFrame::packed(w, h, &rgb).unwrap();
        let r = lm
            .detect_for_video(
                &frame,
                Timestamp(((i as f64 * 1000.0 / fps).round() as u64) * 1_000_000),
            )
            .unwrap();
        let Some(face) = r.faces.first() else {
            continue;
        };
        let mut fe = Vec::new();
        for (k, l) in face.landmarks.iter().enumerate() {
            let (x, y) = l.to_pixels(w, h);
            fe.push(
                (f64::from(x) - f64::from(mp[(i * 478 + k) * 2]))
                    .hypot(f64::from(y) - f64::from(mp[(i * 478 + k) * 2 + 1])),
            );
        }
        if m > 0 && i % m == m - 1 {
            late_err.extend(fe.iter().copied());
        }
        err.extend(fe);
        let bs = face.blendshapes.as_ref().unwrap();
        for (k, n) in names.iter().enumerate() {
            nd_diff.push(
                ((bs.get(n).unwrap() * 255.0).round() as i32 - i32::from(mp_nd[i * 52 + k]))
                    .unsigned_abs(),
            );
        }
        let mpb = mp_nd[i * 52 + 9].max(mp_nd[i * 52 + 10]) >= 128;
        let myb = (bs
            .get("eyeBlinkLeft")
            .unwrap()
            .max(bs.get("eyeBlinkRight").unwrap())
            * 255.0)
            .round()
            >= 128.0;
        if mpb {
            blink_frames_mp += 1;
            if myb {
                blink_frames_hit += 1;
            }
        }
    }
    let q = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f64 * p) as usize]
    };
    let work = unsafe { &*(*work_ptr).as_ptr() };
    nd_diff.sort_unstable();
    let late = if late_err.is_empty() {
        "-".to_string()
    } else {
        format!("{:.4}", q(&mut late_err, 0.95))
    };
    println!(
        "tau {tau} M {m} | FaceMesh conv MACs done {:.3} of dense | landmarks vs MP p95 {:.4} max {:.4} px | p95 just before keyframe {late} | needles vs MP p95 {} max {} | MP blink frames matched {blink_frames_hit}/{blink_frames_mp}",
        work.done / work.dense,
        q(&mut err, 0.95),
        q(&mut err, 1.0),
        nd_diff[(nd_diff.len() - 1) * 95 / 100],
        nd_diff[nd_diff.len() - 1]
    );
}
