//! Scratch measurement (EXO-631, not committed): how much of FaceMesh's conv work a sparse
//! frame-to-frame update would have to redo. For every CONV_2D / DEPTHWISE_CONV_2D site of the
//! improved lane, the input change against the previous frame marks spatial positions; an output
//! position must be recomputed iff its window covers a marked position. At tau = 0 (any bit
//! changed) recomputing exactly those outputs reproduces the dense result bit for bit, because each
//! output depends only on its own window. Work is weighted by multiply-accumulates.
//! Two crop modes: FROZEN (the first tracked ROI for every frame) and TRACKED (each frame's own ROI).
//!
//! Lane provenance (Kimi review, myth #22): the ROIs come from a landmarker whose detector runs on
//! the parity oracle and whose FaceMesh runs on the improved lane, the same composition as
//! `improved_witness` and `delta_lane`; the recorded conv inputs are improved-lane FaceMesh inputs.
//! Myth's `ExecutionPolicy` has only `Oracle`, so the research stage reports `Oracle`; the printed
//! `lanes:` line is the authoritative label.
//! usage: sparse_delta MODEL_DIR FRAME_DIR FPS
use std::path::PathBuf;

use lance_graph_tflite::exec::{Hook, Prepared, Reference, Site};
use lance_graph_tflite::kernels::{Config, Math, Operand, Rounding};
use lance_graph_tflite::model::{Builtin, Model, Op, Options, Padding, Tensor};
use lance_graph_tflite::value::{Data, KResult, Value};
use myth_face_landmarker::config::Fit;
use myth_face_landmarker::geometry::{encode_image, pad_roi, warp_rgb};
use myth_face_landmarker::oracle::{DecodedModels, ModelSet, prepare_stage};
use myth_face_landmarker::stage::{StageSpec, TensorData};
use myth_face_landmarker::{
    ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig, InputEncoding, NeuralStage, NormRect,
    RgbFrame, RunningMode, StageError, StageTensor, Stages, Timestamp,
};

/// FaceMesh on the improved lane, used to generate the ROIs; outputs located by name.
struct ImprovedStage<'m> {
    prepared: Prepared<'m>,
    positions: Vec<usize>,
}

impl<'m> ImprovedStage<'m> {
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
        Self {
            prepared: Prepared::new(model, IMPROVED).expect("prepare"),
            positions,
        }
    }
}

impl NeuralStage for ImprovedStage<'_> {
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
        let outs = self
            .prepared
            .infer(values, &mut Reference)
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

const IMPROVED: Config = Config {
    rounding: Rounding::Double,
    math: Math::Improved,
};
const TAUS: [f32; 4] = [0.0, 1e-4, 1e-3, 1e-2];

/// One conv site's input this frame and the geometry needed to map input marks to outputs.
struct Rec {
    site: Site,
    shape: [usize; 4],
    x: Vec<f32>,
    k: (usize, usize),
    stride: (usize, usize),
    same: bool,
    /// Multiply-accumulates per output position.
    mac_per_out: usize,
}

#[derive(Default)]
struct Recorder {
    recs: Vec<Rec>,
}

impl Hook for Recorder {
    fn replace(
        &mut self,
        site: Site,
        op: &Op,
        ins: &[Option<Operand>],
        _o: &[&Tensor],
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
            _ => return None,
        };
        let x = ins.first()?.as_ref()?.value;
        let Data::F32(xv) = &x.data else { return None };
        let f = &ins.get(1)?.as_ref()?.value.shape;
        let shape: [usize; 4] = x.shape[..].try_into().ok()?;
        let [fo, fh, fw, fi]: [usize; 4] = f[..].try_into().ok()?;
        // Depthwise filter [1, fh, fw, C*m]: fh*fw MACs per output channel; conv OHWI: fh*fw*ci per output channel.
        let mac_per_out = if op.op == Builtin::DepthwiseConv2d {
            fh * fw * fi
        } else {
            fh * fw * fi * fo
        };
        self.recs.push(Rec {
            site,
            shape,
            x: xv.clone(),
            k: (fh, fw),
            stride: (stride.0 as usize, stride.1 as usize),
            same: padding == Padding::Same,
            mac_per_out,
        });
        None // the improved kernel runs as usual
    }
}

/// Fraction of output positions whose window covers a changed input position, and their count.
fn affected(prev: &Rec, cur: &Rec, tau_rel: f32) -> (usize, usize) {
    let [_, h, w, c] = cur.shape;
    let absmax = cur.x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let tau = tau_rel * absmax;
    let mut mark = vec![0u32; (h + 1) * (w + 1)]; // 2-D prefix sums of the change mask
    for y in 0..h {
        for xx in 0..w {
            let o = (y * w + xx) * c;
            let changed = (0..c).any(|ch| {
                let (a, b) = (cur.x[o + ch], prev.x[o + ch]);
                if tau == 0.0 {
                    a.to_bits() != b.to_bits()
                } else {
                    (a - b).abs() > tau
                }
            });
            mark[(y + 1) * (w + 1) + xx + 1] =
                u32::from(changed) + mark[y * (w + 1) + xx + 1] + mark[(y + 1) * (w + 1) + xx]
                    - mark[y * (w + 1) + xx];
        }
    }
    let (sy, sx) = cur.stride;
    let (fh, fw) = cur.k;
    let (oh, ow, pt, pl) = if cur.same {
        let (oh, ow) = (h.div_ceil(sy), w.div_ceil(sx));
        let th = ((oh - 1) * sy + fh).saturating_sub(h);
        let tw = ((ow - 1) * sx + fw).saturating_sub(w);
        (oh, ow, th / 2, tw / 2)
    } else {
        ((h - fh) / sy + 1, (w - fw) / sx + 1, 0, 0)
    };
    let rect = |y0: isize, x0: isize, y1: isize, x1: isize| -> u32 {
        let (y0, x0) = (y0.max(0) as usize, x0.max(0) as usize);
        let (y1, x1) = (
            (y1.min(h as isize - 1) + 1) as usize,
            (x1.min(w as isize - 1) + 1) as usize,
        );
        if y1 <= y0 || x1 <= x0 {
            return 0;
        }
        mark[y1 * (w + 1) + x1] + mark[y0 * (w + 1) + x0]
            - mark[y0 * (w + 1) + x1]
            - mark[y1 * (w + 1) + x0]
    };
    let mut n = 0;
    for oy in 0..oh {
        for ox in 0..ow {
            let (y0, x0) = (
                (oy * sy) as isize - pt as isize,
                (ox * sx) as isize - pl as isize,
            );
            if rect(y0, x0, y0 + fh as isize - 1, x0 + fw as isize - 1) > 0 {
                n += 1;
            }
        }
    }
    (n, oh * ow)
}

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
    let mut cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
    cfg.options.running_mode = RunningMode::Video;
    let set = ModelSet::read_dir(&models_dir, &cfg).unwrap();
    let models = DecodedModels::decode(&cfg, &set).unwrap();
    println!(
        "lanes: ROIs from detector parity oracle + FaceMesh improved | recorded conv inputs: FaceMesh improved (stage policy() reports Oracle: Myth has no research variant)"
    );
    let stages = Stages {
        detector: prepare_stage(
            ExecutionPolicy::Oracle,
            &models.detector,
            &cfg.detector.stage_spec(),
        )
        .unwrap(),
        landmarks: Box::new(ImprovedStage::new(
            &models.landmarks,
            &cfg.landmarks.stage_spec(),
        )),
        blendshapes: None,
    };
    let mut lm = FaceLandmarker::with_stages(cfg.clone(), stages).unwrap();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&frames_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "ppm"))
        .collect();
    files.sort();
    let frames: Vec<_> = files.iter().map(read_ppm).collect();
    // The ROI each frame's landmarks ran on (tracked mode).
    let rois: Vec<Option<NormRect>> = frames
        .iter()
        .enumerate()
        .map(|(i, (w, h, rgb))| {
            let f = RgbFrame::packed(*w, *h, rgb).unwrap();
            let ts = Timestamp(((i as f64 * 1000.0 / fps).round() as u64) * 1_000_000);
            lm.detect_for_video(&f, ts)
                .unwrap()
                .faces
                .first()
                .map(|f| f.roi)
        })
        .collect();
    let frozen = rois
        .iter()
        .skip(1)
        .flatten()
        .next()
        .copied()
        .expect("a tracked face");
    let prepared = Prepared::new(&models.landmarks, IMPROVED).unwrap();
    let pre = &cfg.landmarks.preprocess;
    let run = |roi: &NormRect, (w, h, rgb): &(usize, usize, Vec<u8>)| -> Vec<Rec> {
        let f = RgbFrame::packed(*w, *h, rgb).unwrap();
        let mut r = roi.to_pixels(*w, *h);
        let _ = pad_roi(pre.width, pre.height, pre.fit == Fit::Letterbox, &mut r);
        let px = warp_rgb(&f, &r, pre.width, pre.height, pre.border);
        let t = encode_image(&px, pre, InputEncoding::F32Normalized);
        let TensorData::F32(v) = t.data else {
            panic!("f32 input")
        };
        let mut rec = Recorder::default();
        prepared
            .infer(
                vec![Value {
                    shape: t.shape,
                    data: Data::F32(v),
                }],
                &mut rec,
            )
            .unwrap();
        rec.recs
    };
    for (mode, frozen_mode) in [("FROZEN", true), ("TRACKED", false)] {
        let mut prev: Option<Vec<Rec>> = None;
        // [tau][site] -> (affected outputs, total outputs) summed over frame pairs
        let mut acc: Vec<Vec<(u64, u64)>> = vec![Vec::new(); TAUS.len()];
        let mut per_pair: Vec<Vec<f64>> = vec![Vec::new(); TAUS.len()]; // MAC-weighted fraction per pair
        let mut macs: Vec<usize> = Vec::new();
        let mut pairs = 0;
        for (i, fr) in frames.iter().enumerate() {
            let roi = if frozen_mode { Some(frozen) } else { rois[i] };
            let Some(roi) = roi else {
                prev = None;
                continue;
            };
            let cur = run(&roi, fr);
            if let Some(p) = &prev {
                pairs += 1;
                if macs.is_empty() {
                    macs = cur
                        .iter()
                        .map(|r| {
                            let (_, tot) = affected(r, r, 0.0);
                            tot * r.mac_per_out
                        })
                        .collect();
                    for t in &mut acc {
                        *t = vec![(0, 0); cur.len()];
                    }
                }
                for (ti, &tau) in TAUS.iter().enumerate() {
                    let (mut work, mut all) = (0f64, 0f64);
                    for (si, (a, b)) in p.iter().zip(&cur).enumerate() {
                        assert_eq!(a.site, b.site);
                        let (n, tot) = affected(a, b, tau);
                        acc[ti][si].0 += n as u64;
                        acc[ti][si].1 += tot as u64;
                        work += (n * b.mac_per_out) as f64;
                        all += (tot * b.mac_per_out) as f64;
                    }
                    per_pair[ti].push(work / all);
                }
            }
            prev = Some(cur);
        }
        println!(
            "== {mode} crop: {pairs} frame pairs, {} conv sites, {:.3e} MACs per dense inference",
            macs.len(),
            macs.iter().sum::<usize>() as f64
        );
        for (ti, tau) in TAUS.iter().enumerate() {
            let mut v = per_pair[ti].clone();
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            println!(
                "  tau {tau:>6}: MAC fraction to recompute: mean {:.4} median {:.4} p95 {:.4} min {:.4} max {:.4}",
                mean,
                v[v.len() / 2],
                v[(v.len() - 1) * 95 / 100],
                v[0],
                v[v.len() - 1]
            );
        }
        println!("  per site (tau 0 | tau 1e-3): output fraction recomputed, share of dense MACs");
        for si in 0..macs.len() {
            let f0 = acc[0][si].0 as f64 / acc[0][si].1 as f64;
            let f3 = acc[2][si].0 as f64 / acc[2][si].1 as f64;
            println!(
                "    site {si:>2}: {f0:.3} | {f3:.3}   ({:.1}% of MACs)",
                macs[si] as f64 / macs.iter().sum::<usize>() as f64 * 100.0
            );
        }
    }
}
