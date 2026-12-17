//! The three neural stages on lance-graph-tflite's oracle lane
//! (`Config::parity(Rounding::Double)` + `exec::Reference`), feature `lance-graph`.
//!
//! * Blendshape V2 runs on the committed bridge fixture model and corpus.
//! * The detector, FaceMesh V2 and the end-to-end run need the bundle's
//!   model files (not committed) and are `#[ignore]`d:
//!
//! ```text
//! MYTH_FACE_MODELS=<dir with face_detector.tflite, face_landmarks_detector.tflite, face_blendshapes.tflite>
//! MYTH_FACE_STAGE_REF=<dir with face_detector/ and face_landmarks/ written by
//!     lance-graph-tflite tools/face_models_oracle.py>
//! MYTH_FACE_E2E_IMAGE=<binary PPM (P6) of one real face>
//! cargo test --release -p myth_face_landmarker --features lance-graph --test oracle_lane -- --include-ignored --nocapture
//! ```

#![cfg(feature = "lance-graph")]
// Exact float comparison is the point (bit parity); short names mirror the
// image/geometry notation (w, h, x, y, …).
#![allow(clippy::float_cmp, clippy::many_single_char_names)]

use std::path::{Path, PathBuf};

use myth_face_landmarker::config::{BlendshapesConfig, DetectorConfig, LandmarksConfig};
use myth_face_landmarker::oracle::{DecodedModels, ModelSet, decode_checked, prepare_stage};
use myth_face_landmarker::{
    ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig, PrepareError, RgbFrame, RunningMode,
    StageError, StageKind, StageSpec, StageTensor, TensorBinding, Timestamp,
};

fn repo_fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn f32s(p: &Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn f64s(p: &Path) -> Vec<f64> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

fn env_dir(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

fn blendshape_model() -> Vec<u8> {
    std::fs::read(repo_fixtures().join("blendshape-v2-bridge/face_blendshapes.tflite")).unwrap()
}

#[test]
fn blendshape_stage_is_bit_exact_with_litert_and_agrees_with_the_scalar_oracle() {
    let cfg = BlendshapesConfig::float16_v1();
    let spec = cfg.stage_spec();
    let bytes = blendshape_model();
    let model = decode_checked(StageKind::Blendshapes, &spec, &bytes).expect("pinned model");
    let stage = prepare_stage(ExecutionPolicy::Oracle, &model, &spec).expect("prepare");
    assert_eq!(stage.policy(), ExecutionPolicy::Oracle);

    let dir = repo_fixtures().join("blendshape-v2-oracle");
    let x = f32s(&dir.join("inputs_67x146x2.f32"));
    let litert = f32s(&dir.join("litert_67x52.f32"));
    assert_eq!((x.len(), litert.len()), (67 * 292, 67 * 52));

    // The scalar FP32 witness (myth_face_oracle), from the committed weights.
    let bridge = repo_fixtures().join("blendshape-v2-bridge");
    let w = myth_face_oracle::Weights::from_safetensors(
        &std::fs::read(bridge.join("face_blendshapes_fp16.safetensors")).unwrap(),
    )
    .unwrap();
    let k = myth_face_oracle::ModelConstants::from_tflite(&bytes).unwrap();

    let (mut exact, mut max_scalar) = (0usize, 0f32);
    for i in 0..67 {
        let row = x[i * 292..(i + 1) * 292].to_vec();
        let out = stage
            .run(vec![StageTensor::f32(vec![1, 146, 2], row.clone())])
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].shape, vec![52]);
        let y = out[0].as_f32().unwrap();
        exact += y
            .iter()
            .zip(&litert[i * 52..(i + 1) * 52])
            .filter(|(a, b)| a.to_bits() == b.to_bits())
            .count();
        let s = myth_face_oracle::forward(&row, &w, k).unwrap();
        max_scalar = y
            .iter()
            .zip(&s)
            .map(|(a, b)| (a - b).abs())
            .fold(max_scalar, f32::max);
    }
    println!("blendshape oracle lane vs LiteRT BUILTIN_REF: {exact}/3484 bit-exact");
    println!("blendshape oracle lane vs myth_face_oracle scalar FP32: max |diff| {max_scalar:.4e}");
    assert_eq!(exact, 67 * 52);
    // The EXO-628 G1 gate the scalar witness itself meets against LiteRT.
    assert!(max_scalar < 1e-5);
}

/// The u8 needle of a score: `round_ties_even(255 · clamp(score, 0, 1))`, in f64.
#[allow(clippy::cast_possible_truncation)] // 0..=255 by the clamp
fn needle(score: f32) -> i32 {
    (255.0 * f64::from(score).clamp(0.0, 1.0)).round_ties_even() as i32
}

/// Corpus rows 65 and 66: the same closed-eye mesh, coarse and refined lid.
const LID_ROWS: (usize, usize) = (65, 66);

/// The closed-eye lid contrast check (EXO-631 P4, from lance-graph #2424).
///
/// `reference` and `candidate` give the 52 scores of a corpus row. For every
/// coefficient whose reference lid response `Δx = x66 − x65` (in needles)
/// exceeds 2 codes, the candidate's `Δy` must keep its sign (a zero counts as
/// a flip) and stay within 2 codes of `Δx`. Returns the failing coefficients
/// and the number of coefficients checked.
fn lid_contrast_failures(
    reference: &dyn Fn(usize) -> Vec<f32>,
    candidate: &dyn Fn(usize) -> Vec<f32>,
) -> (Vec<(usize, i32, i32)>, usize) {
    let delta = |row: &dyn Fn(usize) -> Vec<f32>| -> Vec<i32> {
        let (a, b) = (row(LID_ROWS.0), row(LID_ROWS.1));
        a.iter()
            .zip(&b)
            .map(|(&a, &b)| needle(b) - needle(a))
            .collect()
    };
    let (dx, dy) = (delta(reference), delta(candidate));
    let mut checked = 0;
    let mut failures = Vec::new();
    for (c, (&x, &y)) in dx.iter().zip(&dy).enumerate() {
        if x.abs() <= 2 {
            continue;
        }
        checked += 1;
        if y.signum() != x.signum() || (y - x).abs() > 2 {
            failures.push((c, x, y));
        }
    }
    (failures, checked)
}

#[test]
fn blendshape_stage_keeps_the_closed_eye_lid_contrast() {
    let cfg = BlendshapesConfig::float16_v1();
    let spec = cfg.stage_spec();
    let bytes = blendshape_model();
    let model = decode_checked(StageKind::Blendshapes, &spec, &bytes).unwrap();
    let stage = prepare_stage(ExecutionPolicy::Oracle, &model, &spec).unwrap();
    let dir = repo_fixtures().join("blendshape-v2-oracle");
    let x = f32s(&dir.join("inputs_67x146x2.f32"));
    let litert = f32s(&dir.join("litert_67x52.f32"));
    let reference = |r: usize| litert[r * 52..(r + 1) * 52].to_vec();
    let oracle = |r: usize| {
        let row = x[r * 292..(r + 1) * 292].to_vec();
        let out = stage
            .run(vec![StageTensor::f32(vec![1, 146, 2], row)])
            .unwrap();
        out[0].as_f32().unwrap().to_vec()
    };

    // The reference lid response, as lance-graph #2424 reads it (codes).
    let dx: Vec<i32> = reference(LID_ROWS.0)
        .iter()
        .zip(&reference(LID_ROWS.1))
        .map(|(&a, &b)| needle(b) - needle(a))
        .collect();
    for (c, want) in [(1, -74), (2, -62), (9, 189), (10, 146), (44, 18), (45, 25)] {
        assert_eq!(dx[c], want, "reference lid response of coefficient {c}");
    }

    let (failures, checked) = lid_contrast_failures(&reference, &oracle);
    println!(
        "lid contrast, oracle lane: {checked} coefficients checked, {} fail",
        failures.len()
    );
    assert!(
        checked >= 10,
        "too few lid-responsive coefficients: {checked}"
    );
    assert!(failures.is_empty(), "{failures:?}");

    // Can fire: a candidate with every score scaled by 0.1 must fail.
    let damped = |r: usize| oracle(r).iter().map(|s| s * 0.1).collect();
    let (failures, _) = lid_contrast_failures(&reference, &damped);
    println!(
        "lid contrast, scores x 0.1: {} of {checked} fail",
        failures.len()
    );
    assert!(!failures.is_empty(), "the lid check cannot fail");
}

#[test]
fn preparation_refuses_a_foreign_model_and_wrong_bindings() {
    let cfg = BlendshapesConfig::float16_v1();
    let mut bytes = blendshape_model();
    bytes[100] ^= 1;
    assert!(matches!(
        decode_checked(StageKind::Blendshapes, &cfg.stage_spec(), &bytes),
        Err(PrepareError::Identity(_))
    ));
    let bytes = blendshape_model();
    let spec = cfg.stage_spec();
    let model = decode_checked(StageKind::Blendshapes, &spec, &bytes).unwrap();
    let with = |f: &dyn Fn(&mut StageSpec)| {
        let mut s = spec.clone();
        f(&mut s);
        prepare_stage(ExecutionPolicy::Oracle, &model, &s).err()
    };
    assert!(matches!(
        with(&|s| s.inputs[0] = TensorBinding::new("input_points", &[1, 146, 2])),
        Some(PrepareError::Binding { .. })
    ));
    assert!(matches!(
        with(&|s| s.inputs[0].shape = vec![1, 147, 2]),
        Some(PrepareError::Binding { .. })
    ));
    assert!(matches!(
        with(&|s| s.outputs[0].shape = vec![1, 52]),
        Some(PrepareError::Binding { .. })
    ));
    let stage = prepare_stage(ExecutionPolicy::Oracle, &model, &spec).unwrap();
    assert!(matches!(
        stage.run(vec![StageTensor::f32(vec![1, 145, 2], vec![0.0; 290])]),
        Err(StageError::Shape { .. })
    ));
    assert!(matches!(
        stage.run(vec![]),
        Err(StageError::InputCount { .. })
    ));
}

/// Run `spec`'s stage on the 12 reference inputs and compare every output bit
/// for bit with LiteRT `BUILTIN_REF`; report the float64-truth error too.
fn stage_parity(name: &str, spec: &StageSpec, model_file: &str) {
    let refdir = env_dir("MYTH_FACE_STAGE_REF").join(name);
    let bytes = std::fs::read(env_dir("MYTH_FACE_MODELS").join(model_file)).unwrap();
    let model = decode_checked(spec.kind, spec, &bytes).expect("pinned model");
    let stage = prepare_stage(ExecutionPolicy::Oracle, &model, spec).unwrap();
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(refdir.join("meta.json")).unwrap()).unwrap();
    let n = usize::try_from(meta["inputs"].as_u64().unwrap()).unwrap();
    let outputs = meta["outputs"].as_array().unwrap();
    let input = &spec.inputs[0];
    let x = f32s(&refdir.join("inputs.f32"));
    assert_eq!(x.len(), n * input.len());
    let mut ours: Vec<Vec<f32>> = vec![Vec::new(); outputs.len()];
    for i in 0..n {
        let row = x[i * input.len()..(i + 1) * input.len()].to_vec();
        let out = stage
            .run(vec![StageTensor::f32(input.shape.clone(), row)])
            .unwrap();
        for (j, o) in outputs.iter().enumerate() {
            // Reference output j is matched to our binding by tensor name.
            let pos = spec
                .outputs
                .iter()
                .position(|b| b.name == o["name"].as_str().unwrap())
                .unwrap();
            ours[j].extend_from_slice(out[pos].as_f32().unwrap());
        }
    }
    for (j, o) in outputs.iter().enumerate() {
        let litert = f32s(&refdir.join(format!("litert_o{j}.f32")));
        let truth = f64s(&refdir.join(format!("truth_o{j}.f64")));
        assert_eq!(ours[j].len(), litert.len());
        let exact = ours[j]
            .iter()
            .zip(&litert)
            .filter(|(a, b)| a.to_bits() == b.to_bits())
            .count();
        let err = ours[j]
            .iter()
            .zip(&truth)
            .map(|(a, t)| (f64::from(*a) - t).abs())
            .fold(0f64, f64::max);
        println!(
            "{name} {:>16}: {exact}/{} bit-exact vs LiteRT BUILTIN_REF; max |oracle − float64 truth| {err:.3e}",
            o["name"].as_str().unwrap(),
            litert.len()
        );
        assert_eq!(exact, litert.len(), "{name} output {j} differs from LiteRT");
    }
}

#[test]
#[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_STAGE_REF"]
fn detector_stage_is_bit_exact_with_litert() {
    stage_parity(
        "face_detector",
        &DetectorConfig::float16_v1().stage_spec(),
        "face_detector.tflite",
    );
}

#[test]
#[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_STAGE_REF"]
fn landmark_stage_is_bit_exact_with_litert() {
    stage_parity(
        "face_landmarks",
        &LandmarksConfig::float16_v1().stage_spec(),
        "face_landmarks_detector.tflite",
    );
}

/// A binary PPM (P6, maxval 255) → (width, height, RGB8).
fn read_ppm(p: &Path) -> (usize, usize, Vec<u8>) {
    let b = std::fs::read(p).unwrap();
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while b[i].is_ascii_whitespace() {
            i += 1;
        }
        if b[i] == b'#' {
            while b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let s = i;
        while !b[i].is_ascii_whitespace() {
            i += 1;
        }
        fields.push(String::from_utf8(b[s..i].to_vec()).unwrap());
    }
    assert_eq!((fields[0].as_str(), fields[3].as_str()), ("P6", "255"));
    let (w, h): (usize, usize) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
    (w, h, b[i + 1..i + 1 + w * h * 3].to_vec())
}

fn median(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

#[test]
#[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_E2E_IMAGE"]
fn end_to_end_on_a_real_face_is_plausible() {
    let (w, h, px) = read_ppm(&env_dir("MYTH_FACE_E2E_IMAGE"));
    let frame = RgbFrame::packed(w, h, &px).unwrap();
    let mut cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
    cfg.options.output_face_blendshapes = true;
    let bytes = ModelSet::read_dir(&env_dir("MYTH_FACE_MODELS"), &cfg).unwrap();
    let t = std::time::Instant::now();
    let models = DecodedModels::decode(&cfg, &bytes).unwrap();
    let mut lm = FaceLandmarker::prepare(cfg.clone(), &models).unwrap();
    println!(
        "prepare (identity + decode + Prepared::new ×3): {} ns",
        t.elapsed().as_nanos()
    );

    let mut runs = Vec::new();
    for _ in 0..5 {
        runs.push(lm.detect(&frame).unwrap());
    }
    let r = &runs[0];
    assert_eq!(r.policy(), ExecutionPolicy::Oracle);
    assert_eq!(r.faces.len(), 1, "one face");
    let face = &r.faces[0];
    let det = face.detection.as_ref().unwrap();
    println!("image {w}×{h}; detection score {:.4}", det.score);
    println!(
        "detection box px: x {:.1}..{:.1}, y {:.1}..{:.1}",
        det.xmin * w as f32,
        (det.xmin + det.width) * w as f32,
        det.ymin * h as f32,
        (det.ymin + det.height) * h as f32
    );
    println!(
        "roi: centre ({:.1}, {:.1}) px, {:.1} × {:.1} px, rotation {:.4} rad",
        face.roi.x_center * w as f32,
        face.roi.y_center * h as f32,
        face.roi.width * w as f32,
        face.roi.height * h as f32,
        face.roi.rotation
    );
    assert!(face.presence > 0.5, "presence {}", face.presence);
    println!(
        "presence {:.5}, tongue_out {:?}",
        face.presence, face.tongue_out
    );
    assert_eq!(face.landmarks.len(), 478);
    let inside = face
        .landmarks
        .iter()
        .filter(|l| (0.0..=1.0).contains(&l.x) && (0.0..=1.0).contains(&l.y))
        .count();
    assert_eq!(inside, 478, "all landmarks inside the frame");
    // The landmark bound and the detection box.
    let (x0, x1) = face
        .landmarks
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), l| (a.min(l.x), b.max(l.x)));
    let (y0, y1) = face
        .landmarks
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), l| (a.min(l.y), b.max(l.y)));
    println!(
        "landmark bound px: x {:.1}..{:.1}, y {:.1}..{:.1}",
        x0 * w as f32,
        x1 * w as f32,
        y0 * h as f32,
        y1 * h as f32
    );
    let in_box = |l: &myth_face_landmarker::Landmark| {
        l.x >= det.xmin
            && l.x <= det.xmin + det.width
            && l.y >= det.ymin
            && l.y <= det.ymin + det.height
    };
    let n_in_box = face.landmarks.iter().filter(|l| in_box(l)).count();
    println!("landmarks inside the detection box: {n_in_box}/478");
    // Inner face (nose tip 1, lips 13/14, iris centres 468/473) inside the box.
    for i in [1, 13, 14, 468, 473] {
        assert!(
            in_box(&face.landmarks[i]),
            "landmark {i} outside the detection box"
        );
    }
    assert!(n_in_box >= 478 * 3 / 4);
    // Every landmark inside the rotated ROI the crop used.
    let (c, s) = (face.roi.rotation.cos(), face.roi.rotation.sin());
    let in_roi = face
        .landmarks
        .iter()
        .filter(|l| {
            let dx = (l.x - face.roi.x_center) * w as f32;
            let dy = (l.y - face.roi.y_center) * h as f32;
            let (u, v) = (dx * c + dy * s, -dx * s + dy * c);
            u.abs() <= face.roi.width * w as f32 / 2.0
                && v.abs() <= face.roi.height * h as f32 / 2.0
        })
        .count();
    println!("landmarks inside the ROI: {in_roi}/478");
    assert_eq!(in_roi, 478);
    // Anatomy: the subject's right iris (468) is image-left of the left (473)
    // in an un-mirrored upright face; the nose tip lies between and below them.
    let (ri, li, nose) = (face.landmarks[468], face.landmarks[473], face.landmarks[1]);
    println!(
        "iris 468 at ({:.1}, {:.1}) px, iris 473 at ({:.1}, {:.1}) px, nose tip ({:.1}, {:.1}) px",
        ri.x * w as f32,
        ri.y * h as f32,
        li.x * w as f32,
        li.y * h as f32,
        nose.x * w as f32,
        nose.y * h as f32
    );
    assert!(ri.x < nose.x && nose.x < li.x && nose.y > ri.y.max(li.y));
    let b = face.blendshapes.as_ref().unwrap();
    assert!(
        b.scores()
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
    for n in [
        "jawOpen",
        "eyeBlinkLeft",
        "eyeBlinkRight",
        "mouthSmileLeft",
        "mouthSmileRight",
        "browInnerUp",
    ] {
        println!("  {n:<16} {:.4}", b.get(n).unwrap());
    }
    // Determinism: every repeat is identical.
    assert!(runs.iter().all(|x| x.faces == r.faces));
    let med = |f: fn(&myth_face_landmarker::FrameTimings) -> u64| {
        median(runs.iter().map(|x| f(&x.timings)).collect())
    };
    println!(
        "IMAGE mode, median of 5 [{}]: preprocess {} ns, detection {} ns, landmarks {} ns, blendshapes {} ns, total {} ns",
        r.timings.policy.label(),
        med(|t| t.preprocess_ns),
        med(|t| t.detection_ns),
        med(|t| t.landmarks_ns),
        med(|t| t.blendshapes_ns),
        med(|t| t.total_ns),
    );

    // VIDEO mode on the same frame repeated: frame 1 detects, later frames track.
    cfg.options.running_mode = RunningMode::Video;
    let mut video = FaceLandmarker::prepare(cfg, &models).unwrap();
    let mut tracked = Vec::new();
    for k in 0..6u64 {
        let r = video
            .detect_for_video(&frame, Timestamp(k * 33_333_333))
            .unwrap();
        assert_eq!(r.faces.len(), 1);
        assert_eq!(r.detector_ran, k == 0);
        if k > 0 {
            tracked.push(r.timings);
        }
    }
    let med =
        |f: fn(&myth_face_landmarker::FrameTimings) -> u64| median(tracked.iter().map(f).collect());
    println!(
        "VIDEO mode tracked frames, median of 5 [oracle]: preprocess {} ns, detection {} ns, landmarks {} ns, blendshapes {} ns, total {} ns",
        med(|t| t.preprocess_ns),
        med(|t| t.detection_ns),
        med(|t| t.landmarks_ns),
        med(|t| t.blendshapes_ns),
        med(|t| t.total_ns),
    );
}
