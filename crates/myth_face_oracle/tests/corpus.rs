//! G1 falsification suite for the scalar Blendshape V2 oracle (EXO-628).
//!
//! Oracle A: LiteRT CPU BUILTIN_REF outputs; oracle B: the supplied NumPy
//! reference. Both were produced by
//! `tests/fixtures/blendshape-v2-oracle/generate.py` from the immutable
//! artifact in `tests/fixtures/blendshape-v2-bridge/`.
//!
//! Run: `cargo test -p myth_face_oracle -- --nocapture`
//!
//! Typed rejections are asserted as errors. Semantic mistakes an unlabelled
//! coordinate array cannot reveal (landmark order, image vs anatomical side)
//! are *sensitivity witnesses*: the tests show the output moves, not that the
//! oracle detects the mistake.

// Exact float comparison is the point here: widening, constants and cutoffs
// are asserted bit for bit. Short names mirror the model's notation.
#![allow(clippy::float_cmp, clippy::many_single_char_names)]

use std::path::PathBuf;

use myth_face_oracle::{
    EPSILON_F16_BITS, LANDMARKS, ModelConstants, OUTPUTS, OracleError, Weights, forward, logistic,
    logistic_plain, select_landmarks,
};

const N: usize = 67;
/// Initial corpus gate (EXO-628 G1): absolute, per output.
const TOLERANCE: f32 = 1e-5;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}
fn bridge(name: &str) -> Vec<u8> {
    std::fs::read(fixtures().join("blendshape-v2-bridge").join(name)).expect(name)
}
fn f32s(name: &str) -> Vec<f32> {
    std::fs::read(fixtures().join("blendshape-v2-oracle").join(name))
        .expect(name)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn json(name: &str) -> serde_json::Value {
    serde_json::from_slice(&bridge(name)).unwrap()
}
fn constants() -> ModelConstants {
    ModelConstants::from_tflite(&bridge("face_blendshapes.tflite")).unwrap()
}
fn weights(kind: &str) -> Weights {
    Weights::from_safetensors(&bridge(&format!("face_blendshapes_{kind}.safetensors"))).unwrap()
}
fn names() -> Vec<String> {
    json("golden.json")["output_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}
fn input(i: usize) -> Vec<f32> {
    f32s("inputs_67x146x2.f32")[i * 292..(i + 1) * 292].to_vec()
}
fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

struct Stats {
    max: f32,
    mean: f64,
    worst_input: usize,
    worst_channel: usize,
}

fn compare(w: &Weights, k: ModelConstants, oracle: &[f32]) -> (Stats, Vec<[f32; OUTPUTS]>) {
    let x = f32s("inputs_67x146x2.f32");
    assert_eq!(x.len(), N * LANDMARKS * 2);
    let mut s = Stats {
        max: 0.0,
        mean: 0.0,
        worst_input: 0,
        worst_channel: 0,
    };
    let mut outs = Vec::with_capacity(N);
    for i in 0..N {
        let y = forward(&x[i * 292..(i + 1) * 292], w, k).unwrap();
        for (c, &v) in y.iter().enumerate() {
            let d = (v - oracle[i * OUTPUTS + c]).abs();
            s.mean += f64::from(d);
            if d > s.max {
                s.max = d;
                s.worst_input = i;
                s.worst_channel = c;
            }
        }
        outs.push(y);
    }
    s.mean /= (N * OUTPUTS) as f64;
    (s, outs)
}

// ── 1–6: differential corpus, both storage variants, channel identities ─────

#[test]
fn corpus_matches_litert_for_both_storage_variants() {
    let lite = f32s("litert_67x52.f32");
    let names = names();
    let k = constants();
    let mut per_variant = Vec::new();
    for kind in ["fp16", "fp32"] {
        let (s, outs) = compare(&weights(kind), k, &lite);
        println!(
            "{kind}: rust vs LiteRT over {N}x{OUTPUTS}: max {:.4e} mean {:.4e} worst input {} channel {} ({})",
            s.max, s.mean, s.worst_input, s.worst_channel, names[s.worst_channel]
        );
        assert!(s.max < TOLERANCE, "{kind}: {} >= {TOLERANCE}", s.max);
        assert!(
            outs.iter()
                .flatten()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        );
        per_variant.push(outs);
    }
    // FP32 storage is an exact widening of FP16, so execution is bit-identical.
    assert_eq!(per_variant[0], per_variant[1]);
}

#[test]
fn fp32_storage_is_an_exact_widening_of_fp16() {
    let (h, f) = (weights("fp16"), weights("fp32"));
    assert_eq!(
        (h.stored_dtype.as_str(), f.stored_dtype.as_str()),
        ("F16", "F32")
    );
    assert_eq!(h.parameter_count(), 450_520);
    for (name, t) in h.iter() {
        let g = f.get(name);
        assert_eq!(t.shape, g.shape, "{name}");
        assert!(
            t.data
                .iter()
                .zip(&g.data)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name}"
        );
    }
}

#[test]
fn output_channel_identities_are_pinned_by_index() {
    let names = names();
    assert_eq!(names.len(), OUTPUTS);
    assert_eq!(names[0], "_neutral");
    assert_eq!(names[9], "eyeBlinkLeft");
    assert_eq!(names[10], "eyeBlinkRight");
    assert_eq!(names[25], "jawOpen");
    assert_eq!(names[51], "noseSneerRight");
    // Measured: the model's order happens to equal ASCII order. That is a
    // property of this model, not a rule a consumer may rely on, so identity
    // is pinned by index above, never derived by sorting names.
    let mut sorted = names.clone();
    sorted.sort();
    assert_eq!(sorted, names);
    // Channel-by-channel against the published MediaPipe example (oracle C).
    let golden = json("golden.json");
    let expected: Vec<f32> = golden["expected"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let y = forward(&input(0), &weights("fp16"), constants()).unwrap();
    let d = max_abs(&y, &expected);
    println!("rust vs published MediaPipe example: max {d:.4e}");
    assert!(d < TOLERANCE);
}

#[test]
fn supplied_numpy_reference_is_reproduced_within_the_gate() {
    // Oracle B uses the nominal epsilon and a plain sigmoid; both differ from
    // the graph, so this is a cross-check, not the authority.
    let (s, _) = compare(&weights("fp16"), constants(), &f32s("numpy_67x52.f32"));
    println!(
        "rust vs NumPy reference: max {:.4e} mean {:.4e}",
        s.max, s.mean
    );
    assert!(s.max < TOLERANCE);
}

// ── 14: serialized vs nominal semantics ─────────────────────────────────────

#[test]
fn epsilon_is_the_serialized_fp16_constant_not_the_decimal_literal() {
    let k = constants();
    assert_eq!(EPSILON_F16_BITS, 0x0011);
    assert_eq!(
        k.epsilon.to_bits(),
        half::f16::from_bits(0x0011).to_f32().to_bits()
    );
    assert_eq!(f64::from(k.epsilon), 1.013_278_961_181_640_6e-6_f64);
    assert_ne!(k.epsilon, 1e-6);
    assert_eq!(k.half, 0.5);

    let lite = f32s("litert_67x52.f32");
    let w = weights("fp16");
    let (exact, _) = compare(&w, k, &lite);
    let (nominal, _) = compare(&w, ModelConstants::nominal(), &lite);
    println!(
        "epsilon: serialized {:.4e} (mean {:.4e}) vs nominal {:.4e} (mean {:.4e}) max abs vs LiteRT",
        exact.max, exact.mean, nominal.max, nominal.mean
    );
    // Measured on this corpus; a witness, not a general bound.
    assert!(exact.max < nominal.max);
}

#[test]
fn logistic_uses_the_litert_reference_cutoffs() {
    assert_eq!(logistic(17.0), 1.0);
    assert_eq!(logistic(-10.0), (-10.0f32).exp());
    assert_eq!(logistic(0.25), logistic_plain(0.25));
    // On this model the lower cutoff is reached (logits down to about -15.9),
    // where the two forms differ by at most a few ulp of a value near 1e-7.
    let d = (logistic(-15.9) - logistic_plain(-15.9)).abs();
    println!("logistic cutoff vs plain at -15.9: {d:.3e}");
    assert!(d < 1e-12);
}

// ── 7–9, 12: typed rejections ───────────────────────────────────────────────

#[test]
fn non_finite_coordinates_are_rejected() {
    let (w, k) = (weights("fp16"), constants());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = input(0);
        x[7] = bad;
        assert_eq!(forward(&x, &w, k), Err(OracleError::NonFinite { index: 7 }));
    }
}

#[test]
fn degenerate_coordinates_are_rejected() {
    let (w, k) = (weights("fp16"), constants());
    assert_eq!(
        forward(&[512.0; 292], &w, k),
        Err(OracleError::DegenerateFace)
    );
    let mut tiny = vec![300.0f32; 292];
    tiny[0] += 1e-9;
    assert_eq!(forward(&tiny, &w, k), Err(OracleError::DegenerateFace));
}

#[test]
fn incorrect_input_dimensions_are_rejected() {
    let (w, k) = (weights("fp16"), constants());
    for len in [0, 290, 294, 146, 478 * 2] {
        let v = vec![1.0f32; len];
        assert!(
            matches!(forward(&v, &w, k), Err(OracleError::Shape { .. })),
            "len {len}"
        );
    }
}

#[test]
fn incorrect_model_identity_is_rejected() {
    let mut model = bridge("face_blendshapes.tflite");
    model[100] ^= 1;
    assert!(matches!(
        ModelConstants::from_tflite(&model),
        Err(OracleError::ModelIdentity { .. })
    ));

    // SafeTensors whose provenance metadata is missing or names another model.
    let file = bridge("face_blendshapes_fp16.safetensors");
    let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&file[8..8 + n]).unwrap();
    for meta in [
        serde_json::Value::Null,
        serde_json::json!({"source_sha256": "00".repeat(32)}),
    ] {
        let obj = header.as_object_mut().unwrap();
        if meta.is_null() {
            obj.remove("__metadata__");
        } else {
            obj.insert("__metadata__".into(), meta);
        }
        let h = serde_json::to_vec(&header).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(&h);
        f.extend_from_slice(&file[8 + n..]);
        assert!(matches!(
            Weights::from_safetensors(&f),
            Err(OracleError::WeightsProvenance(_))
        ));
    }
}

/// The closed-eye fixture as `check.py` packs it: a 468-point mesh plus the
/// two iris centres+rings, optionally with the refined eyelid contours.
fn closed_eye_478(refine: impl Fn(usize) -> bool) -> Vec<f32> {
    let c = json("closed_eyes.json");
    let flat = |k: &str| -> Vec<f32> {
        c[k].as_array()
            .unwrap()
            .iter()
            .flat_map(|r| match r {
                serde_json::Value::Array(a) => a
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect::<Vec<_>>(),
                v => vec![v.as_f64().unwrap() as f32],
            })
            .collect()
    };
    let (mesh, iris) = (flat("mesh"), flat("iris"));
    assert_eq!((mesh.len(), iris.len()), (468 * 2, 152 * 2));
    let mut v = mesh.clone();
    v.extend_from_slice(&iris[71 * 2..76 * 2]);
    v.extend_from_slice(&iris[147 * 2..152 * 2]);
    for (idx, src) in c["eyelid_indices"].as_object().unwrap() {
        let (i, s) = (
            idx.parse::<usize>().unwrap(),
            src.as_u64().unwrap() as usize,
        );
        if refine(s) {
            v[i * 2] = iris[s * 2];
            v[i * 2 + 1] = iris[s * 2 + 1];
        }
    }
    v
}

fn landmark_indices() -> Vec<usize> {
    json("golden.json")["landmark_indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

#[test]
fn missing_refined_geometry_is_rejected_or_visible() {
    let idx = landmark_indices();
    // A 468-point mesh lacks the iris rows the selection reads: typed rejection.
    let mesh_only = &closed_eye_478(|_| false)[..468 * 2];
    assert!(matches!(
        select_landmarks(mesh_only, 2, &idx),
        Err(OracleError::Shape { .. })
    ));
    // Coarse lids are the right shape but the wrong geometry: a witness, not an error.
    let (w, k, names) = (weights("fp16"), constants(), names());
    let blink = [
        names.iter().position(|n| n == "eyeBlinkLeft").unwrap(),
        names.iter().position(|n| n == "eyeBlinkRight").unwrap(),
    ];
    let coarse = forward(
        &select_landmarks(&closed_eye_478(|_| false), 2, &idx).unwrap(),
        &w,
        k,
    )
    .unwrap();
    let refined = forward(
        &select_landmarks(&closed_eye_478(|_| true), 2, &idx).unwrap(),
        &w,
        k,
    )
    .unwrap();
    println!(
        "closed eyes blink L/R: coarse {:.4} {:.4}, refined {:.4} {:.4}",
        coarse[blink[0]], coarse[blink[1]], refined[blink[0]], refined[blink[1]]
    );
    assert!(blink.iter().all(|&b| coarse[b] < 0.4 && refined[b] > 0.4));
    // The packed corpus rows 65/66 are exactly these two inputs.
    assert_eq!(
        select_landmarks(&closed_eye_478(|_| false), 2, &idx).unwrap(),
        input(65)
    );
    assert_eq!(
        select_landmarks(&closed_eye_478(|_| true), 2, &idx).unwrap(),
        input(66)
    );
}

// ── 10–11: sensitivity witnesses ────────────────────────────────────────────

#[test]
fn landmark_order_is_not_detectable_but_moves_the_output() {
    let (w, k) = (weights("fp16"), constants());
    let x = input(0);
    let base = forward(&x, &w, k).unwrap();
    let reversed: Vec<f32> = x.chunks_exact(2).rev().flatten().copied().collect();
    let r = forward(&reversed, &w, k).unwrap();
    let swapped: Vec<f32> = x.chunks_exact(2).flat_map(|p| [p[1], p[0]]).collect();
    let s = forward(&swapped, &w, k).unwrap();
    println!(
        "order witnesses: reversed landmarks max change {:.3}, x/y swapped {:.3}",
        max_abs(&base, &r),
        max_abs(&base, &s)
    );
    assert!(max_abs(&base, &r) > 0.1 && max_abs(&base, &s) > 0.1);
}

#[test]
fn one_sided_lid_refinement_identifies_the_model_side() {
    // Refine only the lid group packed from iris rows 0..76 (MediaPipe's
    // landmarks 33/133/159…, the subject's right eye in the canonical mesh),
    // then only the other group, and see which blink channel answers.
    let (w, k, names, idx) = (weights("fp16"), constants(), names(), landmark_indices());
    let (bl, br) = (
        names.iter().position(|n| n == "eyeBlinkLeft").unwrap(),
        names.iter().position(|n| n == "eyeBlinkRight").unwrap(),
    );
    let first = forward(
        &select_landmarks(&closed_eye_478(|s| s < 76), 2, &idx).unwrap(),
        &w,
        k,
    )
    .unwrap();
    let second = forward(
        &select_landmarks(&closed_eye_478(|s| s >= 76), 2, &idx).unwrap(),
        &w,
        k,
    )
    .unwrap();
    println!(
        "lids 33/133/159… refined only: eyeBlinkLeft {:.4} eyeBlinkRight {:.4}; lids 263/362/386… only: eyeBlinkLeft {:.4} eyeBlinkRight {:.4}",
        first[bl], first[br], second[bl], second[br]
    );
    // Each one-sided refinement must raise exactly one blink channel, and not the same one.
    let side = |y: &[f32; OUTPUTS]| (y[bl] > 0.4, y[br] > 0.4);
    assert!(matches!(side(&first), (true, false) | (false, true)));
    assert!(matches!(side(&second), (true, false) | (false, true)));
    assert_ne!(side(&first), side(&second));
}
