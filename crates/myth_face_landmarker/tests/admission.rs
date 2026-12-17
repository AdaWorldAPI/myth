//! G4 numerical admission (EXO-640): Myth's Face Landmarker against
//! independent MediaPipe 1.4.0 references, on real single-face photographs.
//!
//! The references come from `tests/fixtures/face-g4-admission/reference.py`
//! (MediaPipe's own FaceDetector and FaceLandmarker, IMAGE mode). Images and
//! references are face-derived and stay out of the repository; this test only
//! reads them and prints aggregate metrics:
//!
//! * detection: IoU with MediaPipe's box, score error, keypoint pixel error;
//! * landmarks: pixel error over all 478 points, the 10 iris points and the
//!   32 eye-contour (eyelid) points, eyelid aperture error, depth error;
//! * blendshapes: absolute error per channel;
//! * time from observation to result per stage, next to MediaPipe's.
//!
//! VIDEO mode (`reference.py video`): synthetic clips cut from the same
//! photographs (a moving, rolling, zooming window; the face then vanishes for
//! a few blank frames and returns). Myth's `detect_for_video` and MediaPipe's
//! run frame by frame with the same timestamps, so detection, tracking ROIs,
//! loss and re-detection, and OneEuro smoothing are all compared through their
//! output: presence per frame, smoothed landmarks and blendshapes.
//!
//! ```text
//! MYTH_FACE_MODELS=<dir with the three bundle members>
//! MYTH_FACE_G4_DIR=<reference.py output: NNNN.ppm + references.json,
//!                   video/ + video_references.json>
//! MYTH_FACE_G4_METRICS=<optional path for the IMAGE-mode aggregates as JSON>
//! MYTH_FACE_G4_VIDEO_METRICS=<optional path for the VIDEO-mode aggregates>
//! MYTH_FACE_G4_DUMP=<optional scratch dir: per-frame blendshape needles and
//!                    landmarks of MediaPipe, Myth and the twin plus rows.tsv,
//!                    for the EXO-631 fold probe; face-derived, never commit it>
//! MYTH_FACE_G4_IMAGE_DUMP=<the same for the IMAGE faces, one row each>
//! The dumps also need the VIDEO / IMAGE test to run (they write as they go).
//! cargo test --release -p myth_face_landmarker --features lance-graph --test admission -- --include-ignored --nocapture
//! ```

#![cfg(feature = "lance-graph")]
// Image/geometry notation (w, h, x, y); whole-pixel boxes compare exactly.
#![allow(clippy::many_single_char_names, clippy::float_cmp)]

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use myth_face_landmarker::oracle::{DecodedModels, ModelSet};
use myth_face_landmarker::topology::{LEFT_EYE, RIGHT_EYE};
use myth_face_landmarker::{
    ExecutionPolicy, Face, FaceLandmarker, FaceLandmarkerConfig, FrameTimings, RgbFrame,
    RunningMode, Timestamp,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn env_dir(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

/// A binary PPM (P6, maxval 255) → (width, height, RGB8).
fn read_ppm(p: &Path) -> (usize, usize, Vec<u8>) {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while b[i].is_ascii_whitespace() {
            i += 1;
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

/// mean, median, p95, max of `v` (empty → zeros).
#[derive(Clone, Copy, Debug, Default)]
struct Summary {
    n: usize,
    mean: f64,
    median: f64,
    p95: f64,
    max: f64,
}

fn summarize(v: &[f64]) -> Summary {
    if v.is_empty() {
        return Summary::default();
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let at = |q: f64| s[((s.len() - 1) as f64 * q).round() as usize];
    Summary {
        n: s.len(),
        mean: s.iter().sum::<f64>() / s.len() as f64,
        median: at(0.5),
        p95: at(0.95),
        max: s[s.len() - 1],
    }
}

impl Summary {
    fn json(self) -> Value {
        json!({"n": self.n, "mean": self.mean, "median": self.median, "p95": self.p95, "max": self.max})
    }

    fn line(self, name: &str, unit: &str) -> String {
        format!(
            "{name:<34} n {:>6}  mean {:>10.4}  median {:>10.4}  p95 {:>10.4}  max {:>10.4} {unit}",
            self.n, self.mean, self.median, self.p95, self.max
        )
    }
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

/// IoU of two `(x, y, w, h)` pixel boxes.
fn iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix = ((a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0])).max(0.0);
    let iy = ((a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1])).max(0.0);
    let inter = ix * iy;
    inter / (a[2] * a[3] + b[2] * b[3] - inter)
}

/// The 32 landmarks on the two eye contours (upper and lower lids).
fn eyelid_points() -> Vec<usize> {
    let set: BTreeSet<usize> = LEFT_EYE
        .iter()
        .chain(&RIGHT_EYE)
        .flat_map(|&(a, b)| [usize::from(a), usize::from(b)])
        .collect();
    set.into_iter().collect()
}

/// Upper/lower lid mid-points per eye: subject's right (159, 145), left (386, 374).
const LID_PAIRS: [(usize, usize); 2] = [(159, 145), (386, 374)];
/// Outer eye corners, for the inter-ocular distance.
const EYE_CORNERS: (usize, usize) = (33, 263);

#[derive(Default)]
struct Errors {
    det_iou: Vec<f64>,
    det_iou_int: Vec<f64>,
    det_box_exact: usize,
    det_score: Vec<f64>,
    det_keypoint_px: Vec<f64>,
    lm_px: Vec<f64>,
    lm_nme: Vec<f64>,
    iris_px: Vec<f64>,
    eyelid_px: Vec<f64>,
    aperture_px: Vec<f64>,
    aperture_iod: Vec<f64>,
    z_px: Vec<f64>,
    blend: Vec<Vec<f64>>,
    myth_ns: [Vec<f64>; 5],
    mediapipe_ns: Vec<f64>,
    /// Myth against itself on the same image one level brighter: the
    /// sensitivity each metric is bounded by (fixture-independent).
    twin: TwinSensitivity,
}

/// Myth's own response to a one-level brighter image, per metric.
#[derive(Default)]
struct TwinSensitivity {
    det_score: Vec<f64>,
    det_keypoint_px: Vec<f64>,
    lm_px: Vec<f64>,
    iris_px: Vec<f64>,
    eyelid_px: Vec<f64>,
    z_px: Vec<f64>,
    blend: Vec<f64>,
    presence_splits: usize,
}

/// Fill `t` with the distance between Myth's face and its twin's.
fn twin_distance(t: &mut TwinSensitivity, a: &Face, b: &Face, w: usize, h: usize) {
    let (wf, hf) = (w as f64, h as f64);
    if let (Some(da), Some(db)) = (&a.detection, &b.detection) {
        t.det_score
            .push((f64::from(da.score) - f64::from(db.score)).abs());
        t.det_keypoint_px.extend(
            da.keypoints
                .iter()
                .zip(&db.keypoints)
                .map(|(p, q)| (f64::from(p.0 - q.0) * wf).hypot(f64::from(p.1 - q.1) * hf)),
        );
    }
    let d: Vec<f64> = a
        .landmarks
        .iter()
        .zip(&b.landmarks)
        .map(|(p, q)| (f64::from(p.x - q.x) * wf).hypot(f64::from(p.y - q.y) * hf))
        .collect();
    t.iris_px.extend(&d[468..478]);
    t.eyelid_px.extend(eyelid_points().iter().map(|&i| d[i]));
    t.lm_px.extend(d);
    t.z_px.extend(
        a.landmarks
            .iter()
            .zip(&b.landmarks)
            .map(|(p, q)| (f64::from(p.z - q.z) * wf).abs()),
    );
    let (ba, bb) = (
        a.blendshapes.as_ref().unwrap(),
        b.blendshapes.as_ref().unwrap(),
    );
    t.blend.extend(
        ba.scores()
            .iter()
            .zip(bb.scores())
            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs()),
    );
}

fn timings(t: &FrameTimings) -> [u64; 5] {
    [
        t.preprocess_ns,
        t.detection_ns,
        t.landmarks_ns,
        t.blendshapes_ns,
        t.total_ns,
    ]
}

fn compare(e: &mut Errors, r: &Value, face: &Face, w: usize, h: usize, names: &[String]) {
    let (wf, hf) = (w as f64, h as f64);
    let px = |x: f32, y: f32| (f64::from(x) * wf, f64::from(y) * hf);
    let dist = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).hypot(a.1 - b.1);

    // Detection: Myth's box (image-normalised floats) against MediaPipe's
    // integer pixel box; keypoints are normalised on both sides.
    if let (Some(d), Some(rd)) = (&face.detection, r.get("detection").filter(|v| !v.is_null())) {
        let mb = rd["box_px"].as_array().unwrap();
        let theirs = [f(&mb[0]), f(&mb[1]), f(&mb[2]), f(&mb[3])];
        let ours = [
            f64::from(d.xmin) * wf,
            f64::from(d.ymin) * hf,
            f64::from(d.width) * wf,
            f64::from(d.height) * hf,
        ];
        let v = iou(ours, theirs);
        if v < 0.97 {
            println!(
                "  {} detection IoU {v:.4}: Myth box {ours:.2?} px, MediaPipe box {theirs:?} px",
                r["id"].as_str().unwrap()
            );
        }
        e.det_iou.push(v);
        // MediaPipe's task API reports whole pixels: as observed on this
        // corpus, origin and size truncated, a negative origin clamped to 0
        // (the size is kept). The same conversion applied to Myth's box.
        let int = [
            ours[0].floor().max(0.0),
            ours[1].floor().max(0.0),
            ours[2].floor(),
            ours[3].floor(),
        ];
        e.det_iou_int.push(iou(int, theirs));
        e.det_box_exact += usize::from(int == theirs);
        let ds = (f64::from(d.score) - f(&rd["score"])).abs();
        if ds > 5e-4 {
            println!(
                "  {} detection score: Myth {:.6}, MediaPipe {:.6}, |error| {ds:.6}",
                r["id"].as_str().unwrap(),
                d.score,
                f(&rd["score"])
            );
        }
        e.det_score.push(ds);
        for (k, kp) in d.keypoints.iter().zip(rd["keypoints"].as_array().unwrap()) {
            let t = (f(&kp[0]) * wf, f(&kp[1]) * hf);
            e.det_keypoint_px.push(dist(px(k.0, k.1), t));
        }
    }

    // Landmarks.
    let theirs: Vec<(f64, f64, f64)> = r["landmarks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (f(&p[0]) * wf, f(&p[1]) * hf, f(&p[2]) * wf))
        .collect();
    assert_eq!(theirs.len(), face.landmarks.len());
    let iod = dist(
        (theirs[EYE_CORNERS.0].0, theirs[EYE_CORNERS.0].1),
        (theirs[EYE_CORNERS.1].0, theirs[EYE_CORNERS.1].1),
    );
    let err: Vec<f64> = face
        .landmarks
        .iter()
        .zip(&theirs)
        .map(|(l, t)| dist(px(l.x, l.y), (t.0, t.1)))
        .collect();
    e.lm_nme
        .push(err.iter().sum::<f64>() / err.len() as f64 / iod);
    e.lm_px.extend(&err);
    e.iris_px.extend(&err[468..478]);
    e.eyelid_px.extend(eyelid_points().iter().map(|&i| err[i]));
    for (up, lo) in LID_PAIRS {
        let ours = dist(
            px(face.landmarks[up].x, face.landmarks[up].y),
            px(face.landmarks[lo].x, face.landmarks[lo].y),
        );
        let ref_ = dist((theirs[up].0, theirs[up].1), (theirs[lo].0, theirs[lo].1));
        e.aperture_px.push((ours - ref_).abs());
        e.aperture_iod.push((ours - ref_).abs() / iod);
    }
    e.z_px.extend(
        face.landmarks
            .iter()
            .zip(&theirs)
            .map(|(l, t)| (f64::from(l.z) * wf - t.2).abs()),
    );

    // Blendshapes, matched by MediaPipe's channel name.
    let b = face.blendshapes.as_ref().unwrap();
    let rb = &r["blendshapes"];
    for (c, name) in names.iter().enumerate() {
        e.blend[c].push((f64::from(b.get(name).unwrap()) - f(&rb[name])).abs());
    }
}

#[test]
#[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_G4_DIR (face-derived, not committed)"]
fn myth_against_independent_mediapipe_references() {
    let dir = env_dir("MYTH_FACE_G4_DIR");
    let refs: Value =
        serde_json::from_slice(&std::fs::read(dir.join("references.json")).unwrap()).unwrap();
    let mut cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
    cfg.options.output_face_blendshapes = true;
    let names = cfg.blendshapes.output_names.clone();
    let bytes = ModelSet::read_dir(&env_dir("MYTH_FACE_MODELS"), &cfg).unwrap();
    let models = DecodedModels::decode(&cfg, &bytes).unwrap();
    let mut lm = FaceLandmarker::prepare(cfg, &models).unwrap();

    let mut e = Errors {
        blend: vec![Vec::new(); names.len()],
        ..Errors::default()
    };
    // (MediaPipe face, Myth face) agreement counts.
    let mut agree = [[0usize; 2]; 2];
    // Independent faces as single-frame rows, one segment each, for the
    // EXO-631 fold probe (scratch only; see `NeedleDump`).
    let mut dump = std::env::var_os("MYTH_FACE_G4_IMAGE_DUMP").map(|_| {
        NeedleDump::new(
            &["clip", "frame", "kind", "seg_myth", "seg_mediapipe"],
            &["mediapipe", "myth"],
        )
    });
    let images = refs["images"].as_array().unwrap();
    for (k, r) in images.iter().enumerate() {
        let id = r["id"].as_str().unwrap();
        let (w, h, rgb) = read_ppm(&dir.join(format!("{id}.ppm")));
        assert_eq!(
            myth_face_landmarker::identity::hex(&Sha256::digest(&rgb)),
            r["pixels_sha256"].as_str().unwrap(),
            "{id}: pixels differ from the ones MediaPipe saw"
        );
        let frame = RgbFrame::packed(w, h, &rgb).unwrap();
        let out = lm.detect(&frame).unwrap();
        assert_eq!(out.policy(), ExecutionPolicy::Oracle);
        let theirs = !r["landmarks"].is_null();
        let ours = out.faces.first();
        if let Some(d) = dump.as_mut() {
            let lead = [
                "image".to_owned(),
                k.to_string(),
                "image".to_owned(),
                k.to_string(),
                k.to_string(),
            ];
            d.push(
                &lead,
                vec![
                    dumped_reference(r, &names, w, h),
                    ours.map(|f| dumped(f, &names, w, h)),
                ],
            );
        }
        agree[usize::from(theirs)][usize::from(ours.is_some())] += 1;
        let lifted = brighter(&rgb);
        let twin = lm
            .detect(&RgbFrame::packed(w, h, &lifted).unwrap())
            .unwrap();
        e.twin.presence_splits += usize::from(twin.faces.is_empty() != ours.is_none());
        if let (Some(a), Some(b)) = (ours, twin.faces.first()) {
            twin_distance(&mut e.twin, a, b, w, h);
        }
        if let (true, Some(face)) = (theirs, ours) {
            compare(&mut e, r, face, w, h, &names);
            for (k, v) in timings(&out.timings).into_iter().enumerate() {
                e.myth_ns[k].push(v as f64);
            }
            e.mediapipe_ns.push(f(&r["mediapipe_landmarker_ns"]));
        }
    }

    if let (Some(d), Some(p)) = (&dump, std::env::var_os("MYTH_FACE_G4_IMAGE_DUMP")) {
        d.write(Path::new(&p));
    }

    let rows: Vec<(&str, &str, Summary)> = vec![
        ("detection IoU (raw box)", "", summarize(&e.det_iou)),
        (
            "detection IoU (MediaPipe pixels)",
            "",
            summarize(&e.det_iou_int),
        ),
        ("detection |score error|", "", summarize(&e.det_score)),
        (
            "detection keypoint error",
            "px",
            summarize(&e.det_keypoint_px),
        ),
        ("landmark error (478)", "px", summarize(&e.lm_px)),
        ("landmark NME (per face, /IOD)", "", summarize(&e.lm_nme)),
        ("iris error (468-477)", "px", summarize(&e.iris_px)),
        ("eyelid contour error (32)", "px", summarize(&e.eyelid_px)),
        ("eyelid aperture |error|", "px", summarize(&e.aperture_px)),
        (
            "eyelid aperture |error| / IOD",
            "",
            summarize(&e.aperture_iod),
        ),
        ("landmark depth |error|", "px", summarize(&e.z_px)),
        ("myth preprocess", "ns", summarize(&e.myth_ns[0])),
        ("myth detection", "ns", summarize(&e.myth_ns[1])),
        ("myth landmarks", "ns", summarize(&e.myth_ns[2])),
        ("myth blendshapes", "ns", summarize(&e.myth_ns[3])),
        ("myth observation->result", "ns", summarize(&e.myth_ns[4])),
        (
            "mediapipe observation->result",
            "ns",
            summarize(&e.mediapipe_ns),
        ),
    ];
    println!(
        "G4 admission [{}] vs MediaPipe {}: {} images; face in both {}, MediaPipe only {}, Myth only {}, neither {}",
        ExecutionPolicy::Oracle.label(),
        refs["mediapipe"].as_str().unwrap(),
        images.len(),
        agree[1][1],
        agree[1][0],
        agree[0][1],
        agree[0][0]
    );
    for (name, unit, s) in &rows {
        println!("{}", s.line(name, unit));
    }
    println!(
        "detection box identical after MediaPipe's pixel conversion: {}/{}",
        e.det_box_exact,
        e.det_iou.len()
    );
    let blend: Vec<(String, Summary)> = names
        .iter()
        .zip(&e.blend)
        .map(|(n, v)| (n.clone(), summarize(v)))
        .collect();
    println!("blendshape |error| per channel (mean / max):");
    for (n, s) in &blend {
        println!("  {n:<20} {:.5} / {:.5}", s.mean, s.max);
    }
    let all_blend: Vec<f64> = e.blend.iter().flatten().copied().collect();
    let all = summarize(&all_blend);
    println!("{}", all.line("blendshape |error| (all channels)", ""));
    // Each metric next to Myth's own one-level sensitivity on the same images.
    let t = &e.twin;
    let pairs: Vec<(&str, &str, Summary, Summary)> = vec![
        (
            "detection score",
            "",
            summarize(&e.det_score),
            summarize(&t.det_score),
        ),
        (
            "detection keypoints",
            "px",
            summarize(&e.det_keypoint_px),
            summarize(&t.det_keypoint_px),
        ),
        ("landmarks", "px", summarize(&e.lm_px), summarize(&t.lm_px)),
        ("iris", "px", summarize(&e.iris_px), summarize(&t.iris_px)),
        (
            "eyelids",
            "px",
            summarize(&e.eyelid_px),
            summarize(&t.eyelid_px),
        ),
        ("depth", "px", summarize(&e.z_px), summarize(&t.z_px)),
        ("blendshapes", "", all, summarize(&t.blend)),
    ];
    println!(
        "against Myth's one-level sensitivity (presence differs on {} images):",
        t.presence_splits
    );
    for (name, unit, ours, twin) in &pairs {
        println!(
            "  {name:<16} p95 {:.5} vs {:.5} {unit} (ratio {:.2}); max {:.5} vs {:.5} {unit} (ratio {:.2})",
            ours.p95,
            twin.p95,
            ours.p95 / twin.p95,
            ours.max,
            twin.max,
            ours.max / twin.max
        );
    }

    if let Some(p) = std::env::var_os("MYTH_FACE_G4_METRICS") {
        let metrics = json!({
            "policy": ExecutionPolicy::Oracle.label(),
            "mediapipe": refs["mediapipe"],
            "task_sha256": refs["task_sha256"],
            "selection": refs["selection"],
            "images": images.len(),
            "detection_box_identical_after_pixel_conversion": e.det_box_exact,
            "agreement": {
                "both": agree[1][1], "mediapipe_only": agree[1][0],
                "myth_only": agree[0][1], "neither": agree[0][0],
            },
            "metrics": rows.iter().map(|(n, u, s)| (format!("{n} {u}").trim().to_owned(), s.json()))
                .collect::<serde_json::Map<_, _>>(),
            "blendshapes_all": all.json(),
            "blendshapes": blend.iter().map(|(n, s)| (n.clone(), s.json()))
                .collect::<serde_json::Map<_, _>>(),
        });
        std::fs::write(p, serde_json::to_vec_pretty(&metrics).unwrap()).unwrap();
    }

    // Every face MediaPipe finds, Myth finds, and nothing else.
    assert_eq!(
        agree[1][0] + agree[0][1],
        0,
        "presence disagrees with MediaPipe"
    );
    assert!(agree[1][1] > 0);
    // The box is compared after MediaPipe's pixel conversion; the raw IoU is
    // only reported (a face crossing the image edge drops it to 0.60).
    assert!(e.det_iou_int.iter().all(|&v| v >= 0.98), "detection IoU");
    // Every metric relative to Myth's own sensitivity to a one-level brighter
    // image, measured on the same images, so the bound holds on any fixture
    // set. With the preprocessing matching MediaPipe's OpenCV exactly, the
    // first runs sit at 0.00-0.03 of that sensitivity (p95 and max) on WIDER,
    // SFHQ-T2I SDXL and the ChatGPT set; before that fix, exact 1/32-pixel ties
    // put them at 0.17-0.27 (WIDER) and up to 1.6 (ChatGPT, 623 px). The
    // bounds sit between the two.
    for (name, _, ours, twin) in &pairs {
        assert!(
            ours.p95 <= 0.1 * twin.p95,
            "{name}: p95 {} vs sensitivity {}",
            ours.p95,
            twin.p95
        );
        assert!(
            ours.max <= 0.1 * twin.max,
            "{name}: max {} vs sensitivity {}",
            ours.max,
            twin.max
        );
    }
}

/// Per-point pixel errors of Myth's landmarks against a reference frame.
fn landmark_px_errors(face: &Face, refs: &Value, w: usize, h: usize) -> Vec<f64> {
    let (wf, hf) = (w as f64, h as f64);
    let theirs = refs.as_array().unwrap();
    assert_eq!(theirs.len(), face.landmarks.len());
    face.landmarks
        .iter()
        .zip(theirs)
        .map(|(l, t)| {
            (f64::from(l.x) * wf - f(&t[0]) * wf).hypot(f64::from(l.y) * hf - f(&t[1]) * hf)
        })
        .collect()
}

/// Which part of a clip a frame belongs to (for reporting).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    /// The clip's first frame: detector, no smoothing history.
    First,
    /// Later frames of the opening motion.
    Tracked,
    /// Frames after the blank gap.
    Returned,
}

/// One G3 segment: the frames from one Myth detector run up to the next.
struct Segment {
    clip: String,
    id: usize,
    start: u64,
    /// Myth against MediaPipe, tracked frames of the segment.
    ours: Vec<f64>,
    /// Myth against its twin, tracked frames where both share the detector history.
    twin: Vec<f64>,
}

#[derive(Default)]
struct VideoErrors {
    lm_px: [Vec<f64>; 3],
    /// Frames whose face came from this frame's detector (frame 0, every re-detection).
    fresh_px: Vec<f64>,
    /// Frames whose face came from the tracked ROI, in any phase.
    tracked_px: Vec<f64>,
    iris_px: Vec<f64>,
    eyelid_px: Vec<f64>,
    blend: Vec<f64>,
    tracked_ns: Vec<f64>,
    mediapipe_ns: Vec<f64>,
    /// Myth against itself with the clip's first frame one level brighter:
    /// how far a tiny input difference travels through the tracking loop.
    /// Only frames where both share the detector history since their last
    /// joint detector run; diverged control flow is counted separately.
    self_px: [Vec<f64>; 3],
    /// Frames where Myth and its twin disagree on presence.
    twin_presence_splits: usize,
    /// Frames where the twin's detector history differs from Myth's.
    twin_diverged_frames: usize,
}

/// Every channel one level brighter (saturating at 255).
fn brighter(rgb: &[u8]) -> Vec<u8> {
    rgb.iter().map(|v| v.saturating_add(1)).collect()
}

/// Pixel distance between two landmark sets of the same frame.
fn landmark_px_distance(a: &Face, b: &Face, w: usize, h: usize) -> Vec<f64> {
    a.landmarks
        .iter()
        .zip(&b.landmarks)
        .map(|(p, q)| (f64::from(p.x - q.x) * w as f64).hypot(f64::from(p.y - q.y) * h as f64))
        .collect()
}

/// The u8 needle of a score: `round_ties_even(255 · clamp(score, 0, 1))`, in f64.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // 0..=255 by the clamp
fn needle(score: f64) -> u8 {
    (255.0 * score.clamp(0.0, 1.0)).round_ties_even() as u8
}

/// One source's per-row face: 52 Blendshape needles and 478 landmark pixels.
type Dumped = Option<(Vec<u8>, Vec<f32>)>;

/// Scratch-only dump for the EXO-631 fold probe (lance-graph #2424, M3), in
/// the contract the probe reads by column name:
/// * `rows.tsv`: the caller's leading columns (`clip`, `frame`, `kind`,
///   `seg_<source>`, …), then `present_<source>` per source;
/// * `needles_<source>.u8`: row-major `[row][52]`,
///   `u = round_ties_even(255 · clamp(score, 0, 1))`;
/// * `landmarks_<source>.f32`: row-major `[row][478][2]` pixel coordinates,
///   little-endian.
///
/// A missing face is a zero row with presence 0, never a guess.
struct NeedleDump {
    columns: Vec<&'static str>,
    sources: Vec<&'static str>,
    rows: String,
    needles: Vec<Vec<u8>>,
    landmarks: Vec<Vec<f32>>,
}

impl NeedleDump {
    fn new(columns: &[&'static str], sources: &[&'static str]) -> Self {
        Self {
            columns: columns.to_vec(),
            sources: sources.to_vec(),
            rows: String::new(),
            needles: vec![Vec::new(); sources.len()],
            landmarks: vec![Vec::new(); sources.len()],
        }
    }

    /// `lead` holds the leading columns' values, `faces` one entry per source.
    fn push(&mut self, lead: &[String], faces: Vec<Dumped>) {
        assert_eq!(
            (lead.len(), faces.len()),
            (self.columns.len(), self.sources.len())
        );
        let present: Vec<String> = faces
            .iter()
            .map(|f| u8::from(f.is_some()).to_string())
            .collect();
        writeln!(self.rows, "{}\t{}", lead.join("\t"), present.join("\t")).unwrap();
        for (k, face) in faces.into_iter().enumerate() {
            let (n, l) = face.unwrap_or_else(|| (vec![0; 52], vec![0.0; 478 * 2]));
            assert_eq!((n.len(), l.len()), (52, 478 * 2));
            self.needles[k].extend(n);
            self.landmarks[k].extend(l);
        }
    }

    fn write(&self, dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let present: Vec<String> = self
            .sources
            .iter()
            .map(|s| format!("present_{s}"))
            .collect();
        let header = format!("{}\t{}\n", self.columns.join("\t"), present.join("\t"));
        std::fs::write(dir.join("rows.tsv"), format!("{header}{}", self.rows)).unwrap();
        for (k, s) in self.sources.iter().enumerate() {
            std::fs::write(dir.join(format!("needles_{s}.u8")), &self.needles[k]).unwrap();
            let bytes: Vec<u8> = self.landmarks[k]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(dir.join(format!("landmarks_{s}.f32")), bytes).unwrap();
        }
    }
}

/// Myth's face as dumped: needles in `names` order, landmarks in pixels.
fn dumped(face: &Face, names: &[String], w: usize, h: usize) -> (Vec<u8>, Vec<f32>) {
    let b = face.blendshapes.as_ref().unwrap();
    let needles = names
        .iter()
        .map(|n| needle(f64::from(b.get(n).unwrap())))
        .collect();
    let px = face
        .landmarks
        .iter()
        .flat_map(|l| [l.x * w as f32, l.y * h as f32])
        .collect();
    (needles, px)
}

/// A MediaPipe reference face as dumped: needles from its f32 scores (exact in
/// the JSON), landmarks in pixels.
#[allow(clippy::cast_possible_truncation)] // pixel coordinates back to f32
fn dumped_reference(r: &Value, names: &[String], w: usize, h: usize) -> Dumped {
    if r["landmarks"].is_null() {
        return None;
    }
    let needles = names
        .iter()
        .map(|n| needle(f(&r["blendshapes"][n.as_str()])))
        .collect();
    let px = r["landmarks"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|p| [(f(&p[0]) * w as f64) as f32, (f(&p[1]) * h as f64) as f32])
        .collect();
    Some((needles, px))
}

#[test]
#[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_G4_DIR (face-derived, not committed)"]
#[allow(clippy::too_many_lines)] // one pass over the clips, then the report
fn video_mode_against_independent_mediapipe_references() {
    let dir = env_dir("MYTH_FACE_G4_DIR");
    let refs: Value =
        serde_json::from_slice(&std::fs::read(dir.join("video_references.json")).unwrap()).unwrap();
    let mut cfg = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
    cfg.options.output_face_blendshapes = true;
    cfg.options.running_mode = RunningMode::Video;
    let names = cfg.blendshapes.output_names.clone();
    let bytes = ModelSet::read_dir(&env_dir("MYTH_FACE_MODELS"), &cfg).unwrap();
    let models = DecodedModels::decode(&cfg, &bytes).unwrap();
    let eyelids = eyelid_points();
    let mut dump = std::env::var_os("MYTH_FACE_G4_DUMP").map(|_| {
        NeedleDump::new(
            &[
                "clip",
                "frame",
                "kind",
                "det_myth",
                "det_twin",
                "seg_myth",
                "seg_twin",
                "seg_mediapipe",
            ],
            &["mediapipe", "myth", "twin"],
        )
    });

    let mut e = VideoErrors::default();
    let (mut frames_total, mut agree, mut detector_runs) = (0usize, 0usize, 0usize);
    let mut twin_runs = 0usize;
    let mut schedule_breaks = 0usize;
    let mut detector_frames: BTreeSet<Vec<u64>> = BTreeSet::new();
    let mut segments: Vec<Segment> = Vec::new();
    let clips = refs["clips"].as_array().unwrap();
    for clip in clips {
        // One fresh landmarker per clip, as MediaPipe had.
        let mut lm = FaceLandmarker::prepare(cfg.clone(), &models).unwrap();
        let mut twin = FaceLandmarker::prepare(cfg.clone(), &models).unwrap();
        let id = clip["id"].as_str().unwrap();
        let mut ran = Vec::new();
        let mut seen_blank = false;
        let mut first_face = true;
        // Whether Myth had a face on the previous frame (none before frame 0).
        let mut had_face = false;
        // Whether the twin's control flow left Myth's since their last joint
        // detector run; a joint run restores bit-identity (asserted below).
        let mut diverged = false;
        for r in clip["frames"].as_array().unwrap() {
            let i = r["frame"].as_u64().unwrap();
            let (w, h, rgb) = read_ppm(&dir.join("video").join(id).join(format!("{i:03}.ppm")));
            assert_eq!(
                myth_face_landmarker::identity::hex(&Sha256::digest(&rgb)),
                r["pixels_sha256"].as_str().unwrap(),
                "{id}/{i}: pixels differ from the ones MediaPipe saw"
            );
            let frame = RgbFrame::packed(w, h, &rgb).unwrap();
            // MediaPipe takes whole milliseconds; the same instant in ns.
            let t = Timestamp(r["timestamp_ms"].as_u64().unwrap() * 1_000_000);
            let out = lm.detect_for_video(&frame, t).unwrap();
            assert_eq!(out.policy(), ExecutionPolicy::Oracle);
            let twin_out = if i == 0 {
                let lifted = brighter(&rgb);
                twin.detect_for_video(&RgbFrame::packed(w, h, &lifted).unwrap(), t)
            } else {
                twin.detect_for_video(&frame, t)
            }
            .unwrap();
            frames_total += 1;
            if out.detector_ran {
                detector_runs += 1;
                ran.push(i);
                segments.push(Segment {
                    clip: id.to_owned(),
                    id: segments.len(),
                    start: i,
                    ours: Vec::new(),
                    twin: Vec::new(),
                });
            }
            // G3: the detector runs exactly when no face is being tracked.
            schedule_breaks += usize::from(out.detector_ran == had_face);
            had_face = !out.faces.is_empty();
            if out.detector_ran && twin_out.detector_ran {
                diverged = false;
            } else if out.detector_ran != twin_out.detector_ran {
                diverged = true;
            }
            if out.faces.is_empty() != twin_out.faces.is_empty() {
                e.twin_presence_splits += 1;
                diverged = true;
            }
            e.twin_diverged_frames += usize::from(diverged);
            let theirs = !r["landmarks"].is_null();
            let ours = out.faces.first();
            agree += usize::from(theirs == ours.is_some());
            twin_runs += usize::from(twin_out.detector_ran);
            if let Some(d) = dump.as_mut() {
                // Segments increment at each side's own detector runs; MediaPipe
                // exposes no schedule, so it shares Myth's.
                let seg_myth = (segments.len() - 1).to_string();
                d.push(
                    &[
                        id.to_owned(),
                        i.to_string(),
                        r["kind"].as_str().unwrap().to_owned(),
                        u8::from(out.detector_ran).to_string(),
                        u8::from(twin_out.detector_ran).to_string(),
                        seg_myth.clone(),
                        (twin_runs - 1).to_string(),
                        seg_myth,
                    ],
                    vec![
                        dumped_reference(r, &names, w, h),
                        ours.map(|f| dumped(f, &names, w, h)),
                        twin_out.faces.first().map(|f| dumped(f, &names, w, h)),
                    ],
                );
            }
            if r["kind"] == "blank" {
                seen_blank = true;
            }
            let (true, Some(face)) = (theirs, ours) else {
                continue;
            };
            let phase = if first_face {
                Phase::First
            } else if seen_blank {
                Phase::Returned
            } else {
                Phase::Tracked
            };
            first_face = false;
            let seg = segments.last_mut().unwrap();
            if let (false, Some(other)) = (diverged, twin_out.faces.first()) {
                let d = landmark_px_distance(face, other, w, h);
                if !out.detector_ran {
                    seg.twin.extend(&d);
                }
                e.self_px[phase as usize].extend(d);
            }
            let err = landmark_px_errors(face, &r["landmarks"], w, h);
            if std::env::var_os("MYTH_FACE_G4_TRACE").is_some() {
                // How far smoothing moved Myth's landmarks, next to the error.
                let moved = face.unsmoothed_landmarks.as_ref().map_or(0.0, |u| {
                    u.iter()
                        .zip(&face.landmarks)
                        .map(|(a, b)| {
                            (f64::from(a.x - b.x) * w as f64).hypot(f64::from(a.y - b.y) * h as f64)
                        })
                        .sum::<f64>()
                        / u.len() as f64
                });
                println!(
                    "  {id}/{i:03} {phase:?}: error mean {:.4} max {:.4} px; smoothing moved {moved:.4} px",
                    err.iter().sum::<f64>() / err.len() as f64,
                    err.iter().copied().fold(0.0, f64::max)
                );
            }
            e.iris_px.extend(&err[468..478]);
            e.eyelid_px.extend(eyelids.iter().map(|&k| err[k]));
            if out.detector_ran {
                e.fresh_px.extend(&err);
            } else {
                e.tracked_px.extend(&err);
                seg.ours.extend(&err);
                e.tracked_ns.push(out.timings.total_ns as f64);
            }
            e.lm_px[phase as usize].extend(err);
            let b = face.blendshapes.as_ref().unwrap();
            for n in &names {
                e.blend
                    .push((f64::from(b.get(n).unwrap()) - f(&r["blendshapes"][n.as_str()])).abs());
            }
            e.mediapipe_ns.push(f(&r["mediapipe_ns"]));
        }
        detector_frames.insert(ran);
    }

    // The yardstick: the twin's divergence on the opening motion, aligned frames only.
    let yard = summarize(&e.self_px[Phase::Tracked as usize]);
    let ours = summarize(&e.tracked_px);
    let all_lm: Vec<f64> = e.lm_px.iter().flatten().copied().collect();
    let rows: Vec<(&str, &str, Summary)> = vec![
        ("landmark error, all frames", "px", summarize(&all_lm)),
        ("landmark error, first frame", "px", summarize(&e.lm_px[0])),
        (
            "landmark error, opening motion",
            "px",
            summarize(&e.lm_px[1]),
        ),
        ("landmark error, after return", "px", summarize(&e.lm_px[2])),
        (
            "landmark error, detector frames",
            "px",
            summarize(&e.fresh_px),
        ),
        ("landmark error, tracked frames", "px", ours),
        ("iris error", "px", summarize(&e.iris_px)),
        ("eyelid contour error", "px", summarize(&e.eyelid_px)),
        ("blendshape |error|", "", summarize(&e.blend)),
        (
            "myth vs myth+1, first frame",
            "px",
            summarize(&e.self_px[0]),
        ),
        ("myth vs myth+1, opening motion", "px", yard),
        (
            "myth vs myth+1, after return",
            "px",
            summarize(&e.self_px[2]),
        ),
        ("myth tracked frame", "ns", summarize(&e.tracked_ns)),
        ("mediapipe VIDEO frame", "ns", summarize(&e.mediapipe_ns)),
    ];
    println!(
        "G4 VIDEO [{}] vs MediaPipe {}: {} clips, {} frames; presence agrees on {}; Myth detector ran on {} frames, per clip at {:?}",
        ExecutionPolicy::Oracle.label(),
        refs["mediapipe"].as_str().unwrap(),
        clips.len(),
        frames_total,
        agree,
        detector_runs,
        detector_frames
    );
    println!(
        "twin: presence differs from Myth on {} frames; control flow diverged on {} frames (excluded from the yardstick)",
        e.twin_presence_splits, e.twin_diverged_frames
    );
    for (name, unit, s) in &rows {
        println!("{}", s.line(name, unit));
    }
    // Per G3 segment: effective samples are closer to segments than frames.
    let mut seg_rows = Vec::new();
    for s in segments.iter().filter(|s| !s.ours.is_empty()) {
        let (o, t) = (summarize(&s.ours), summarize(&s.twin));
        println!(
            "  segment {:>3} clip {} from frame {:>2}: {:>2} tracked frames; Myth vs MediaPipe p95 {:.4} max {:.4} px; twin p95 {:.4} max {:.4} px",
            s.id,
            s.clip,
            s.start,
            s.ours.len() / 478,
            o.p95,
            o.max,
            t.p95,
            t.max
        );
        seg_rows.push(json!({
            "segment": s.id, "clip": s.clip, "start": s.start, "tracked_frames": s.ours.len() / 478,
            "ours": o.json(), "twin": t.json(),
        }));
    }

    if let Some(p) = std::env::var_os("MYTH_FACE_G4_VIDEO_METRICS") {
        let metrics = json!({
            "policy": ExecutionPolicy::Oracle.label(),
            "mediapipe": refs["mediapipe"],
            "task_sha256": refs["task_sha256"],
            "plan": refs["plan"],
            "frame_ms": refs["frame_ms"],
            "clips": clips.len(),
            "frames": frames_total,
            "presence_agrees": agree,
            "detector_runs": detector_runs,
            "detector_frames_per_clip": detector_frames.iter().collect::<Vec<_>>(),
            "twin_presence_splits": e.twin_presence_splits,
            "twin_diverged_frames": e.twin_diverged_frames,
            "metrics": rows.iter().map(|(n, u, s)| (format!("{n} {u}").trim().to_owned(), s.json()))
                .collect::<serde_json::Map<_, _>>(),
            "segments": seg_rows,
        });
        std::fs::write(p, serde_json::to_vec_pretty(&metrics).unwrap()).unwrap();
    }
    if let (Some(d), Some(p)) = (&dump, std::env::var_os("MYTH_FACE_G4_DUMP")) {
        d.write(Path::new(&p));
    }

    assert_eq!(agree, frames_total, "presence disagrees with MediaPipe");
    assert_ne!(e.tracked_px.len(), 0, "no tracked frame was compared");
    // G3 behaviour on every frame: the detector runs exactly when the previous
    // frame left no face to track (frame 0, after a loss), never while tracking.
    // On the WIDER clips that is frames 0, 31, 32 and 33: the first blank frame
    // still tracks and loses the face.
    assert_eq!(
        schedule_breaks, 0,
        "detector ran while tracking, or not after a loss"
    );
    // A joint detector run restores bit-identity: after the return, Myth and
    // its one-level-brighter twin agree exactly wherever their control flow does.
    assert!(
        e.self_px[2].iter().all(|&d| d == 0.0),
        "state survived the loss"
    );
    let worst = |v: &[f64]| summarize(v).max;
    // Every fresh detection (frame 0, the return, any re-detection) agrees
    // with MediaPipe as closely as IMAGE mode does.
    assert!(worst(&e.fresh_px) < 0.05, "detector frames");
    // Every tracked frame, before and after the return: within Myth's own
    // sensitivity to a one-level change of frame 0, measured on the opening
    // motion where the twin shares Myth's control flow. First runs, as a ratio
    // to that sensitivity (p95, max): see tests/fixtures/face-g4-admission/README.md.
    assert!(
        ours.p95 <= 1.25 * yard.p95,
        "tracked p95 {} vs sensitivity {}",
        ours.p95,
        yard.p95
    );
    assert!(
        ours.max <= 2.0 * yard.max,
        "tracked max {} vs sensitivity {}",
        ours.max,
        yard.max
    );
    assert!(worst(&e.blend) < 0.5, "blendshapes");
}
