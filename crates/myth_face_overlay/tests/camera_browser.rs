//! The browser camera end to end: `getUserMedia` → frames with strictly
//! increasing timestamps → the display texture → the rendered overlay
//! (WebGL2, the downlevel tier).
//!
//! These tests need a camera. In headless Chromium, run them with the fake
//! capture device (a moving test pattern) and auto-granted permission:
//!
//! ```text
//! --use-fake-device-for-media-stream --use-fake-ui-for-media-stream
//! ```
//!
//! Without a camera they fail instead of skipping: a pass must mean frames
//! were really acquired.
#![cfg(target_arch = "wasm32")]
// Short names mirror pixel notation; renderer futures are large.
#![allow(clippy::many_single_char_names, clippy::large_futures)]

mod common;

use common::browser::{errors, install_logger, pixel, pixels, renderer, sleep_ms};
use myth_assets::AssetServer;
use myth_face_landmarker::{ExecutionPolicy, FaceLandmarkerResult, FrameTimings, Timestamp};
use myth_face_overlay::{
    BlendshapeChannels, BrowserCamera, CameraOptions, FaceOverlay, FrameDisplay, FrameSource,
    FrameUpdate, OverlayBuilder, OverlayLayout, OverlayScene, SourceFrame, canvas_camera,
};
use myth_render::Renderer;
use myth_render::renderer::FrameTime;
use myth_scene::Scene;
use wasm_bindgen_test::{console_log, wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

/// Readback rows must be 256-byte aligned: widths are multiples of 64.
const W: u32 = 640;
const H: u32 = 384;

async fn open() -> BrowserCamera {
    BrowserCamera::open(&CameraOptions::default())
        .await
        .unwrap_or_else(|e| panic!("camera: {e} (run with the fake capture device flags)"))
}

/// The next new frame, waiting up to 5 s.
async fn next(camera: &mut BrowserCamera) -> SourceFrame {
    for _ in 0..500 {
        if let Some(f) = camera.capture().expect("readback") {
            return f;
        }
        sleep_ms(10).await;
    }
    panic!("no new camera frame within 5 s");
}

#[wasm_bindgen_test]
async fn camera_delivers_frames_with_increasing_timestamps() {
    install_logger();
    let mut camera = open().await;
    let (w, h) = camera.size();
    console_log!("camera '{}' at {w}x{h}", camera.label());
    assert!(w > 0 && h > 0);

    let mut stamps: Vec<Timestamp> = Vec::new();
    for _ in 0..5 {
        let f = next(&mut camera).await;
        let frame = f.frame.as_frame();
        assert_eq!((frame.width(), frame.height()), (w as usize, h as usize));
        assert_eq!(camera.display_rgba().len(), w as usize * h as usize * 4);
        // The RGB frame is the RGBA readback without alpha.
        let rgba = camera.display_rgba();
        for (x, y) in [
            (0, 0),
            (w as usize / 2, h as usize / 3),
            (w as usize - 1, h as usize - 1),
        ] {
            let i = (y * w as usize + x) * 4;
            assert_eq!(frame.pixel(x, y), [rgba[i], rgba[i + 1], rgba[i + 2]]);
        }
        stamps.push(f.timestamp.expect("camera frames carry a timestamp"));
    }
    assert!(
        stamps.windows(2).all(|p| p[0] < p[1]),
        "timestamps must increase strictly: {stamps:?}"
    );
    assert_eq!(camera.frames_read(), 5);
    let span = stamps[4].ns() - stamps[0].ns();
    console_log!("5 frames over {span} ns ({} ns per frame)", span / 4);

    // Not a blank image: the test pattern has structure.
    let rgba = camera.display_rgba();
    let (lo, hi) = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2]))
        .fold((u16::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
    assert!(hi - lo > 48, "camera frame is flat ({lo}..{hi})");

    // Polling right after a read finds nothing new until the camera presents
    // another frame (no duplicates).
    let again = camera.next_frame();
    if let Some(f) = again {
        assert!(f.timestamp.unwrap() > stamps[4]);
    }
    camera.stop();
}

/// An overlay with no face (the LOST state) for a frame of the camera's size:
/// only the frame shows inside the image quad apart from the state text.
fn no_face_overlay(w: u32, h: u32) -> FaceOverlay {
    let result = FaceLandmarkerResult {
        timestamp: Some(Timestamp::from_ns(1)),
        image_width: w as usize,
        image_height: h as usize,
        faces: Vec::new(),
        detector_ran: true,
        timings: FrameTimings::new(ExecutionPolicy::Oracle),
    };
    let channels = BlendshapeChannels::from_config(
        &myth_face_landmarker::config::BlendshapesConfig::float16_v1(),
    );
    OverlayBuilder::new(OverlayLayout::split(W, H, 0.4), channels).build(&result)
}

async fn render(renderer: &mut Renderer, scene: &mut Scene, assets: &AssetServer) -> Vec<u8> {
    render_sized(renderer, scene, assets, W, H).await
}

async fn render_sized(
    renderer: &mut Renderer,
    scene: &mut Scene,
    assets: &AssetServer,
    w: u32,
    h: u32,
) -> Vec<u8> {
    let (mut camera, _) = canvas_camera(w, h);
    for frame_count in 0..3 {
        scene.update_matrix_world();
        renderer
            .begin_frame(
                scene,
                camera.extract_render_camera(),
                assets,
                FrameTime {
                    frame_count,
                    ..Default::default()
                },
            )
            .expect("camera frame")
            .render();
    }
    pixels(renderer, w, h).await
}

/// What a bilinear sample of the frame gives at the centre of canvas pixel
/// `(cx, cy)`, or `None` outside the quad or under an overlay layer.
fn expected(o: &FaceOverlay, rgba: &[u8], fw: u32, fh: u32, cx: u32, cy: u32) -> Option<[u8; 3]> {
    let q = o.display.quad();
    let (px, py) = (cx as f32 + 0.5, cy as f32 + 0.5);
    if o.topmost_at(px, py).is_some()
        || !q.contains(px - 1.0, py - 1.0)
        || !q.contains(px + 1.0, py + 1.0)
    {
        return None;
    }
    // Texel space, texel centres at integer + 0.5.
    let u = (px - q.x) / q.width * fw as f32 - 0.5;
    let v = (py - q.y) / q.height * fh as f32 - 0.5;
    let (x0, y0) = (u.floor().max(0.0), v.floor().max(0.0));
    let (tx, ty) = (u - x0, v - y0);
    let at = |x: f32, y: f32, c: usize| {
        let (x, y) = ((x as u32).min(fw - 1), (y as u32).min(fh - 1));
        f32::from(rgba[((y * fw + x) * 4) as usize + c])
    };
    let mut out = [0u8; 3];
    for (c, o) in out.iter_mut().enumerate() {
        let top = at(x0, y0, c) * (1.0 - tx) + at(x0 + 1.0, y0, c) * tx;
        let bottom = at(x0, y0 + 1.0, c) * (1.0 - tx) + at(x0 + 1.0, y0 + 1.0, c) * tx;
        *o = (top * (1.0 - ty) + bottom * ty).round() as u8;
    }
    Some(out)
}

/// Mean per-sample max-channel error of `rendered` against the frame, over
/// a 4-pixel canvas grid; also the number of samples.
fn frame_error(o: &FaceOverlay, rendered: &[u8], rgba: &[u8], fw: u32, fh: u32) -> (f32, usize) {
    let (mut sum, mut n) = (0u64, 0usize);
    for cy in (0..H).step_by(4) {
        for cx in (0..W).step_by(4) {
            if let Some(want) = expected(o, rgba, fw, fh, cx, cy) {
                sum += u64::from(common::browser::dist(pixel(rendered, W, cx, cy), want));
                n += 1;
            }
        }
    }
    (sum as f32 / n.max(1) as f32, n)
}

#[wasm_bindgen_test]
async fn camera_frames_update_the_display_texture_on_webgl2() {
    install_logger();
    let mut renderer = renderer(wgpu::Backends::GL, W, H)
        .await
        .expect("a WebGL2 adapter and device through an OffscreenCanvas");
    let before = errors();
    let mut camera = open().await;
    let (fw, fh) = camera.size();

    // Frame A on screen.
    next(&mut camera).await;
    let a = camera.display_rgba().to_vec();
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let mut display = FrameDisplay::new(&assets, fw, fh, a.clone()).expect("display texture");
    let overlay = no_face_overlay(fw, fh);
    let _spawned = OverlayScene::spawn(&mut scene, &assets, &overlay, Some(display.texture()));
    let shown_a = render(&mut renderer, &mut scene, &assets).await;
    let (err_a, n) = frame_error(&overlay, &shown_a, &a, fw, fh);
    console_log!("frame A: mean error {err_a:.2} over {n} samples");
    assert!(n > 1_000, "too few frame samples ({n})");
    assert!(
        err_a <= 6.0,
        "frame A is not what is shown (mean error {err_a:.2})"
    );

    // A later frame that differs visibly from A, written into the same
    // texture: the screen must follow it.
    let mut b = Vec::new();
    for _ in 0..100 {
        next(&mut camera).await;
        let candidate = camera.display_rgba();
        let changed = a
            .as_chunks::<4>()
            .0
            .iter()
            .zip(candidate.as_chunks::<4>().0)
            .filter(|(p, q)| p[..3].iter().zip(&q[..3]).any(|(x, y)| x.abs_diff(*y) > 40))
            .count();
        if changed > 2_000 {
            b = candidate.to_vec();
            console_log!("frame B differs from A in {changed} pixels");
            break;
        }
    }
    assert!(!b.is_empty(), "the camera image never changed");
    assert_eq!(display.show(&assets, fw, fh, &b), Ok(FrameUpdate::InPlace));
    let shown_b = render(&mut renderer, &mut scene, &assets).await;
    let (err_b, _) = frame_error(&overlay, &shown_b, &b, fw, fh);
    let (stale, _) = frame_error(&overlay, &shown_b, &a, fw, fh);
    console_log!("frame B: mean error {err_b:.2}; against the stale frame A {stale:.2}");
    assert!(
        err_b <= 6.0,
        "frame B is not what is shown (mean error {err_b:.2})"
    );
    assert!(stale > err_b, "the screen still shows frame A");

    camera.stop();
    let errors = errors() - before;
    assert_eq!(errors, 0, "camera witness logged {errors} device errors");
}

/// The landmarker in VIDEO mode on live camera frames: the detector runs on
/// the first frame, later frames are tracked from the previous landmarks,
/// and the last frame's overlay is rendered over that same frame. Feed the
/// camera a face video with `--use-file-for-fake-video-capture=<face.y4m>`.
#[cfg(feature = "witness-e2e")]
mod e2e {
    use base64::Engine as _;
    use myth_face_landmarker::oracle::{DecodedModels, ModelSet};
    use myth_face_landmarker::{FaceLandmarker, FaceLandmarkerConfig, RoiSource, RunningMode};
    use myth_face_overlay::TrackingState;
    use web_time::Instant;

    use super::*;

    // Embedded for this ignored test only, from MYTH_FACE_MODELS at compile
    // time. Never committed: the models' licence is unresolved.
    macro_rules! model {
        ($file:literal) => {
            include_bytes!(concat!(
                env!(
                    "MYTH_FACE_MODELS",
                    "feature witness-e2e embeds the models: set MYTH_FACE_MODELS=<dir> at compile time"
                ),
                "/",
                $file
            ))
        };
    }
    const DETECTOR: &[u8] = model!("face_detector.tflite");
    const LANDMARKS: &[u8] = model!("face_landmarks_detector.tflite");
    const BLENDSHAPES: &[u8] = model!("face_blendshapes.tflite");

    const EW: u32 = 1600;
    const EH: u32 = 900;
    const FRAMES: usize = 4;

    #[wasm_bindgen_test]
    #[ignore = "needs MYTH_FACE_MODELS at compile time (feature witness-e2e) and a face video as the fake camera"]
    async fn camera_video_mode_witness() {
        install_logger();
        let mut config = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
        config.options.running_mode = RunningMode::Video;
        config.options.output_face_blendshapes = true;
        let set = ModelSet {
            detector: DETECTOR.to_vec(),
            landmarks: LANDMARKS.to_vec(),
            blendshapes: Some(BLENDSHAPES.to_vec()),
        };
        let models = DecodedModels::decode(&config, &set).expect("pinned models");
        let channels = BlendshapeChannels::from_config(&config.blendshapes);
        let mut landmarker = FaceLandmarker::prepare(config, &models).expect("prepare");

        let mut camera = open().await;
        let (fw, fh) = camera.size();
        console_log!("E2E camera '{}' at {fw}x{fh}", camera.label());

        let mut results = Vec::new();
        for i in 0..FRAMES {
            let f = next(&mut camera).await;
            let t = f.timestamp.expect("stream timestamp");
            let wall = Instant::now();
            let r = landmarker
                .detect_for_video(&f.frame.as_frame(), t)
                .expect("detect_for_video");
            let wall_ns = wall.elapsed().as_nanos();
            let face = r.faces.first();
            console_log!(
                "E2E frame {i}: t {} ns, detector ran {}, faces {}, roi source {:?}, presence {:?}, wall {wall_ns} ns, {}",
                t.ns(),
                r.detector_ran,
                r.faces.len(),
                face.map(|f| f.roi_source),
                face.map(|f| f.presence),
                r.timings
            );
            results.push(r);
        }
        assert!(results[0].detector_ran, "frame 0 runs the detector");
        assert_eq!(results[0].faces.len(), 1, "frame 0 finds the face");
        assert_eq!(results[0].faces[0].roi_source, RoiSource::Detection);
        for (i, r) in results.iter().enumerate().skip(1) {
            assert_eq!(r.faces.len(), 1, "frame {i} keeps the face");
            assert!(!r.detector_ran, "frame {i} is tracked, not re-detected");
            assert_eq!(r.faces[0].roi_source, RoiSource::Tracking, "frame {i}");
            assert!(r.timestamp > results[i - 1].timestamp);
        }

        // The last result over the very frame it was computed on.
        let last = results.last().unwrap();
        let overlay = OverlayBuilder::new(OverlayLayout::split(EW, EH, 0.4), channels)
            .mirrored(true)
            .build(last);
        assert_eq!(overlay.status.state, TrackingState::Valid);
        assert_eq!(overlay.status.lane_label, "ORACLE");
        assert!(!overlay.status.production);
        let assets = AssetServer::new();
        let mut scene = Scene::new();
        let display = FrameDisplay::new(&assets, fw, fh, camera.display_rgba().to_vec())
            .expect("display texture");
        let _spawned = OverlayScene::spawn(&mut scene, &assets, &overlay, Some(display.texture()));
        camera.stop();
        let mut renderer = renderer(wgpu::Backends::GL, EW, EH)
            .await
            .expect("a WebGL2 adapter");
        let rgba = render_sized(&mut renderer, &mut scene, &assets, EW, EH).await;

        let img = image::RgbaImage::from_raw(EW, EH, rgba).expect("rgba size");
        let mut png = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .expect("png");
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let chunks: Vec<&str> = b64
            .as_bytes()
            .chunks(16_384)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        console_log!("WITNESS_PNG_BEGIN {} {}", chunks.len(), png.len());
        for (i, c) in chunks.iter().enumerate() {
            console_log!("WITNESS_PNG {i} {c}");
        }
        console_log!("WITNESS_PNG_END");
    }
}
