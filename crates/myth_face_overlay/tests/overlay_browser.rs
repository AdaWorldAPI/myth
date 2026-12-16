//! The witness overlay rendered in a browser: WebGL2 (the downlevel tier,
//! GL backend forced) and, where the browser offers it, WebGPU.
//!
//! A scripted result is drawn over a synthetic checker frame; for every
//! overlay layer the test picks a pixel the CPU hit test says that layer
//! covers completely (front-most), reads the rendered frame back and checks
//! the pixel carries the layer's colour.
//!
//! The ignored end-to-end witness (feature `witness-e2e`) runs the real
//! landmarker on the oracle lane over an embedded face image and writes the
//! rendered witness as a base64 PNG into the console log:
//!
//! ```text
//! MYTH_FACE_MODELS=<dir with the three .tflite files> MYTH_FACE_E2E_IMAGE=<P6 PPM> \
//!   cargo test --release -p myth_face_overlay --features witness-e2e \
//!   --target wasm32-unknown-unknown --test overlay_browser --no-run
//! ```
#![cfg(target_arch = "wasm32")]
// Short names mirror pixel notation (x, y, w, h, o); the renderer futures are
// large by nature and awaited once per test.
#![allow(clippy::many_single_char_names, clippy::large_futures)]

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};

use myth_assets::AssetServer;
use myth_face_landmarker::config::BlendshapesConfig;
use myth_face_overlay::{
    BlendshapeChannels, FaceOverlay, LayerKind, OverlayBuilder, OverlayLayout, OverlayScene,
    OverlayStyle, canvas_camera, frame_texture,
};
use myth_render::renderer::FrameTime;
use myth_render::{
    GpuDrivenMode, RenderPath, RenderTier, Renderer, RendererInitConfig, RendererSettings,
};
use myth_scene::Scene;
use wasm_bindgen_test::{console_log, wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

/// Readback rows must be 256-byte aligned: widths are multiples of 64.
const W: u32 = 640;
const H: u32 = 384;

struct CountingLogger;

static ERRORS: AtomicUsize = AtomicUsize::new(0);

impl log::Log for CountingLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        if record.level() == log::Level::Error {
            ERRORS.fetch_add(1, Ordering::Relaxed);
        }
        console_log!(
            "[{}] {}: {}",
            record.level(),
            record.target(),
            record.args()
        );
    }

    fn flush(&self) {}
}

fn install_logger() {
    static LOGGER: CountingLogger = CountingLogger;
    if log::set_logger(&LOGGER).is_ok() {
        log::set_max_level(log::LevelFilter::Warn);
    }
}

async fn renderer(backends: wgpu::Backends, w: u32, h: u32) -> Option<Renderer> {
    let mut renderer = Renderer::new(
        RendererInitConfig {
            backends: Some(backends),
            ..Default::default()
        },
        RendererSettings {
            path: RenderPath::BasicForward,
            gpu_driven: GpuDrivenMode::Auto,
            ..Default::default()
        },
    );
    match renderer.init_headless(w, h, None).await {
        Ok(()) => Some(renderer),
        Err(error) => {
            console_log!("no {backends:?} renderer: {error}");
            None
        }
    }
}

/// Yields to the browser's task queue for `ms` milliseconds.
async fn sleep_ms(ms: i32) {
    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        web_sys::window()
            .expect("tests run in a browser window")
            .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms)
            .expect("setTimeout");
    });
    wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .expect("timer promise");
}

async fn pixels(renderer: &Renderer, w: u32, h: u32) -> Vec<u8> {
    let device = renderer.device().unwrap();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("witness readback"),
        size: u64::from(w * h * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        renderer.headless_texture().unwrap().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue().unwrap().submit([encoder.finish()]);
    let (tx, rx) = flume::bounded(1);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |status| {
            tx.send(status).unwrap();
        });
    // On WebGL the map callback fires only from `Device::poll`, and GL fences
    // only advance between browser tasks.
    let mut waited = 0;
    let status = loop {
        device.poll(wgpu::PollType::Poll).expect("device poll");
        if let Ok(status) = rx.try_recv() {
            break status;
        }
        assert!(waited < 60_000, "readback did not map within 60 s");
        sleep_ms(10).await;
        waited += 10;
    };
    status.expect("readback map");
    let rgba = buffer
        .slice(..)
        .get_mapped_range()
        .expect("readback range")
        .to_vec();
    buffer.unmap();
    rgba
}

/// A 640 × 480 checker of two dark colours (40-pixel squares).
const CHECK_A: [u8; 3] = [20, 30, 70];
const CHECK_B: [u8; 3] = [70, 70, 70];
const CHECK: usize = 40;

fn checker(w: usize, h: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let c = if (x / CHECK + y / CHECK).is_multiple_of(2) {
                CHECK_A
            } else {
                CHECK_B
            };
            v.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }
    v
}

/// Render `overlay` over the frame texture made from `rgba` (`fw × fh`).
async fn render(
    renderer: &mut Renderer,
    overlay: &FaceOverlay,
    fw: usize,
    fh: usize,
    rgba: Vec<u8>,
) -> Vec<u8> {
    let (w, h) = (
        overlay.layout.canvas_width as u32,
        overlay.layout.canvas_height as u32,
    );
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let tex = frame_texture(&assets, fw as u32, fh as u32, rgba);
    let spawned = OverlayScene::spawn(&mut scene, &assets, overlay, Some(tex));
    assert_ne!(spawned.nodes().len(), 0);
    let (mut camera, _) = canvas_camera(w, h);
    for frame_count in 0..3 {
        scene.update_matrix_world();
        renderer
            .begin_frame(
                &mut scene,
                camera.extract_render_camera(),
                &assets,
                FrameTime {
                    frame_count,
                    ..Default::default()
                },
            )
            .expect("witness frame")
            .render();
    }
    pixels(renderer, w, h).await
}

fn pixel(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] {
    let i = ((y * w + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2]]
}

/// Linear → sRGB transfer, as an sRGB render target encodes unlit colours.
fn srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

fn dist(a: [u8; 3], b: [u8; 3]) -> u32 {
    a.iter()
        .zip(&b)
        .map(|(&p, &q)| u32::from(p.abs_diff(q)))
        .max()
        .unwrap_or(0)
}

/// The first pixel (quad by quad, row-major inside each quad's bounds) whose
/// whole area the CPU hit test assigns to `kind` as the front-most layer.
fn probe(o: &FaceOverlay, kind: LayerKind) -> Option<(u32, u32)> {
    let (w, h) = (o.layout.canvas_width, o.layout.canvas_height);
    let offsets = [-0.45f32, 0.0, 0.45];
    for q in &o.layer(kind).quads {
        let lo = |i: usize, max: f32| q.iter().map(|p| p[i]).fold(max, f32::min).floor().max(0.0);
        let hi = |i: usize, max: f32| q.iter().map(|p| p[i]).fold(0.0, f32::max).ceil().min(max);
        let (x0, x1, y0, y1) = (lo(0, w), hi(0, w), lo(1, h), hi(1, h));
        for y in y0 as u32..y1 as u32 {
            for x in x0 as u32..x1 as u32 {
                let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
                if offsets.iter().all(|&dy| {
                    offsets
                        .iter()
                        .all(|&dx| o.topmost_at(cx + dx, cy + dy) == Some(kind))
                }) {
                    return Some((x, y));
                }
            }
        }
    }
    None
}

/// Every non-empty layer shows its colour at a pixel it alone covers; the
/// frame shows through where nothing is drawn. Returns how many layers were
/// checked.
fn assert_overlay(label: &str, o: &FaceOverlay, rgba: &[u8], frame_check: bool) -> usize {
    let style = OverlayStyle::default();
    let w = o.layout.canvas_width as u32;
    let mut checked = 0;
    for kind in LayerKind::ALL {
        if o.layer(kind).quads.is_empty() {
            continue;
        }
        let (x, y) = probe(o, kind).unwrap_or_else(|| panic!("{label}: no probe for {kind:?}"));
        let got = pixel(rgba, w, x, y);
        let c = style.color(kind);
        let want = [srgb(c[0]), srgb(c[1]), srgb(c[2])];
        console_log!("{label} {kind:?} at ({x}, {y}): got {got:?}, want {want:?}");
        assert!(
            dist(got, want) <= 24,
            "{label}: {kind:?} at ({x}, {y}) is {got:?}, expected {want:?}"
        );
        checked += 1;
    }
    if frame_check {
        // The centre of the frame's first checker square (frame pixel
        // (20, 20)) shows the frame: nothing is drawn there.
        let p = o.display.map(20.0, 20.0);
        assert_eq!(o.topmost_at(p[0], p[1]), None);
        let got = pixel(rgba, w, p[0] as u32, p[1] as u32);
        console_log!("{label} frame at {p:?}: got {got:?}, want {CHECK_A:?}");
        assert!(dist(got, CHECK_A) <= 12, "{label}: frame shows {got:?}");
    }
    checked
}

fn scripted_overlay() -> FaceOverlay {
    OverlayBuilder::new(
        OverlayLayout::split(W, H, 0.4),
        BlendshapeChannels::from_config(&BlendshapesConfig::float16_v1()),
    )
    .build(&common::detected())
}

async fn render_scripted(renderer: &mut Renderer, label: &str) {
    let o = scripted_overlay();
    let rgba = render(
        renderer,
        &o,
        common::FRAME_W,
        common::FRAME_H,
        checker(common::FRAME_W, common::FRAME_H),
    )
    .await;
    let checked = assert_overlay(label, &o, &rgba, true);
    // Panel, tracks, ROI, box, contours, mesh, iris rings and points, bars,
    // presence, text, state, lane: every layer but the alert.
    assert_eq!(checked, LayerKind::ALL.len() - 1, "{label}");
}

#[wasm_bindgen_test]
async fn webgl2_renders_the_witness_overlay() {
    install_logger();
    let mut renderer = renderer(wgpu::Backends::GL, W, H)
        .await
        .expect("a WebGL2 adapter and device through an OffscreenCanvas");
    assert_eq!(renderer.render_tier(), Some(RenderTier::Downlevel));
    let caps = renderer.render_tier_capabilities().unwrap().clone();
    assert!(!caps.supports_storage_buffers() && !caps.supports_compute());
    let before = ERRORS.load(Ordering::Relaxed);
    render_scripted(&mut renderer, "WebGL2").await;
    let errors = ERRORS.load(Ordering::Relaxed) - before;
    assert_eq!(errors, 0, "WebGL2 witness logged {errors} device errors");
}

/// The same overlay on the full tier, where the browser offers WebGPU.
#[wasm_bindgen_test]
async fn webgpu_renders_the_witness_overlay() {
    install_logger();
    let Some(mut renderer) = renderer(wgpu::Backends::BROWSER_WEBGPU, W, H).await else {
        console_log!("WebGPU witness skipped: no WebGPU adapter in this browser");
        return;
    };
    assert_eq!(renderer.render_tier(), Some(RenderTier::Full));
    let before = ERRORS.load(Ordering::Relaxed);
    render_scripted(&mut renderer, "WebGPU").await;
    let errors = ERRORS.load(Ordering::Relaxed) - before;
    assert_eq!(errors, 0, "WebGPU witness logged {errors} device errors");
}

/// The lost state renders its alert line on the downlevel tier.
#[wasm_bindgen_test]
async fn webgl2_renders_the_lost_state() {
    install_logger();
    let mut renderer = renderer(wgpu::Backends::GL, W, H)
        .await
        .expect("a WebGL2 adapter");
    let o = OverlayBuilder::new(
        OverlayLayout::split(W, H, 0.4),
        BlendshapeChannels::from_config(&BlendshapesConfig::float16_v1()),
    )
    .build(&common::lost());
    assert_ne!(o.layer(LayerKind::StateAlert).quads.len(), 0);
    let rgba = render(
        &mut renderer,
        &o,
        common::FRAME_W,
        common::FRAME_H,
        checker(common::FRAME_W, common::FRAME_H),
    )
    .await;
    assert_overlay("WebGL2 lost", &o, &rgba, true);
}

#[cfg(feature = "witness-e2e")]
mod e2e {
    use base64::Engine as _;
    use myth_face_landmarker::oracle::{DecodedModels, ModelSet};
    use myth_face_landmarker::{ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig};
    use myth_face_overlay::{StillImage, TrackingState};
    use web_time::Instant;

    use super::*;

    // Embedded for this ignored test only, from paths given at compile time.
    // Never committed: the models' licence is unresolved and the image is a
    // real face.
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
    const IMAGE: &[u8] = include_bytes!(env!(
        "MYTH_FACE_E2E_IMAGE",
        "feature witness-e2e embeds the image: set MYTH_FACE_E2E_IMAGE=<P6 PPM> at compile time"
    ));

    const EW: u32 = 1600;
    const EH: u32 = 900;

    fn ns(t: Instant) -> u128 {
        t.elapsed().as_nanos()
    }

    #[wasm_bindgen_test]
    #[ignore = "needs MYTH_FACE_MODELS and MYTH_FACE_E2E_IMAGE at compile time (feature witness-e2e)"]
    async fn end_to_end_oracle_witness() {
        install_logger();
        let image = StillImage::from_ppm(IMAGE).expect("P6 image");
        let mut config = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
        config.options.output_face_blendshapes = true;
        let set = ModelSet {
            detector: DETECTOR.to_vec(),
            landmarks: LANDMARKS.to_vec(),
            blendshapes: Some(BLENDSHAPES.to_vec()),
        };
        let t = Instant::now();
        let models = DecodedModels::decode(&config, &set).expect("pinned models");
        let channels = BlendshapeChannels::from_config(&config.blendshapes);
        let mut landmarker = FaceLandmarker::prepare(config, &models).expect("prepare");
        let prepare_ns = ns(t);

        let t = Instant::now();
        let result = landmarker.detect(&image.as_frame()).expect("detect");
        let detect_ns = ns(t);
        assert_eq!(result.policy(), ExecutionPolicy::Oracle);
        assert_eq!(result.faces.len(), 1, "one face");

        let t = Instant::now();
        let builder = OverlayBuilder::new(OverlayLayout::split(EW, EH, 0.4), channels);
        let builder_ns = ns(t);
        let t = Instant::now();
        let overlay = builder.build(&result);
        let build_ns = ns(t);
        assert_eq!(overlay.status.state, TrackingState::Valid);
        assert_eq!(overlay.status.lane_label, "ORACLE");
        assert!(!overlay.status.production);
        assert_eq!(overlay.faces[0].mesh_points.len(), 468);
        assert_eq!(overlay.faces[0].iris_points.len(), 10);
        assert_eq!(overlay.blendshapes.len(), 52);

        let mut renderer = renderer(wgpu::Backends::GL, EW, EH)
            .await
            .expect("a WebGL2 adapter");
        let t = Instant::now();
        let rgba = render(
            &mut renderer,
            &overlay,
            image.width(),
            image.height(),
            image.to_rgba(),
        )
        .await;
        let render_ns = ns(t);
        let checked = assert_overlay("E2E WebGL2", &overlay, &rgba, false);

        let tm = result.timings;
        let face = &result.faces[0];
        console_log!(
            "E2E image {}x{}; presence {:.5}; roi source {:?}; detector ran {}",
            image.width(),
            image.height(),
            face.presence,
            face.roi_source,
            result.detector_ran
        );
        console_log!(
            "E2E timings [{}]: preprocess {} ns, detection {} ns, landmarks {} ns, blendshapes {} ns, total {} ns",
            tm.policy.label(),
            tm.preprocess_ns,
            tm.detection_ns,
            tm.landmarks_ns,
            tm.blendshapes_ns,
            tm.total_ns
        );
        console_log!(
            "E2E wall: prepare {prepare_ns} ns, detect {detect_ns} ns, overlay builder (cold) {builder_ns} ns, overlay build {build_ns} ns, render+readback {render_ns} ns; {checked} layers pixel-checked"
        );

        // PNG out through the console (the harness logs it).
        let t = Instant::now();
        let img = image::RgbaImage::from_raw(EW, EH, rgba).expect("rgba size");
        let mut png = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .expect("png");
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        console_log!("E2E png encode {} ns, {} bytes", ns(t), png.len());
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
