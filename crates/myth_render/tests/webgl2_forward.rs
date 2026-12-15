//! WebGL2 downlevel tier: a real forward render through wgpu's GL backend.
//!
//! Run in a browser that offers WebGL2 (for example headless Chromium, which
//! uses SwiftShader and has no WebGPU). The GL backend is forced, so the test
//! exercises the downlevel layouts and shaders even where WebGPU exists.
#![cfg(target_arch = "wasm32")]

use std::sync::atomic::{AtomicUsize, Ordering};

use glam::{Affine3A, Vec3, Vec4};
use myth_assets::{AssetServer, SceneExt};
use myth_render::renderer::FrameTime;
use myth_render::{
    DOWNLEVEL_MAX_LOCAL_LIGHTS, GpuDrivenMode, RenderPath, RenderTier, Renderer,
    RendererInitConfig, RendererSettings,
};
use myth_resources::AntiAliasingMode;
use myth_resources::material::{PhysicalMaterial, UnlitMaterial};
use myth_scene::{Camera, Light, Scene};
use wasm_bindgen_test::{console_log, wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

const SIZE: u32 = 64;

/// Forwards records to the browser console and counts errors. myth reports
/// every uncaptured device error (validation, out-of-memory) at error level.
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

async fn renderer(backends: wgpu::Backends, path: RenderPath) -> Option<Renderer> {
    let mut renderer = Renderer::new(
        RendererInitConfig {
            backends: Some(backends),
            ..Default::default()
        },
        RendererSettings {
            path,
            gpu_driven: GpuDrivenMode::Auto,
            ..Default::default()
        },
    );
    match renderer.init_headless(SIZE, SIZE, None).await {
        Ok(()) => Some(renderer),
        Err(error) => {
            console_log!("no {backends:?} renderer: {error}");
            None
        }
    }
}

async fn pixels(renderer: &Renderer) -> Vec<u8> {
    let device = renderer.device().unwrap();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("WebGL2 forward readback"),
        size: u64::from(SIZE * SIZE * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        renderer.headless_texture().unwrap().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 4),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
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
    // On WebGL, wgpu-core runs inside the page: the map callback fires only
    // from `Device::poll`, and GL fences only advance between browser tasks.
    let mut waited_ms = 0;
    let status = loop {
        device
            .poll(wgpu::PollType::Poll)
            .expect("WebGL2 device poll");
        if let Ok(status) = rx.try_recv() {
            break status;
        }
        assert!(
            waited_ms < 60_000,
            "WebGL2 readback did not map within 60 s"
        );
        sleep_ms(10).await;
        waited_ms += 10;
    };
    status.expect("WebGL2 readback map");
    let rgba = buffer
        .slice(..)
        .get_mapped_range()
        .expect("WebGL2 forward readback buffer")
        .to_vec();
    buffer.unmap();
    rgba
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

fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * SIZE + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

fn luma(p: [u8; 4]) -> u32 {
    u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])
}

/// Three boxes left to right: unlit red, physical white facing a directional
/// light, physical white facing a point light. With `lit == false` both
/// lights have zero intensity, which gives the control image.
///
/// Both lights cast shadows: the directional one through the 2D shadow atlas,
/// the point one through cube shadows, which this tier skips and reports.
/// Extra weak point lights push the local-light count past the uniform cap.
async fn render_scene(renderer: &mut Renderer, lit: bool) -> Vec<u8> {
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let red = scene.spawn_box(
        0.8,
        0.8,
        0.8,
        UnlitMaterial::new(Vec4::new(1., 0., 0., 1.)),
        &assets,
    );
    scene.edit_node(red).set_position(-1.2, 0., 0.);
    let center = scene.spawn_box(0.8, 0.8, 0.8, PhysicalMaterial::new(Vec4::ONE), &assets);
    scene.edit_node(center).set_position(0., 0., 0.);
    let right = scene.spawn_box(0.8, 0.8, 0.8, PhysicalMaterial::new(Vec4::ONE), &assets);
    scene.edit_node(right).set_position(1.2, 0., 0.);

    let gain = if lit { 1.0 } else { 0.0 };
    let mut sun = Light::new_directional(Vec3::ONE, 3.0 * gain);
    sun.cast_shadows = true;
    let sun = scene.add_light(sun);
    scene
        .edit_node(sun)
        .set_position(0., 0., 5.)
        .look_at(Vec3::new(0., 0., 0.));

    let mut lamp = Light::new_point(Vec3::ONE, 20.0 * gain, 4.0);
    lamp.cast_shadows = true;
    let lamp = scene.add_light(lamp);
    scene.edit_node(lamp).set_position(1.2, 0., 1.2);

    // More local lights than the downlevel uniform array holds. They are far
    // behind the camera and weak, so dropping the extra ones changes nothing
    // visible; the frame must still render without validation errors.
    for i in 0..(DOWNLEVEL_MAX_LOCAL_LIGHTS + 8) {
        let extra = scene.add_light(Light::new_point(Vec3::ONE, 0.001 * gain, 0.5));
        scene
            .edit_node(extra)
            .set_position(i as f32 * 0.1, 50., 50.);
    }

    let mut camera = Camera::new_perspective(45., 1., 0.1);
    camera.set_viewport_size(SIZE as f32, SIZE as f32);
    camera.set_aa_mode(AntiAliasingMode::None);
    camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0., 0., 5.)));

    for frame_count in 0..2 {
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
            .expect("WebGL2 frame")
            .render();
    }
    pixels(renderer).await
}

#[wasm_bindgen_test]
async fn webgl2_tier_renders_a_lit_forward_frame_and_reports_its_limits() {
    install_logger();
    // Asking for HighFidelity checks that the tier downgrades it.
    let mut renderer = renderer(wgpu::Backends::GL, RenderPath::HighFidelity)
        .await
        .expect("a WebGL2 adapter and device through an OffscreenCanvas");

    let caps = renderer
        .render_tier_capabilities()
        .expect("capabilities after init")
        .clone();
    console_log!("WebGL2 tier capabilities: {caps:?}");
    assert_eq!(renderer.render_tier(), Some(RenderTier::Downlevel));
    assert_eq!(
        renderer.effective_render_path(),
        Some(RenderPath::BasicForward)
    );
    assert!(!caps.supports_compute());
    assert!(!caps.supports_storage_buffers());
    assert!(!caps.supports_point_light_shadows());
    assert!(!caps.supports_rect_area_lights());
    assert!(!caps.supports_image_based_lighting());
    assert!(!caps.supports_clustered_lighting());
    assert!(!caps.supports_gpu_driven_rendering());
    assert!(!renderer.supports_gpu_skinning());
    assert!(!renderer.supports_gpu_morph_targets());
    assert_eq!(caps.max_local_lights(), Some(DOWNLEVEL_MAX_LOCAL_LIGHTS));

    let dark = render_scene(&mut renderer, false).await;
    let lit = render_scene(&mut renderer, true).await;
    assert_lit("WebGL2", &dark, &lit);

    let errors = ERRORS.load(Ordering::Relaxed);
    assert_eq!(errors, 0, "WebGL2 rendering logged {errors} device errors");
}

/// The unlit box is red in both images, and each physical box gets brighter
/// when its light is on.
fn assert_lit(label: &str, dark: &[u8], lit: &[u8]) {
    let row = SIZE / 2;
    let (left, middle, right) = (13, SIZE / 2, 51);
    for (name, x) in [("left", left), ("middle", middle), ("right", right)] {
        console_log!(
            "{label} {name} box: dark {:?}, lit {:?}",
            pixel(dark, x, row),
            pixel(lit, x, row)
        );
    }
    for image in [dark, lit] {
        let [r, g, b, _] = pixel(image, left, row);
        assert!(
            r > 200 && g < 40 && b < 40,
            "{label}: unlit box must be red"
        );
    }
    for x in [middle, right] {
        let (d, l) = (luma(pixel(dark, x, row)), luma(pixel(lit, x, row)));
        assert!(
            l > d + 60,
            "{label}: physical box at x={x} must be lit: dark {d}, lit {l}"
        );
    }
}

/// More directional lights (all shadowed) than the downlevel cap of 8, more
/// visible local lights than the cap of 32 and a shadowed rect-area light.
/// Each kind is capped independently: the strong point light in front of
/// the box stays among the kept local lights, so the box is lit, every frame
/// renders and nothing is logged at error level.
#[wasm_bindgen_test]
async fn webgl2_tier_caps_crowded_light_lists_per_kind() {
    install_logger();
    let mut renderer = renderer(wgpu::Backends::GL, RenderPath::BasicForward)
        .await
        .expect("a WebGL2 adapter and device through an OffscreenCanvas");
    let errors_before = ERRORS.load(Ordering::Relaxed);

    let assets = AssetServer::new();
    let mut scene = Scene::new();
    let target = scene.spawn_box(0.8, 0.8, 0.8, PhysicalMaterial::new(Vec4::ONE), &assets);
    scene.edit_node(target).set_position(0., 0., 0.);

    // Twelve weak shadowed suns: four more than the downlevel cap.
    for i in 0..12 {
        let mut sun = Light::new_directional(Vec3::ONE, 0.01);
        sun.cast_shadows = true;
        let sun = scene.add_light(sun);
        scene
            .edit_node(sun)
            .set_position(i as f32 - 6.0, 4., 5.)
            .look_at(Vec3::ZERO);
    }
    // One strong point light right in front of the box, then 40 weak
    // visible point lights in front of the camera: eight past the cap.
    let mut lamp = Light::new_point(Vec3::ONE, 40.0, 4.0);
    lamp.cast_shadows = true;
    let lamp = scene.add_light(lamp);
    scene.edit_node(lamp).set_position(0., 0., 1.2);
    for i in 0..(DOWNLEVEL_MAX_LOCAL_LIGHTS + 8) {
        let extra = scene.add_light(Light::new_point(Vec3::ONE, 0.001, 0.5));
        scene
            .edit_node(extra)
            .set_position(-1.5 + i as f32 * 0.075, 1.0, 1.0);
    }
    // Rect-area lights are not rendered on this tier and take no local slot.
    let mut panel = Light::new_rect_area(Vec3::ONE, 5.0, 1.0, 1.0, 4.0);
    panel.cast_shadows = true;
    let panel = scene.add_light(panel);
    scene
        .edit_node(panel)
        .set_position(0., 1.5, 1.5)
        .look_at(Vec3::ZERO);

    let mut camera = Camera::new_perspective(45., 1., 0.1);
    camera.set_viewport_size(SIZE as f32, SIZE as f32);
    camera.set_aa_mode(AntiAliasingMode::None);
    camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0., 0., 5.)));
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
            .expect("WebGL2 crowded-light frame")
            .render();
    }
    let image = pixels(&renderer).await;
    let center = pixel(&image, SIZE / 2, SIZE / 2);
    console_log!("WebGL2 crowded lights: box {center:?}");
    assert!(
        luma(center) > 200,
        "the nearest strong point light must stay within the local cap: {center:?}"
    );
    let errors = ERRORS.load(Ordering::Relaxed) - errors_before;
    assert_eq!(
        errors, 0,
        "crowded light lists logged {errors} device errors"
    );
}

/// The same scene on the full tier (browser WebGPU, also BasicForward), so a
/// WebGL2 failure can be told apart from a wrong scene. Skipped where the
/// browser offers no WebGPU adapter.
#[wasm_bindgen_test]
async fn webgpu_control_lights_the_same_scene() {
    install_logger();
    let Some(mut renderer) =
        renderer(wgpu::Backends::BROWSER_WEBGPU, RenderPath::BasicForward).await
    else {
        console_log!("WebGPU control skipped: no WebGPU adapter in this browser");
        return;
    };
    assert_eq!(renderer.render_tier(), Some(RenderTier::Full));
    let dark = render_scene(&mut renderer, false).await;
    let lit = render_scene(&mut renderer, true).await;
    assert_lit("WebGPU", &dark, &lit);
}
