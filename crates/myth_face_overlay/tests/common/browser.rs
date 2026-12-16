//! Browser test helpers shared by `overlay_browser` and `camera_browser`:
//! a headless renderer per backend, frame readback (polled, as WebGL needs),
//! and a logger that counts device errors.

use std::sync::atomic::{AtomicUsize, Ordering};

use myth_render::{GpuDrivenMode, RenderPath, Renderer, RendererInitConfig, RendererSettings};
use wasm_bindgen_test::console_log;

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

pub fn install_logger() {
    static LOGGER: CountingLogger = CountingLogger;
    if log::set_logger(&LOGGER).is_ok() {
        log::set_max_level(log::LevelFilter::Warn);
    }
}

/// Error-level log records so far.
pub fn errors() -> usize {
    ERRORS.load(Ordering::Relaxed)
}

pub async fn renderer(backends: wgpu::Backends, w: u32, h: u32) -> Option<Renderer> {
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
pub async fn sleep_ms(ms: i32) {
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

/// The rendered frame as RGBA8 rows (`w` must keep rows 256-byte aligned).
pub async fn pixels(renderer: &Renderer, w: u32, h: u32) -> Vec<u8> {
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

pub fn pixel(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] {
    let i = ((y * w + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2]]
}

/// Largest per-channel difference.
pub fn dist(a: [u8; 3], b: [u8; 3]) -> u32 {
    a.iter()
        .zip(&b)
        .map(|(&p, &q)| u32::from(p.abs_diff(q)))
        .max()
        .unwrap_or(0)
}
