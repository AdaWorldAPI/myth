//! Live frames from the browser camera (wasm32 only).
//!
//! `getUserMedia` → a muted, inline `<video>` element → a 2D
//! `OffscreenCanvas` (`willReadFrequently`) → `getImageData`. Each new
//! frame comes out twice from the one readback:
//!
//! * as an [`OwnedRgbFrame`] with a strictly increasing [`Timestamp`]
//!   (`performance.now()`, made monotonic by [`StreamClock`]) for the
//!   landmarker's VIDEO / LIVE_STREAM modes, through [`FrameSource`];
//! * as the RGBA8 rows ([`BrowserCamera::display_rgba`]) for the display
//!   texture ([`FrameDisplay`](crate::scene::FrameDisplay)).
//!
//! # Why a CPU readback and not `copy_external_image_to_texture`
//!
//! The landmarker runs on the CPU (lance-graph-tflite), so the pixels have to
//! reach linear memory anyway. Uploading the same bytes as the display
//! texture keeps the overlay and the landmarks on the very same frame, and
//! works identically on WebGPU and the WebGL2 downlevel tier. A GPU-only
//! display path would save one upload but could show a newer frame than the
//! one the landmarks were computed on.
//!
//! # New frames
//!
//! A frame counts as new when the element's presented-frame count
//! (`getVideoPlaybackQuality().totalVideoFrames`) advanced; where the browser
//! reports 0 there, when `currentTime` advanced. Polling faster than the
//! camera's frame rate therefore yields `None`, not duplicates.
//!
//! # Requirements
//!
//! A secure context (`https://` or `http://localhost` / `127.0.0.1`), a user
//! who grants camera access, and a page that keeps the [`BrowserCamera`]
//! alive. Dropping it (or [`BrowserCamera::stop`]) stops every track, which
//! turns the camera indicator off.

use std::fmt;

use js_sys::{Object, Promise, Reflect};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    HtmlVideoElement, MediaStream, MediaStreamConstraints, MediaStreamTrack, MediaStreamTrackState,
    MediaTrackConstraints, OffscreenCanvas, OffscreenCanvasRenderingContext2d,
};

use myth_face_landmarker::OwnedRgbFrame;

use crate::frame_source::{FrameSource, SourceFrame, StreamClock, dom_time_to_ns, rgba_to_rgb};

/// Which camera to ask for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Facing {
    /// The front camera (`facingMode: "user"`), the usual face camera.
    #[default]
    User,
    /// The rear camera (`facingMode: "environment"`).
    Environment,
    /// Whatever the browser picks.
    Any,
}

/// What to request. Width and height are *ideal* values: the browser picks
/// the closest mode the camera has, and [`BrowserCamera::size`] reports the
/// one it chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CameraOptions {
    pub ideal_width: u32,
    pub ideal_height: u32,
    pub facing: Facing,
    /// How long [`BrowserCamera::open`] waits for the first decoded frame.
    pub start_timeout_ns: u64,
}

impl Default for CameraOptions {
    fn default() -> Self {
        Self {
            ideal_width: 640,
            ideal_height: 480,
            facing: Facing::User,
            start_timeout_ns: 10_000_000_000,
        }
    }
}

/// Why the camera could not be opened or read.
#[derive(Clone, PartialEq, Eq)]
pub enum CameraError {
    /// No `navigator.mediaDevices` (an insecure context or an old browser).
    Unavailable(String),
    /// The user or the page's permissions policy refused camera access
    /// (`NotAllowedError`).
    Denied(String),
    /// No camera matches (`NotFoundError`, `OverconstrainedError`).
    NotFound(String),
    /// The camera exists but could not start (`NotReadableError`, …), or no
    /// frame was decoded within the start timeout.
    Start(String),
    /// The canvas readback failed.
    Readback(String),
}

impl fmt::Debug for CameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(m) => write!(
                f,
                "camera API unavailable (needs a secure context: https or localhost): {m}"
            ),
            Self::Denied(m) => write!(f, "camera access denied: {m}"),
            Self::NotFound(m) => write!(f, "no matching camera: {m}"),
            Self::Start(m) => write!(f, "camera did not start: {m}"),
            Self::Readback(m) => write!(f, "frame readback failed: {m}"),
        }
    }
}

impl fmt::Display for CameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for CameraError {}

/// `DOMException.name` and message of a rejected promise.
fn describe(e: &JsValue) -> (String, String) {
    let field = |k: &str| {
        Reflect::get(e, &JsValue::from_str(k))
            .ok()
            .and_then(|v| v.as_string())
            .unwrap_or_default()
    };
    let (name, message) = (field("name"), field("message"));
    if name.is_empty() && message.is_empty() {
        (String::new(), format!("{e:?}"))
    } else {
        (name, message)
    }
}

fn classify(e: &JsValue) -> CameraError {
    let (name, message) = describe(e);
    let m = format!("{name}: {message}");
    match name.as_str() {
        "NotAllowedError" | "SecurityError" => CameraError::Denied(m),
        "NotFoundError" | "OverconstrainedError" => CameraError::NotFound(m),
        _ => CameraError::Start(m),
    }
}

fn readback(e: &JsValue) -> CameraError {
    let (name, message) = describe(e);
    CameraError::Readback(format!("{name}: {message}"))
}

/// Yield to the browser's task queue for `ms` milliseconds.
async fn sleep_ms(ms: i32) {
    let promise = Promise::new(&mut |resolve, _reject| {
        if let Some(w) = web_sys::window() {
            let _ = w.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms);
        }
    });
    let _ = JsFuture::from(promise).await;
}

fn now_ns() -> u64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map_or(0, |p| dom_time_to_ns(p.now()))
}

/// `HTMLMediaElement.HAVE_CURRENT_DATA`: a frame is decoded.
const HAVE_CURRENT_DATA: u16 = 2;

/// A live browser camera. See the [module docs](self).
pub struct BrowserCamera {
    stream: MediaStream,
    video: HtmlVideoElement,
    canvas: OffscreenCanvas,
    ctx: OffscreenCanvasRenderingContext2d,
    width: u32,
    height: u32,
    clock: StreamClock,
    /// Presented-frame count and media time of the last frame read.
    last_frame: Option<(u32, f64)>,
    /// Source presentations coalesced into the last read. Normally one; a
    /// busy consumer can observe a larger delta through `totalVideoFrames`.
    last_capture_advance: u64,
    rgba: Vec<u8>,
    frames: u64,
    stopped: bool,
}

impl fmt::Debug for BrowserCamera {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BrowserCamera({}x{}, {} frames read)",
            self.width, self.height, self.frames
        )
    }
}

impl BrowserCamera {
    /// Ask for camera access and wait until the first frame is decoded.
    /// The browser shows its permission prompt here, so call this from (or
    /// right after) a user gesture where the platform requires it.
    pub async fn open(options: &CameraOptions) -> Result<Self, CameraError> {
        let window = web_sys::window()
            .ok_or_else(|| CameraError::Unavailable("no window (a worker?)".into()))?;
        let devices = window
            .navigator()
            .media_devices()
            .map_err(|e| CameraError::Unavailable(describe(&e).1))?;

        let track = MediaTrackConstraints::new();
        track.set_width_i32(i32::try_from(options.ideal_width).unwrap_or(i32::MAX));
        track.set_height_i32(i32::try_from(options.ideal_height).unwrap_or(i32::MAX));
        match options.facing {
            Facing::User => track.set_facing_mode_str("user"),
            Facing::Environment => track.set_facing_mode_str("environment"),
            Facing::Any => {}
        }
        let constraints = MediaStreamConstraints::new();
        constraints.set_video_media_track_constraints(&track);
        constraints.set_audio_bool(false);

        let promise = devices
            .get_user_media_with_constraints(&constraints)
            .map_err(|e| classify(&e))?;
        let stream: MediaStream = JsFuture::from(promise)
            .await
            .map_err(|e| classify(&e))?
            .dyn_into()
            .map_err(|_| CameraError::Start("getUserMedia did not return a MediaStream".into()))?;

        // `stream.clone()` is the browser's own `clone`: a second stream with tracks of its own, and the
        // first would hold the camera for ever. This is the same one once more.
        match Self::start(&window, Clone::clone(&stream), options).await {
            Ok(camera) => Ok(camera),
            Err(e) => {
                stop_tracks(&stream);
                Err(e)
            }
        }
    }

    async fn start(
        window: &web_sys::Window,
        stream: MediaStream,
        options: &CameraOptions,
    ) -> Result<Self, CameraError> {
        let document = window
            .document()
            .ok_or_else(|| CameraError::Unavailable("no document".into()))?;
        let video: HtmlVideoElement = document
            .create_element("video")
            .map_err(|e| CameraError::Start(describe(&e).1))?
            .dyn_into()
            .map_err(|_| CameraError::Start("<video> is not an HTMLVideoElement".into()))?;
        // Muted + inline: autoplay without a gesture, no fullscreen on iOS.
        video.set_muted(true);
        video.set_autoplay(true);
        let _ = video.set_attribute("playsinline", "");
        video.set_src_object(Some(&stream));
        let play = video.play().map_err(|e| classify(&e))?;
        JsFuture::from(play).await.map_err(|e| classify(&e))?;

        let start = now_ns();
        while video.ready_state() < HAVE_CURRENT_DATA || video.video_width() == 0 {
            if now_ns().saturating_sub(start) > options.start_timeout_ns {
                video.set_src_object(None);
                return Err(CameraError::Start(format!(
                    "no frame decoded within {} ns",
                    options.start_timeout_ns
                )));
            }
            sleep_ms(10).await;
        }
        let (width, height) = (video.video_width(), video.video_height());
        let canvas =
            OffscreenCanvas::new(width, height).map_err(|e| CameraError::Start(describe(&e).1))?;
        let ctx = context_2d(&canvas)?;
        Ok(Self {
            stream,
            video,
            canvas,
            ctx,
            width,
            height,
            clock: StreamClock::new(),
            last_frame: None,
            last_capture_advance: 0,
            rgba: Vec::new(),
            frames: 0,
            stopped: false,
        })
    }

    /// The current frame size in pixels (it can change, e.g. on rotation).
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// How many frames were read so far.
    #[must_use]
    pub fn frames_read(&self) -> u64 {
        self.frames
    }

    /// How many source presentations the last successful [`capture`](Self::capture)
    /// coalesced. Where `totalVideoFrames` is unavailable, media-time progress
    /// can only establish one, never a larger delta.
    #[must_use]
    pub fn last_capture_advance(&self) -> u64 {
        self.last_capture_advance
    }

    /// The RGBA8 rows of the last frame read (empty before the first).
    #[must_use]
    pub fn display_rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// The camera's label as the browser reports it (e.g. "FaceTime HD").
    #[must_use]
    pub fn label(&self) -> String {
        self.stream
            .get_video_tracks()
            .iter()
            .find_map(|t| t.dyn_into::<MediaStreamTrack>().ok())
            .map(|t| t.label())
            .unwrap_or_default()
    }

    /// Read the newest frame if the camera presented one since the last
    /// read. `Ok(None)`: nothing new yet (or stopped).
    pub fn capture(&mut self) -> Result<Option<SourceFrame>, CameraError> {
        self.last_capture_advance = 0;
        if self.stopped || self.video.ready_state() < HAVE_CURRENT_DATA {
            return Ok(None);
        }
        let presented = self.video.get_video_playback_quality().total_video_frames();
        let media_time = self.video.current_time();
        let advance = match self.last_frame {
            None => 1,
            Some((n, _)) if presented > 0 => u64::from(presented.saturating_sub(n)),
            // Any change of the media clock counts, so compare exactly. This
            // fallback cannot reveal how many presentations were coalesced.
            Some((_, t)) if media_time.to_bits() != t.to_bits() => 1,
            Some(_) => 0,
        };
        if advance == 0 {
            return Ok(None);
        }

        let (w, h) = (self.video.video_width(), self.video.video_height());
        if w == 0 || h == 0 {
            return Ok(None);
        }
        if (w, h) != (self.width, self.height) {
            self.canvas.set_width(w);
            self.canvas.set_height(h);
            self.ctx = context_2d(&self.canvas)?;
            self.width = w;
            self.height = h;
        }
        let (fw, fh) = (f64::from(w), f64::from(h));
        self.ctx
            .draw_image_with_html_video_element_and_dw_and_dh(&self.video, 0.0, 0.0, fw, fh)
            .map_err(|e| readback(&e))?;
        let timestamp = self.clock.stamp(now_ns());
        self.rgba = self
            .ctx
            .get_image_data(0.0, 0.0, fw, fh)
            .map_err(|e| readback(&e))?
            .data()
            .0;
        let frame: OwnedRgbFrame = rgba_to_rgb(w as usize, h as usize, &self.rgba)
            .map_err(|e| CameraError::Readback(e.to_string()))?;
        self.last_frame = Some((presented, media_time));
        self.last_capture_advance = advance;
        self.frames += 1;
        Ok(Some(SourceFrame {
            frame,
            timestamp: Some(timestamp),
        }))
    }

    /// Play on after the page was hidden. A phone pauses the picture for that time, and not every browser
    /// goes on by itself.
    pub fn resume(&self) {
        if self.stopped {
            return;
        }
        if let Ok(playing) = self.video.play() {
            // Refused or not, `progress` and `is_live` tell whether anything comes.
            wasm_bindgen_futures::spawn_local(async move { drop(JsFuture::from(playing).await) });
        }
    }

    /// Whether the camera is still given to this page and sends something. The video does not tell:
    /// Chromium goes on counting frames after the camera was taken away.
    #[must_use]
    pub fn is_live(&self) -> bool {
        self.stream.get_video_tracks().iter().any(|t| {
            t.dyn_into::<MediaStreamTrack>()
                .is_ok_and(|t| t.ready_state() == MediaStreamTrackState::Live && !t.muted())
        })
    }

    /// How far the picture is: the presented frames and the media time. As long as the video plays
    /// it changes, whether frames are read or not.
    #[must_use]
    pub fn progress(&self) -> (u32, f64) {
        let presented = self.video.get_video_playback_quality().total_video_frames();
        (presented, self.video.current_time())
    }

    /// Stop every track (the camera light goes off) and detach the stream.
    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        if !self.stopped {
            self.stopped = true;
            self.video.set_src_object(None);
            stop_tracks(&self.stream);
        }
    }
}

impl Drop for BrowserCamera {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl FrameSource for BrowserCamera {
    /// The newest new frame; a readback failure is logged and yields `None`.
    fn next_frame(&mut self) -> Option<SourceFrame> {
        match self.capture() {
            Ok(f) => f,
            Err(e) => {
                web_sys::console::warn_1(&JsValue::from_str(&e.to_string()));
                None
            }
        }
    }
}

fn stop_tracks(stream: &MediaStream) {
    for t in stream.get_tracks().iter() {
        if let Ok(t) = t.dyn_into::<MediaStreamTrack>() {
            t.stop();
        }
    }
}

/// A 2D context tuned for repeated readback.
fn context_2d(canvas: &OffscreenCanvas) -> Result<OffscreenCanvasRenderingContext2d, CameraError> {
    let opts = Object::new();
    let _ = Reflect::set(
        &opts,
        &JsValue::from_str("willReadFrequently"),
        &JsValue::TRUE,
    );
    canvas
        .get_context_with_context_options("2d", &opts)
        .map_err(|e| CameraError::Start(describe(&e).1))?
        .ok_or_else(|| CameraError::Start("no 2d context".into()))?
        .dyn_into()
        .map_err(|_| CameraError::Start("2d context has the wrong type".into()))
}
