//! G2 visible witness: run the native Face Landmarker on one recorded frame
//! and show the overlay (box, rotated ROI, 478 landmarks, contours, iris,
//! Blendshape V2 bars, presence / tracking state, execution lane) over it.
//!
//! The landmarker runs on the **oracle** lane (EXO-630): evidence, not a
//! production lane, and the overlay says so.
//!
//! Models and images are never bundled (licensing is unresolved, and a face
//! image is biometric data). Supply them at runtime:
//!
//! ```text
//! MYTH_FACE_MODELS=<dir with face_detector.tflite, face_landmarks_detector.tflite, face_blendshapes.tflite>
//! MYTH_FACE_IMAGE=<PPM (P6), PNG or JPEG with one face>
//! cargo run --release -p myth_face_overlay --features lance-graph --example face_landmarker_witness
//! ```
//!
//! or pass the two paths as arguments. `--mirror` mirrors the display only
//! (sides keep the subject's-view names).
//!
//! # In the browser: the live camera
//!
//! On wasm32 the witness runs on the browser camera instead of a still
//! image, with the landmarker in VIDEO mode (detector on the first frame,
//! then tracking). The page is `crates/myth_face_overlay/web/index.html`
//! with its worker script `web/worker.js`; build and serve them with
//!
//! ```text
//! cargo build --release -p myth_face_overlay --features lance-graph \
//!   --example face_landmarker_witness --target wasm32-unknown-unknown
//! wasm-bindgen --target web --out-dir crates/myth_face_overlay/web/pkg \
//!   target/wasm32-unknown-unknown/release/examples/face_landmarker_witness.wasm
//! python3 -m http.server -d crates/myth_face_overlay/web 8080
//! ```
//!
//! and open `http://localhost:8080/` (camera access needs `https://` or
//! localhost). The model files come from the user, never from the build:
//! pick the three `.tflite` files in the page, or pass `?models=<base URL>`
//! where an operator hosts them privately. Each file is matched to its stage
//! by its pinned SHA-256; anything else is refused. Frames and models never
//! leave the page. `?mirror=0` turns the selfie mirroring off.
//!
//! ## The mirrored head
//!
//! `?view=head` replaces the blendshape panel with a head that does what the
//! person does ([`myth_face_overlay::avatar`]): the head pose moves all of it,
//! the 52 scores move the face, and the panel shows the reality check, the
//! same distances measured on the person and on the head, and where the person
//! looks ([`myth_face_overlay::gaze`]). Faces differ in the height their eyes
//! rest at, so look into the camera and tap once. The page loads the
//! head from `./avatar/ict-light.mfa` (ICT-FaceKit Light, MIT).
//!
//! Every picture draws the head anew, gliding between the landmarker's results
//! ([`myth_face_overlay::playback`]). For that it is drawn a little later than
//! the camera image beside it; the numbers belong to that image.
//!
//! `?view=measure` measures the same and draws neither the head nor a panel:
//! the canvas is the camera image with its landmarks. It is for a page that
//! shows the readings (`window.__mythFaceScores`) in its own way.
//!
//! ## Threads
//!
//! The same wasm module runs twice. In the page it owns the camera and the
//! renderer; in a module worker (`worker.js`) it owns the models and the
//! landmarker, so inference never blocks the page. The page sends one frame
//! at a time (RGBA rows, transferred, with its timestamp) and keeps a copy;
//! the worker answers with the result in [`myth_face_overlay::wire`] format,
//! and the page draws it over exactly that frame. While a frame is in
//! flight, newer camera frames are skipped, so the worker always gets the
//! freshest one. The displayed frame therefore lags the camera by one
//! landmarker call, and the overlay never drifts from its frame.
//!
//! ## Timing (G3)
//!
//! The worker's result carries the landmarker's per-stage times (preprocess,
//! detection, landmarks, blendshapes). The page adds presentation, all on
//! its own clock: for the first frames and every 30th it logs
//! `WITNESS latency` with observation to presentation split into capture to
//! send, the worker round trip (landmarker time plus transfer and queueing)
//! and presentation (decode, overlay and upload, then render until the next
//! frame starts). A track older than 2 000 000 000 ns is dropped, so a stall
//! such as a hidden tab re-detects instead of reusing a stale face.
//!
//! ## POC counters
//!
//! Source frames presented while inference is busy are not read, but counted
//! with the next one that is, so they do not disappear silently. It separately counts
//! offered worker requests, received results and result presentations; fresh
//! results, result presentations and display callbacks have independent rates.
//! Every result logs its source timestamp and the blink/smile/jaw channels used
//! by the temporal witness. Those values stay in the local browser console.
//! `window.__mythFaceWitnessMetrics` exposes the counters to a local harness.
//! The optional Chromium `performance.memory.usedJSHeapSize` reading is labelled
//! as a sampled JS-heap value, never as total process, WASM or GPU memory.

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    use myth::prelude::*;
    use myth_face_landmarker::oracle::{DecodedModels, ModelSet};
    use myth_face_landmarker::{ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig};
    use myth_face_overlay::{
        BlendshapeChannels, FaceOverlay, OverlayBuilder, OverlayLayout, OverlayScene, StillImage,
        canvas_camera, frame_texture,
    };

    /// What `init` needs, prepared before the window opens.
    struct Witness {
        image: StillImage,
        result: myth_face_landmarker::FaceLandmarkerResult,
        channels: BlendshapeChannels,
        mirror: bool,
    }

    static WITNESS: Mutex<Option<Witness>> = Mutex::new(None);

    fn usage(problem: &str) -> ! {
        eprintln!("face_landmarker_witness: {problem}");
        eprintln!();
        eprintln!("This witness needs the Face Landmarker model files and one face image;");
        eprintln!("neither is bundled. Provide them with");
        eprintln!(
            "  MYTH_FACE_MODELS=<dir with face_detector.tflite, face_landmarks_detector.tflite,"
        );
        eprintln!("                    face_blendshapes.tflite>");
        eprintln!("  MYTH_FACE_IMAGE=<PPM (P6), PNG or JPEG>");
        eprintln!("or as arguments: face_landmarker_witness <models dir> <image> [--mirror]");
        std::process::exit(2);
    }

    fn load_image(path: &Path) -> StillImage {
        let bytes = std::fs::read(path)
            .unwrap_or_else(|e| usage(&format!("cannot read image {}: {e}", path.display())));
        if bytes.starts_with(b"P6") {
            return StillImage::from_ppm(&bytes)
                .unwrap_or_else(|e| usage(&format!("{}: {e}", path.display())));
        }
        let rgb = image::load_from_memory(&bytes)
            .unwrap_or_else(|e| usage(&format!("cannot decode {}: {e}", path.display())))
            .to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        StillImage::from_rgb(w, h, rgb.into_raw())
            .unwrap_or_else(|e| usage(&format!("{}: {e}", path.display())))
    }

    fn prepare() -> Witness {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mirror = args.iter().any(|a| a == "--mirror");
        let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
        let pick = |i: usize, var: &str| -> PathBuf {
            positional
                .get(i)
                .map(PathBuf::from)
                .or_else(|| std::env::var_os(var).map(PathBuf::from))
                .unwrap_or_else(|| usage(&format!("{var} is not set and no path was given")))
        };
        let models_dir = pick(0, "MYTH_FACE_MODELS");
        let image_path = pick(1, "MYTH_FACE_IMAGE");

        // Recorded frame first: one still, IMAGE mode, deterministic.
        let image = load_image(&image_path);
        let mut config = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
        config.options.output_face_blendshapes = true;
        let bytes = ModelSet::read_dir(&models_dir, &config).unwrap_or_else(|e| {
            usage(&format!(
                "model files missing in {}: {e}",
                models_dir.display()
            ))
        });
        let models = DecodedModels::decode(&config, &bytes)
            .unwrap_or_else(|e| usage(&format!("models refused: {e}")));
        // Names resolved once, from configuration.
        let channels = BlendshapeChannels::from_config(&config.blendshapes);
        let mut landmarker = FaceLandmarker::prepare(config, &models)
            .unwrap_or_else(|e| usage(&format!("landmarker refused: {e}")));
        let result = landmarker
            .detect(&image.as_frame())
            .unwrap_or_else(|e| usage(&format!("landmarker failed: {e}")));
        println!(
            "{} face(s); {}",
            result.faces.len(),
            result.timings // ns, labelled with the lane
        );
        Witness {
            image,
            result,
            channels,
            mirror,
        }
    }

    struct WitnessApp {
        builder: OverlayBuilder,
        overlay: OverlayScene,
        camera: NodeHandle,
        size: (u32, u32),
        result: myth_face_landmarker::FaceLandmarkerResult,
    }

    fn window_size(window: &dyn Window) -> (u32, u32) {
        let s = window.inner_size();
        (s.x.max(1.0) as u32, s.y.max(1.0) as u32)
    }

    fn spawn_camera(scene: &mut Scene, size: (u32, u32)) -> NodeHandle {
        let (camera, transform) = canvas_camera(size.0, size.1);
        let node = scene.add_camera(camera);
        scene
            .edit_node(node)
            .set_position_vec(Vec3::from(transform.translation));
        scene.active_camera = Some(node);
        node
    }

    fn build(
        builder: &OverlayBuilder,
        result: &myth_face_landmarker::FaceLandmarkerResult,
    ) -> FaceOverlay {
        builder.build(result)
    }

    impl AppHandler for WitnessApp {
        fn init(engine: &mut Engine, window: &dyn Window) -> Self {
            let w = WITNESS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .unwrap_or_else(|| usage("witness not prepared"));
            let size = window_size(window);
            let builder =
                OverlayBuilder::new(OverlayLayout::split(size.0, size.1, 0.4), w.channels)
                    .mirrored(w.mirror);
            let frame = frame_texture(
                &engine.assets,
                w.image.width() as u32,
                w.image.height() as u32,
                w.image.to_rgba(),
            );
            let overlay = build(&builder, &w.result);
            let scene = engine.scene_manager.create_active();
            let camera = spawn_camera(scene, size);
            let overlay = OverlayScene::spawn(scene, &engine.assets, &overlay, Some(frame));
            window.set_title(&format!(
                "Face Landmarker witness [{} lane: evidence, not production]",
                w.result.policy().label()
            ));
            Self {
                builder,
                overlay,
                camera,
                size,
                result: w.result,
            }
        }

        fn update(&mut self, engine: &mut Engine, window: &dyn Window, _frame: &FrameState) {
            let size = window_size(window);
            if size == self.size {
                return;
            }
            // Presentation only: re-lay out for the new canvas.
            self.size = size;
            self.builder = OverlayBuilder::new(
                OverlayLayout::split(size.0, size.1, 0.4),
                self.builder.channels().clone(),
            )
            .mirrored(self.builder.is_mirrored());
            let overlay = build(&self.builder, &self.result);
            let Some(scene) = engine.scene_manager.active_scene_mut() else {
                return;
            };
            scene.remove_node(self.camera);
            self.camera = spawn_camera(scene, size);
            self.overlay.replace(scene, &engine.assets, &overlay);
        }
    }

    pub fn main() {
        let witness = prepare();
        *WITNESS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(witness);
        if let Err(e) = App::new()
            .with_title("Face Landmarker witness")
            .with_inner_size(1600, 900)
            .run::<WitnessApp>()
        {
            eprintln!("face_landmarker_witness: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    //! The browser witness: the page owns the camera and the rendering, a
    //! module worker running this same wasm owns the models and the
    //! landmarker. See the crate-level docs of this example.

    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    use js_sys::{Array, Object, Reflect, Uint8Array};
    use myth::prelude::*;
    use myth_face_landmarker::oracle::{DecodedModels, ModelSet};
    use myth_face_landmarker::readings::Lease;
    use myth_face_landmarker::{
        ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig, FaceLandmarkerResult, RunningMode,
        Timestamp,
    };
    use myth_face_overlay::{
        Avatar, AvatarScene, BlendshapeChannels, BrowserCamera, CameraOptions, FaceOverlay,
        FacePlayback, FrameDisplay, FrameUpdate, Gaze, OverlayBuilder, OverlayLayout, OverlayScene,
        Place, beside, canvas_camera, rgba_to_rgb, wire,
    };
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen::{JsCast, JsValue};
    use wasm_bindgen_futures::{JsFuture, spawn_local};

    /// Page element ids (see `web/index.html`).
    const SETUP: &str = "witness-setup";
    const STATUS: &str = "witness-status";
    const PICKER: &str = "model-files";
    /// The worker script, next to the page.
    const WORKER_SCRIPT: &str = "./worker.js";
    /// The mirrored head, next to the page.
    const AVATAR_FILE: &str = "./avatar/ict-light.mfa";
    /// Text lines the panel shows above the head: turn, gaze, what to do,
    /// fit and four measures.
    const AVATAR_LINES: usize = 9;

    /// A track older than this is dropped and the next frame re-detects
    /// (G3: explicit invalidation of stale faces, e.g. after the tab was
    /// hidden). Above the slowest expected per-frame landmarker call, so a
    /// slow device keeps tracking.
    const MAX_TRACKING_GAP_NS: u64 = 2_000_000_000;

    fn config() -> FaceLandmarkerConfig {
        let mut c = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
        c.options.running_mode = RunningMode::Video;
        c.options.output_face_blendshapes = true;
        c.options.max_tracking_gap_ns = Some(MAX_TRACKING_GAP_NS);
        c
    }

    /// Nanoseconds on the page's clock (`performance.now()`, the clock the
    /// camera timestamps use).
    fn page_now_ns() -> u64 {
        web_sys::window()
            .and_then(|w| w.performance())
            .map_or(0, |p| {
                myth_face_overlay::frame_source::dom_time_to_ns(p.now())
            })
    }

    /// Chromium's non-standard JS-heap reading. This deliberately does not
    /// claim to include the worker, WASM linear memory, textures or the process.
    fn used_js_heap_bytes() -> Option<u64> {
        let performance = web_sys::window()?.performance()?;
        let memory = get(performance.as_ref(), "memory");
        get(&memory, "usedJSHeapSize")
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as u64)
    }

    fn js_message(e: &JsValue) -> String {
        Reflect::get(e, &JsValue::from_str("message"))
            .ok()
            .and_then(|m| m.as_string())
            .unwrap_or_else(|| format!("{e:?}"))
    }

    fn get(obj: &JsValue, key: &str) -> JsValue {
        Reflect::get(obj, &JsValue::from_str(key)).unwrap_or(JsValue::UNDEFINED)
    }

    fn set(obj: &Object, key: &str, value: &JsValue) {
        let _ = Reflect::set(obj, &JsValue::from_str(key), value);
    }

    /// A message object `{ type, ... }`.
    fn message(kind: &str) -> Object {
        let m = Object::new();
        set(&m, "type", &JsValue::from_str(kind));
        m
    }

    /// Bytes into a fresh JS buffer (to be transferred, not copied again).
    fn js_bytes(bytes: &[u8]) -> Uint8Array {
        Uint8Array::from(bytes)
    }

    /// Whether this instance runs in a dedicated worker (no `window`).
    pub fn in_worker() -> bool {
        js_sys::global()
            .dyn_into::<web_sys::DedicatedWorkerGlobalScope>()
            .is_ok()
    }

    // ------------------------------------------------------------------
    // Worker side: models and the landmarker.
    // ------------------------------------------------------------------

    /// Match each offered file to a stage by its pinned SHA-256.
    fn assign(files: Vec<(String, Vec<u8>)>) -> Result<ModelSet, String> {
        let c = config();
        let ids = [
            &c.detector.identity,
            &c.landmarks.identity,
            &c.blendshapes.identity,
        ];
        let mut slots: [Option<Vec<u8>>; 3] = [None, None, None];
        let mut unknown = Vec::new();
        for (name, bytes) in files {
            match ids.iter().position(|id| id.verify(&bytes).is_ok()) {
                Some(i) => slots[i] = Some(bytes),
                None => unknown.push(name),
            }
        }
        let missing: Vec<&str> = ids
            .iter()
            .zip(&slots)
            .filter(|(_, s)| s.is_none())
            .map(|(id, _)| id.file_name.as_str())
            .collect();
        if !missing.is_empty() {
            let mut message = format!("missing {}", missing.join(", "));
            if !unknown.is_empty() {
                message.push_str("; not a pinned model (SHA-256 differs): ");
                message.push_str(&unknown.join(", "));
            }
            return Err(message);
        }
        let [detector, landmarks, blendshapes] = slots;
        Ok(ModelSet {
            detector: detector.unwrap_or_default(),
            landmarks: landmarks.unwrap_or_default(),
            blendshapes,
        })
    }

    /// Decode and prepare once. The landmarker borrows the model bytes for
    /// the worker's whole life, so both layers are leaked exactly once.
    fn prepare(set: ModelSet) -> Result<FaceLandmarker<'static>, String> {
        let set: &'static ModelSet = Box::leak(Box::new(set));
        let models = DecodedModels::decode(&config(), set).map_err(|e| e.to_string())?;
        let models: &'static DecodedModels<'static> = Box::leak(Box::new(models));
        FaceLandmarker::prepare(config(), models).map_err(|e| e.to_string())
    }

    #[derive(Default)]
    struct WorkerState {
        landmarker: Option<FaceLandmarker<'static>>,
        /// The frame size tracking was built on.
        size: Option<(usize, usize)>,
    }

    fn files_of(data: &JsValue) -> Vec<(String, Vec<u8>)> {
        Array::from(&get(data, "files"))
            .iter()
            .map(|f| {
                let name = get(&f, "name").as_string().unwrap_or_default();
                (name, Uint8Array::new(&get(&f, "bytes")).to_vec())
            })
            .collect()
    }

    /// One frame: run the landmarker, answer with the encoded result.
    fn run_frame(state: &mut WorkerState, data: &JsValue) -> Result<Vec<u8>, String> {
        let landmarker = state.landmarker.as_mut().ok_or("no models prepared")?;
        let num = |k: &str| {
            get(data, k)
                .as_f64()
                .ok_or_else(|| format!("frame without {k}"))
        };
        let (width, height) = (num("width")? as usize, num("height")? as usize);
        // Nanoseconds since page load stay far below 2^53, exact in f64.
        let timestamp = Timestamp::from_ns(num("timestamp_ns")? as u64);
        let rgba = Uint8Array::new(&get(data, "rgba")).to_vec();
        let frame = rgba_to_rgb(width, height, &rgba).map_err(|e| e.to_string())?;
        if state.size.is_some_and(|s| s != (width, height)) {
            // A new resolution: the tracked ROI belongs to the old frames.
            landmarker.invalidate_tracking();
        }
        state.size = Some((width, height));
        let result = landmarker
            .detect_for_video(&frame.as_frame(), timestamp)
            .map_err(|e| e.to_string())?;
        Ok(wire::encode(&result))
    }

    /// Install the worker's message handler and announce readiness.
    pub fn worker_main() {
        let scope: web_sys::DedicatedWorkerGlobalScope = js_sys::global().unchecked_into();
        let state = Rc::new(RefCell::new(WorkerState::default()));
        let reply_scope = scope.clone();
        let on_message = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(
            move |event: web_sys::MessageEvent| {
                let data = event.data();
                let kind = get(&data, "type").as_string().unwrap_or_default();
                let mut state = state.borrow_mut();
                let reply = match kind.as_str() {
                    "models" => {
                        let m = message("models");
                        match assign(files_of(&data)).and_then(prepare) {
                            Ok(lm) => {
                                let line = format!(
                                    "ready in the worker, pinned SHA-256 verified. Lane: {}",
                                    lm.policy()
                                );
                                state.landmarker = Some(lm);
                                state.size = None;
                                set(&m, "ok", &JsValue::TRUE);
                                set(&m, "line", &JsValue::from_str(&line));
                            }
                            Err(e) => {
                                set(&m, "ok", &JsValue::FALSE);
                                set(&m, "line", &JsValue::from_str(&format!("refused. {e}")));
                            }
                        }
                        let _ = reply_scope.post_message(&m);
                        return;
                    }
                    "frame" => run_frame(&mut state, &data),
                    other => Err(format!("unknown message {other:?}")),
                };
                let id = get(&data, "id");
                match reply {
                    Ok(bytes) => {
                        let m = message("result");
                        set(&m, "id", &id);
                        let buffer = js_bytes(&bytes).buffer();
                        set(&m, "bytes", &buffer);
                        let _ = reply_scope.post_message_with_transfer(&m, &Array::of1(&buffer));
                    }
                    Err(e) => {
                        let m = message("error");
                        set(&m, "id", &id);
                        set(&m, "message", &JsValue::from_str(&e));
                        let _ = reply_scope.post_message(&m);
                    }
                }
            },
        );
        scope.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        // The worker serves until the page closes.
        on_message.forget();
        let _ = scope.post_message(&message("ready"));
    }

    // ------------------------------------------------------------------
    // Page side: camera, model files, rendering.
    // ------------------------------------------------------------------

    /// A frame sent to the worker, kept until its result returns so the
    /// overlay is drawn over exactly that frame.
    struct InFlight {
        id: u32,
        rgba: Vec<u8>,
        width: u32,
        height: u32,
        /// Page clock: when the camera captured the frame, and when it was
        /// posted to the worker.
        observed_ns: u64,
        sent_ns: u64,
        /// Where the answer goes, for the head.
        lease: Option<Lease<'static>>,
    }

    enum Reply {
        /// `received_ns`: page clock when the worker's message arrived.
        Result {
            id: u32,
            bytes: Vec<u8>,
            received_ns: u64,
        },
        Error {
            id: u32,
            message: String,
        },
    }

    /// One frame's path from observation to the screen (page clock; the
    /// worker's clock has a different origin and is not mixed in).
    struct Latency {
        frame: u64,
        observed_ns: u64,
        sent_ns: u64,
        received_ns: u64,
        /// Texture and overlay updated (decode, build, upload done).
        shown_ns: u64,
        timings: myth_face_landmarker::FrameTimings,
        log_this: bool,
    }

    impl Latency {
        /// Log the breakdown once the frame has been presented (the next
        /// frame of the render loop has started).
        fn report(&self, presented_ns: u64) {
            if !self.log_this {
                return;
            }
            let d = |a: u64, b: u64| b.saturating_sub(a);
            let round_trip = d(self.sent_ns, self.received_ns);
            log::info!(
                "WITNESS latency frame {}: observation->presentation {} ns = capture->send {} ns + worker round trip {} ns (landmarker {} ns, transfer and queue {} ns) + presentation {} ns (decode, overlay, upload {} ns; render {} ns)",
                self.frame,
                d(self.observed_ns, presented_ns),
                d(self.observed_ns, self.sent_ns),
                round_trip,
                self.timings.total_ns,
                round_trip.saturating_sub(self.timings.total_ns),
                d(self.received_ns, presented_ns),
                d(self.received_ns, self.shown_ns),
                d(self.shown_ns, presented_ns),
            );
        }
    }

    /// Consumer-side POC accounting. Every timestamp is read on the page clock.
    #[derive(Default)]
    struct PocMetrics {
        captured: u64,
        offered: u64,
        received: u64,
        presented: u64,
        skipped_busy: u64,
        worker_errors: u64,
        display_callbacks: u64,
        /// Pictures in which the head moved, and how far behind it is drawn.
        head_moves: u64,
        head_delay_ns: u64,
        first_received_ns: Option<u64>,
        last_received_ns: u64,
        first_presented_ns: Option<u64>,
        last_presented_ns: u64,
        first_display_ns: Option<u64>,
        last_display_ns: u64,
        sampled_js_heap_peak_bytes: Option<u64>,
    }

    impl PocMetrics {
        fn display_callback(&mut self, now_ns: u64) {
            self.display_callbacks += 1;
            self.first_display_ns.get_or_insert(now_ns);
            self.last_display_ns = now_ns;
        }

        fn result_received(&mut self, now_ns: u64) {
            self.received += 1;
            self.first_received_ns.get_or_insert(now_ns);
            self.last_received_ns = now_ns;
        }

        fn result_presented(&mut self, now_ns: u64) {
            self.presented += 1;
            self.first_presented_ns.get_or_insert(now_ns);
            self.last_presented_ns = now_ns;
            if let Some(bytes) = used_js_heap_bytes() {
                self.sampled_js_heap_peak_bytes = Some(
                    self.sampled_js_heap_peak_bytes
                        .map_or(bytes, |peak| peak.max(bytes)),
                );
            }
        }

        fn rate(count: u64, first: Option<u64>, last: u64) -> f64 {
            match first {
                Some(first) if count > 1 && last > first => {
                    (count - 1) as f64 * 1_000_000_000.0 / (last - first) as f64
                }
                _ => 0.0,
            }
        }

        fn fresh_result_fps(&self) -> f64 {
            Self::rate(self.received, self.first_received_ns, self.last_received_ns)
        }

        fn result_presentation_fps(&self) -> f64 {
            Self::rate(
                self.presented,
                self.first_presented_ns,
                self.last_presented_ns,
            )
        }

        fn display_fps(&self) -> f64 {
            Self::rate(
                self.display_callbacks,
                self.first_display_ns,
                self.last_display_ns,
            )
        }

        fn report(&self) {
            log::info!(
                "WITNESS summary captured={} offered={} received={} presented={} skipped_busy={} worker_errors={} head_moves={} head_delay_ns={} fresh_result_fps={:.3} result_presentation_fps={:.3} display_fps={:.3} sampled_js_heap_peak_bytes={}",
                self.captured,
                self.offered,
                self.received,
                self.presented,
                self.skipped_busy,
                self.worker_errors,
                self.head_moves,
                self.head_delay_ns,
                self.fresh_result_fps(),
                self.result_presentation_fps(),
                self.display_fps(),
                self.sampled_js_heap_peak_bytes
                    .map_or("unavailable".into(), |v| v.to_string()),
            );
        }

        /// A local automation seam; no result pixels, model bytes or network I/O.
        fn publish(&self) {
            let Some(window) = web_sys::window() else {
                return;
            };
            let m = Object::new();
            for (name, value) in [
                ("captured", self.captured),
                ("offered", self.offered),
                ("received", self.received),
                ("presented", self.presented),
                ("skipped_busy", self.skipped_busy),
                ("worker_errors", self.worker_errors),
                ("display_callbacks", self.display_callbacks),
                ("head_moves", self.head_moves),
                ("head_delay_ns", self.head_delay_ns),
            ] {
                set(&m, name, &JsValue::from_f64(value as f64));
            }
            for (name, value) in [
                ("fresh_result_fps", self.fresh_result_fps()),
                ("result_presentation_fps", self.result_presentation_fps()),
                ("display_fps", self.display_fps()),
            ] {
                set(&m, name, &JsValue::from_f64(value));
            }
            set(
                &m,
                "sampled_js_heap_peak_bytes",
                &self
                    .sampled_js_heap_peak_bytes
                    .map_or(JsValue::NULL, |v| JsValue::from_f64(v as f64)),
            );
            let _ = Reflect::set(
                window.as_ref(),
                &JsValue::from_str("__mythFaceWitnessMetrics"),
                &m,
            );
        }
    }

    /// What the asynchronous tasks and the worker hand to the app. Each
    /// status line carries its own error, so one never clears the other.
    #[derive(Default)]
    struct Shared {
        camera: Option<BrowserCamera>,
        worker_ready: bool,
        /// Model files waiting for the worker to be ready.
        files: Option<Vec<(String, Vec<u8>)>>,
        models_ready: bool,
        replies: Vec<Reply>,
        camera_line: String,
        models_line: String,
        /// The head's file, once loaded.
        avatar: Option<Vec<u8>>,
        /// What the page says about the head; empty unless it was asked for.
        avatar_line: String,
        /// The page was tapped or clicked.
        tapped: bool,
        changed: bool,
    }

    type SharedRef = Rc<RefCell<Shared>>;

    fn document() -> Option<web_sys::Document> {
        web_sys::window()?.document()
    }

    fn element(id: &str) -> Option<web_sys::Element> {
        document()?.get_element_by_id(id)
    }

    fn query(name: &str) -> Option<String> {
        let search = web_sys::window()?.location().search().ok()?;
        web_sys::UrlSearchParams::new_with_str(&search)
            .ok()?
            .get(name)
            .filter(|v| !v.is_empty())
    }

    fn update(shared: &SharedRef, f: impl FnOnce(&mut Shared)) {
        let mut s = shared.borrow_mut();
        f(&mut s);
        s.changed = true;
    }

    fn render_status(s: &Shared) {
        let mut text = format!("Camera: {}\nModels: {}", s.camera_line, s.models_line);
        if !s.avatar_line.is_empty() {
            text.push_str("\nHead: ");
            text.push_str(&s.avatar_line);
        }
        if let Some(el) = element(STATUS) {
            el.set_text_content(Some(&text));
        }
    }

    fn hide_setup() {
        if let Some(el) = element(SETUP) {
            let _ = el.set_attribute("hidden", "");
        }
    }

    async fn open_camera(shared: SharedRef) {
        update(&shared, |s| s.camera_line = "asking for access…".into());
        match BrowserCamera::open(&CameraOptions::default()).await {
            Ok(camera) => {
                let (w, h) = camera.size();
                let label = camera.label();
                update(&shared, |s| {
                    s.camera_line = format!("{label} at {w}x{h}");
                    s.camera = Some(camera);
                });
            }
            Err(e) => update(&shared, |s| s.camera_line = format!("not available. {e}")),
        }
    }

    async fn sleep_ms(ms: i32) {
        let promise = js_sys::Promise::new(&mut |resolve, _| {
            if let Some(w) = web_sys::window() {
                let _ = w.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms);
            }
        });
        let _ = JsFuture::from(promise).await;
    }

    /// Somebody is back on the page. A phone stops the camera while another app is in front: the
    /// picture goes on, and if none comes within `STUCK_MS` the camera is opened anew. Another app may
    /// take a moment to let go of it, so that is tried a few times.
    async fn return_to_camera(shared: SharedRef) {
        const STUCK_MS: i32 = 1_500;
        let before = shared.borrow().camera.as_ref().map(|camera| {
            camera.resume();
            camera.progress()
        });
        // Without one it is being opened just now, or never was.
        let Some(before) = before else { return };
        sleep_ms(STUCK_MS).await;
        if document().is_none_or(|d| d.hidden()) {
            return;
        }
        {
            let mut s = shared.borrow_mut();
            let fine = |c: &BrowserCamera| c.is_live() && c.progress() != before;
            if s.camera.as_ref().is_none_or(fine) {
                return;
            }
            // Dropped first: a phone gives a camera to one at a time.
            s.camera = None;
        }
        for wait in [0, 1_000, 3_000] {
            sleep_ms(wait).await;
            open_camera(shared.clone()).await;
            if shared.borrow().camera.is_some() {
                return;
            }
        }
    }

    fn install_return(shared: &SharedRef) {
        let shared = shared.clone();
        let on_change = Closure::<dyn FnMut()>::new(move || {
            if document().is_some_and(|d| !d.hidden()) {
                spawn_local(return_to_camera(shared.clone()));
            }
        });
        if let Some(document) = document() {
            let _ = document.add_event_listener_with_callback(
                "visibilitychange",
                on_change.as_ref().unchecked_ref(),
            );
        }
        // The page listens for its whole life.
        on_change.forget();
    }

    /// Hand the model files to the worker (now, or once it is ready).
    fn offer_models(shared: &SharedRef, worker: &web_sys::Worker, files: Vec<(String, Vec<u8>)>) {
        let ready = shared.borrow().worker_ready;
        if ready {
            send_models(shared, worker, &files);
        } else {
            update(shared, |s| {
                s.files = Some(files);
                s.models_line = "waiting for the worker…".into();
            });
        }
    }

    fn send_models(shared: &SharedRef, worker: &web_sys::Worker, files: &[(String, Vec<u8>)]) {
        let list = Array::new();
        let transfer = Array::new();
        for (name, bytes) in files {
            let f = Object::new();
            set(&f, "name", &JsValue::from_str(name));
            let buffer = js_bytes(bytes).buffer();
            set(&f, "bytes", &buffer);
            list.push(&f);
            transfer.push(&buffer);
        }
        let m = message("models");
        set(&m, "files", &list);
        match worker.post_message_with_transfer(&m, &transfer) {
            Ok(()) => update(shared, |s| {
                s.models_line = "verifying and preparing in the worker…".into();
            }),
            Err(e) => update(shared, |s| {
                s.models_line = format!("not sent to the worker. {}", js_message(&e));
            }),
        }
    }

    async fn fetch_bytes(url: &str) -> Result<Vec<u8>, String> {
        let window = web_sys::window().ok_or("no window")?;
        let response: web_sys::Response = JsFuture::from(window.fetch_with_str(url))
            .await
            .map_err(|e| format!("{url}: {}", js_message(&e)))?
            .dyn_into()
            .map_err(|_| format!("{url}: not a Response"))?;
        if !response.ok() {
            return Err(format!("{url}: HTTP {}", response.status()));
        }
        let buffer = response
            .array_buffer()
            .map_err(|e| format!("{url}: {}", js_message(&e)))?;
        let buffer = JsFuture::from(buffer)
            .await
            .map_err(|e| format!("{url}: {}", js_message(&e)))?;
        Ok(Uint8Array::new(&buffer).to_vec())
    }

    /// Hand the readings to the page around the canvas: the scores by channel
    /// name and, with the head loaded, `turn`, `nod` and `tilt` in degrees and
    /// `mouthGap` as a share of the eye distance; `gaze` is 1 at the place the
    /// person looks at most of the time, 3 away from it, and 0 where that is not
    /// known: before the first tap and where the eyes cannot be read. Null without a face.
    fn publish_scores(result: &FaceLandmarkerResult, head: Option<&Avatar>, looks: &Looks) {
        let Some(window) = web_sys::window() else {
            return;
        };
        let face = result.faces.first();
        let scores = face.and_then(|f| f.blendshapes.as_ref()).map(|b| {
            let by_name = Object::new();
            for (name, score) in config().blendshapes.output_names.iter().zip(b.scores()) {
                set(&by_name, name, &JsValue::from_f64(f64::from(*score)));
            }
            // Faces differ in the height of their eyes by more than the limit, so
            // without the tap even a look into the camera would be one away.
            let read =
                looks.place.is_some() && result.timestamp.is_some_and(|t| t.ns() == looks.seen_ns);
            let gaze = match (read, looks.into_camera) {
                (false, _) => 0.0,
                (true, true) => 1.0,
                (true, false) => 3.0,
            };
            set(&by_name, "gaze", &JsValue::from_f64(gaze));
            if let (Some(head), Some(face)) = (head, face) {
                let (w, h) = (result.image_width, result.image_height);
                if let Some(pose) = head.pose(&face.landmarks, w, h) {
                    for (name, v) in ["turn", "nod", "tilt"].iter().zip(pose.degrees()) {
                        set(&by_name, name, &JsValue::from_f64(f64::from(v)));
                    }
                }
                if let Some([mouth, ..]) = head.check(&face.landmarks, w, h) {
                    let gap = f64::from(mouth.person);
                    set(&by_name, "mouthGap", &JsValue::from_f64(gap));
                }
            }
            by_name
        });
        let _ = Reflect::set(
            window.as_ref(),
            &JsValue::from_str("__mythFaceScores"),
            &scores.map_or(JsValue::NULL, Into::into),
        );
    }

    async fn load_avatar(shared: SharedRef) {
        update(&shared, |s| s.avatar_line = "loading…".into());
        match fetch_bytes(AVATAR_FILE).await {
            Ok(bytes) => update(&shared, |s| s.avatar = Some(bytes)),
            Err(e) => update(&shared, |s| s.avatar_line = format!("not loaded. {e}")),
        }
    }

    async fn models_from_url(shared: SharedRef, worker: web_sys::Worker, base: String) {
        update(&shared, |s| s.models_line = format!("fetching from {base}"));
        let c = config();
        let mut files = Vec::new();
        for id in [
            &c.detector.identity,
            &c.landmarks.identity,
            &c.blendshapes.identity,
        ] {
            let url = format!("{}/{}", base.trim_end_matches('/'), id.file_name);
            match fetch_bytes(&url).await {
                Ok(b) => files.push((id.file_name.clone(), b)),
                Err(e) => {
                    update(&shared, |s| s.models_line = format!("not loaded. {e}"));
                    return;
                }
            }
        }
        offer_models(&shared, &worker, files);
    }

    async fn models_from_files(
        shared: SharedRef,
        worker: web_sys::Worker,
        list: web_sys::FileList,
    ) {
        update(&shared, |s| s.models_line = "reading files…".into());
        let mut files = Vec::new();
        for i in 0..list.length() {
            let Some(file) = list.get(i) else { continue };
            match JsFuture::from(file.array_buffer()).await {
                Ok(buffer) => files.push((file.name(), Uint8Array::new(&buffer).to_vec())),
                Err(e) => {
                    let m = format!("not read. {}: {}", file.name(), js_message(&e));
                    update(&shared, |s| s.models_line = m);
                    return;
                }
            }
        }
        offer_models(&shared, &worker, files);
    }

    /// The file picker: the user selects the three `.tflite` files.
    fn install_picker(shared: &SharedRef, worker: &web_sys::Worker) {
        let Some(input) =
            element(PICKER).and_then(|e| e.dyn_into::<web_sys::HtmlInputElement>().ok())
        else {
            update(shared, |s| {
                s.models_line = format!("the page has no #{PICKER} input");
            });
            return;
        };
        let _ = input.remove_attribute("hidden");
        let target = input.clone();
        let shared = shared.clone();
        let worker = worker.clone();
        let on_change = Closure::<dyn FnMut()>::new(move || {
            if let Some(list) = target.files() {
                spawn_local(models_from_files(shared.clone(), worker.clone(), list));
            }
        });
        let _ =
            input.add_event_listener_with_callback("change", on_change.as_ref().unchecked_ref());
        // The page owns the picker for its whole life.
        on_change.forget();
    }

    /// A tap says that the person looks into the camera now.
    fn install_tap(shared: &SharedRef) {
        let shared = shared.clone();
        let on_tap = Closure::<dyn FnMut()>::new(move || shared.borrow_mut().tapped = true);
        if let Some(window) = web_sys::window() {
            let _ = window
                .add_event_listener_with_callback("pointerdown", on_tap.as_ref().unchecked_ref());
        }
        // The page listens for its whole life.
        on_tap.forget();
    }

    /// Start the worker and route its messages into `shared`.
    fn start_worker(shared: &SharedRef) -> Result<web_sys::Worker, String> {
        let options = web_sys::WorkerOptions::new();
        options.set_type(web_sys::WorkerType::Module);
        let worker = web_sys::Worker::new_with_options(WORKER_SCRIPT, &options)
            .map_err(|e| js_message(&e))?;
        let inbox = shared.clone();
        let sender = worker.clone();
        let on_message = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(
            move |event: web_sys::MessageEvent| {
                let data = event.data();
                let id = get(&data, "id").as_f64().map_or(0, |v| v as u32);
                match get(&data, "type").as_string().as_deref() {
                    Some("ready") => {
                        let files = {
                            let mut s = inbox.borrow_mut();
                            s.worker_ready = true;
                            s.files.take()
                        };
                        if let Some(files) = files {
                            send_models(&inbox, &sender, &files);
                        }
                    }
                    Some("models") => {
                        let ok = get(&data, "ok").as_bool() == Some(true);
                        let line = get(&data, "line").as_string().unwrap_or_default();
                        update(&inbox, |s| {
                            s.models_ready = ok;
                            s.models_line = line;
                        });
                    }
                    Some("result") => {
                        let received_ns = page_now_ns();
                        inbox.borrow_mut().replies.push(Reply::Result {
                            id,
                            bytes: Uint8Array::new(&get(&data, "bytes")).to_vec(),
                            received_ns,
                        });
                    }
                    Some("error") => {
                        let message = get(&data, "message").as_string().unwrap_or_default();
                        if id == 0 {
                            // Not about a frame: the worker itself failed (worker.js).
                            update(&inbox, |s| s.models_line = message);
                        } else {
                            inbox
                                .borrow_mut()
                                .replies
                                .push(Reply::Error { id, message });
                        }
                    }
                    other => log::warn!("worker: unknown message {other:?}"),
                }
            },
        );
        worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        on_message.forget();
        let failed = shared.clone();
        let on_error =
            Closure::<dyn FnMut(web_sys::ErrorEvent)>::new(move |event: web_sys::ErrorEvent| {
                let m = event.message();
                update(&failed, |s| {
                    s.models_line = format!("the worker failed. {m}");
                });
            });
        worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));
        on_error.forget();
        Ok(worker)
    }

    pub struct WebWitness {
        shared: SharedRef,
        worker: Option<web_sys::Worker>,
        names: Arc<[String]>,
        builder: OverlayBuilder,
        camera_node: NodeHandle,
        size: (u32, u32),
        display: Option<FrameDisplay>,
        overlay: Option<OverlayScene>,
        last: Option<FaceLandmarkerResult>,
        /// The mirrored head, once loaded; not drawn when it only measures.
        avatar: Option<(Avatar, Option<AvatarScene>)>,
        /// Only measure with the head, draw no panel (`?view=measure`).
        measure: bool,
        looks: Looks,
        /// The results, for the head to glide between.
        playback: FacePlayback<'static>,
        in_flight: Option<InFlight>,
        /// The frame just shown, waiting for its presentation time.
        presenting: Option<Latency>,
        next_id: u32,
        frames: u64,
        metrics: PocMetrics,
        running: bool,
    }

    fn window_size(window: &dyn Window) -> (u32, u32) {
        let s = window.inner_size();
        (s.x.max(1.0) as u32, s.y.max(1.0) as u32)
    }

    fn spawn_camera(scene: &mut Scene, size: (u32, u32)) -> NodeHandle {
        let (camera, transform) = canvas_camera(size.0, size.1);
        let node = scene.add_camera(camera);
        scene
            .edit_node(node)
            .set_position_vec(Vec3::from(transform.translation));
        scene.active_camera = Some(node);
        node
    }

    fn builder(size: (u32, u32), mirror: bool, measure: bool) -> OverlayBuilder {
        OverlayBuilder::new(
            OverlayLayout::split(size.0, size.1, if measure { 0.0 } else { 0.4 }),
            BlendshapeChannels::from_config(&config().blendshapes),
        )
        .mirrored(mirror)
    }

    /// Longest time without a readable gaze that can be a blink.
    const BLINK_NS: u64 = 500_000_000;

    /// Where the person looks.
    #[derive(Default)]
    struct Looks {
        /// The page was tapped: from the next gaze on it is found out where they look most of the time. Only the
        /// first tap counts, for each other one is a look at a button.
        tapped: bool,
        place: Option<Place>,
        into_camera: bool,
        /// When the gaze was last readable.
        seen_ns: u64,
    }

    impl Looks {
        fn lines(&mut self, gaze: Option<Gaze>, now_ns: u64, lines: &mut Vec<String>) {
            lines.push(if let Some(g) = gaze {
                // A blink does not end a look; a lost face or a head turned away does.
                let since_ns = now_ns.saturating_sub(self.seen_ns);
                self.into_camera &= since_ns <= BLINK_NS;
                self.seen_ns = now_ns;
                if std::mem::take(&mut self.tapped) && self.place.is_none() {
                    self.place = Some(Place::beginning(g));
                }
                let g = if let Some(place) = &mut self.place {
                    if since_ns > BLINK_NS {
                        place.lost();
                    }
                    let (g, there) = place.sees(g, since_ns as f32 / 1e9);
                    self.into_camera = there;
                    g
                } else {
                    self.into_camera = g.into_camera(self.into_camera);
                    g
                };
                let at = if self.into_camera { " CAMERA" } else { "" };
                format!("LOOKS LEFT {:+.0} UP {:+.0}{at}", g.left, g.up)
            } else {
                "LOOKS: EYES NOT SEEN".into()
            });
            if self.place.is_none() {
                lines.push("LOOK INTO THE CAMERA AND TAP".into());
            }
        }
    }

    /// The overlay of `result`; with the head drawn, also what the two measure.
    fn draw(
        builder: &OverlayBuilder,
        avatar: &mut Option<(Avatar, Option<AvatarScene>)>,
        looks: &mut Looks,
        measure: bool,
        result: &FaceLandmarkerResult,
    ) -> FaceOverlay {
        let Some((head, _)) = avatar else {
            return if measure {
                builder.build_face(result)
            } else {
                builder.build(result)
            };
        };
        let (w, h) = (result.image_width, result.image_height);
        let mut lines = Vec::with_capacity(AVATAR_LINES);
        if let Some(face) = result.faces.first() {
            let scores = face.blendshapes.as_ref().map_or(&[][..], |b| b.scores());
            head.set_scores(scores);
            if let Some(pose) = head.pose(&face.landmarks, w, h) {
                let [yaw, pitch, roll] = pose.degrees();
                lines.push(format!("TURN {yaw:+.0} NOD {pitch:+.0} TILT {roll:+.0}"));
                let gaze = Gaze::read(&face.landmarks, &pose, w, h);
                looks.lines(gaze, result.timestamp.map_or(0, |t| t.ns()), &mut lines);
                lines.push(format!("POSE ERROR {:.1}%", 100.0 * pose.error));
            }
            if let Some(check) = head.check(&face.landmarks, w, h) {
                lines.push("% OF EYE DISTANCE   YOU  HEAD".into());
                for m in check {
                    let (you, head) = (100.0 * m.person, 100.0 * m.head);
                    lines.push(format!("{:<18}{you:>5.0} {head:>5.0}", m.name));
                }
            }
        }
        log::info!("WITNESS head {}", lines.join(" | "));
        if measure {
            builder.build_face(result)
        } else {
            builder.build_avatar(result, &lines)
        }
    }

    impl WebWitness {
        /// Put the loaded head into the scene.
        fn install_avatar(&mut self, engine: &mut Engine, bytes: &[u8]) {
            let line = match Avatar::new(bytes, &self.names) {
                Ok(head) => {
                    let Some(scene) = engine.scene_manager.active_scene_mut() else {
                        return;
                    };
                    let mirror = self.builder.is_mirrored();
                    let drawn = (!self.measure)
                        .then(|| AvatarScene::spawn(scene, &engine.assets, &head, mirror));
                    self.avatar = Some((head, drawn));
                    "ready".to_owned()
                }
                Err(e) => e.to_string(),
            };
            update(&self.shared, |s| s.avatar_line = line);
        }

        /// Move the head to where the face is at `now_ns`: its expression, its
        /// pose and its place beside the person. `again` draws it even if it
        /// has not moved. Without a face it keeps its last expression.
        fn move_head(&mut self, assets: &AssetServer, now_ns: u64, again: bool) {
            let (Some((head, Some(scene))), Some(last)) =
                (self.avatar.as_mut(), self.last.as_ref())
            else {
                return;
            };
            let moved = self.playback.at(Timestamp::from_ns(now_ns)).is_some();
            if !(moved || again) {
                return;
            }
            let Some((landmarks, scores)) = self.playback.last_shown() else {
                return;
            };
            let (w, h) = (last.image_width, last.image_height);
            head.set_scores(scores);
            if let Some(pose) = head.pose(landmarks, w, h) {
                let place = beside(
                    &pose,
                    &self.builder.display(w, h),
                    self.builder.avatar_region(AVATAR_LINES),
                );
                scene.show(assets, self.builder.layout(), head, &pose, place);
                self.metrics.head_moves += u64::from(moved);
            }
        }

        /// Poll on every display callback, unless the worker is busy: reading a
        /// frame back costs the page, and that one would be thrown away. The next
        /// one read tells how many were presented in between.
        fn poll_camera(&mut self, camera: &mut BrowserCamera) {
            if self.in_flight.is_some() {
                return;
            }
            let frame = match camera.capture() {
                Ok(Some(frame)) => frame,
                Ok(None) => return,
                Err(error) => {
                    log::warn!("camera: {error}");
                    return;
                }
            };
            let Some(timestamp) = frame.timestamp else {
                return;
            };
            let advance = camera.last_capture_advance();
            self.metrics.captured += advance;
            // The readback holds only the newest image.
            self.metrics.skipped_busy += advance - 1;
            let Some(worker) = &self.worker else { return };
            let (width, height) = camera.size();
            let rgba = camera.display_rgba().to_vec();
            self.next_id = self.next_id.wrapping_add(1);
            // Never 0: id 0 marks worker-level errors.
            if self.next_id == 0 {
                self.next_id = 1;
            }
            let m = message("frame");
            set(&m, "id", &JsValue::from(self.next_id));
            set(&m, "width", &JsValue::from(width));
            set(&m, "height", &JsValue::from(height));
            set(
                &m,
                "timestamp_ns",
                &JsValue::from_f64(timestamp.ns() as f64),
            );
            // The worker gets its own copy (transferred, not cloned again);
            // the page keeps these rows to show under the result.
            let buffer = js_bytes(&rgba).buffer();
            set(&m, "rgba", &buffer);
            if let Err(e) = worker.post_message_with_transfer(&m, &Array::of1(&buffer)) {
                log::error!("worker: {}", js_message(&e));
                return;
            }
            self.metrics.offered += 1;
            self.in_flight = Some(InFlight {
                id: self.next_id,
                rgba,
                width,
                height,
                observed_ns: timestamp.ns(),
                sent_ns: page_now_ns(),
                lease: self.playback.lend(timestamp),
            });
        }

        /// Show a returned result over the frame it was computed on.
        fn show(
            &mut self,
            engine: &mut Engine,
            frame: &InFlight,
            result: FaceLandmarkerResult,
            received_ns: u64,
        ) {
            let Some(scene) = engine.scene_manager.active_scene_mut() else {
                return;
            };
            self.frames += 1;
            let log_this = self.frames <= 5 || self.frames.is_multiple_of(30);
            if log_this {
                log::info!(
                    "WITNESS frame {}: {} face(s), detector {}, {}",
                    self.frames,
                    result.faces.len(),
                    if result.detector_ran {
                        "ran"
                    } else {
                        "skipped"
                    },
                    result.timings
                );
            }
            // Local temporal-witness record. No face pixels or scores leave
            // this browser; stable source time makes onset/return analysis
            // possible without mixing the worker's clock into the page's.
            let score = |name: &str| {
                result
                    .faces
                    .first()
                    .and_then(|face| face.blendshapes.as_ref())
                    .and_then(|b| b.get(name))
            };
            log::info!(
                "WITNESS observation source_ns={} faces={} detector_ran={} eye_blink_left={:?} eye_blink_right={:?} mouth_smile_left={:?} mouth_smile_right={:?} jaw_open={:?}",
                frame.observed_ns,
                result.faces.len(),
                result.detector_ran,
                score("eyeBlinkLeft"),
                score("eyeBlinkRight"),
                score("mouthSmileLeft"),
                score("mouthSmileRight"),
                score("jawOpen"),
            );
            let (width, height) = (frame.width, frame.height);
            match self.display.as_mut() {
                None => {
                    match FrameDisplay::new(&engine.assets, width, height, frame.rgba.clone()) {
                        Ok(display) => self.display = Some(display),
                        Err(error) => {
                            log::error!("display: {error}");
                            return;
                        }
                    }
                }
                Some(display) => match display.show(&engine.assets, width, height, &frame.rgba) {
                    Ok(FrameUpdate::InPlace) => {}
                    Ok(FrameUpdate::Replaced) => {
                        if let Some(overlay) = self.overlay.as_mut() {
                            overlay.set_frame(Some(display.texture()));
                        }
                    }
                    Err(error) => {
                        log::error!("display: {error}");
                        return;
                    }
                },
            }
            let built = draw(
                &self.builder,
                &mut self.avatar,
                &mut self.looks,
                self.measure,
                &result,
            );
            let head = self.avatar.as_ref().map(|(head, _)| head);
            publish_scores(&result, head, &self.looks);
            if let Some(overlay) = self.overlay.as_mut() {
                overlay.replace(scene, &engine.assets, &built);
            } else {
                let texture = self.display.as_ref().map(FrameDisplay::texture);
                self.overlay = Some(OverlayScene::spawn(scene, &engine.assets, &built, texture));
            }
            self.presenting = Some(Latency {
                frame: self.frames,
                observed_ns: frame.observed_ns,
                sent_ns: frame.sent_ns,
                received_ns,
                shown_ns: page_now_ns(),
                timings: result.timings,
                log_this,
            });
            self.last = Some(result);
        }
    }

    impl AppHandler for WebWitness {
        fn init(engine: &mut Engine, window: &dyn Window) -> Self {
            let shared: SharedRef = Rc::default();
            update(&shared, |s| {
                s.camera_line = "starting…".into();
                s.models_line = "waiting".into();
            });
            spawn_local(open_camera(shared.clone()));
            install_return(&shared);
            let worker = match start_worker(&shared) {
                Ok(worker) => {
                    if let Some(base) = query("models") {
                        spawn_local(models_from_url(shared.clone(), worker.clone(), base));
                    } else {
                        update(&shared, |s| {
                            s.models_line = "select face_detector.tflite, face_landmarks_detector.tflite and face_blendshapes.tflite".into();
                        });
                        install_picker(&shared, &worker);
                    }
                    Some(worker)
                }
                Err(e) => {
                    update(&shared, |s| s.models_line = format!("no worker. {e}"));
                    None
                }
            };
            let view = query("view");
            let measure = view.as_deref() == Some("measure");
            if measure || view.as_deref() == Some("head") {
                spawn_local(load_avatar(shared.clone()));
                install_tap(&shared);
            }
            let mirror = query("mirror").as_deref() != Some("0");
            let size = window_size(window);
            let scene = engine.scene_manager.create_active();
            let camera_node = spawn_camera(scene, size);
            // A page that shows the readings in its own way has its own title.
            if !measure {
                window.set_title("Face Landmarker witness [oracle lane: evidence, not production]");
            }
            Self {
                shared,
                worker,
                names: config().blendshapes.output_names.iter().cloned().collect(),
                builder: builder(size, mirror, measure),
                camera_node,
                size,
                display: None,
                overlay: None,
                last: None,
                avatar: None,
                measure,
                looks: Looks::default(),
                // Allocated once, for the page's whole life.
                playback: FacePlayback::new(Box::leak(Box::default())),
                in_flight: None,
                presenting: None,
                next_id: 0,
                frames: 0,
                metrics: PocMetrics::default(),
                running: false,
            }
        }

        fn update(&mut self, engine: &mut Engine, window: &dyn Window, _frame: &FrameState) {
            let now_ns = page_now_ns();
            if self.running {
                self.metrics.display_callback(now_ns);
            }
            // The previous update's overlay has been rendered by now.
            if let Some(latency) = self.presenting.take() {
                latency.report(now_ns);
                self.metrics.result_presented(now_ns);
                if self.metrics.presented <= 5 || self.metrics.presented.is_multiple_of(30) {
                    self.metrics.report();
                }
                self.metrics.publish();
            }
            let replies = {
                let mut s = self.shared.borrow_mut();
                if s.changed {
                    s.changed = false;
                    render_status(&s);
                }
                std::mem::take(&mut s.replies)
            };
            let loaded = self.shared.borrow_mut().avatar.take();
            let installed = loaded.is_some();
            if let Some(bytes) = loaded {
                self.install_avatar(engine, &bytes);
            }

            let size = window_size(window);
            let resized = size != self.size;
            if resized && let Some(scene) = engine.scene_manager.active_scene_mut() {
                // Presentation only: re-lay out for the new canvas.
                self.size = size;
                self.builder = builder(size, self.builder.is_mirrored(), self.measure);
                scene.remove_node(self.camera_node);
                self.camera_node = spawn_camera(scene, size);
                if let (Some(overlay), Some(last)) = (self.overlay.as_mut(), self.last.as_ref()) {
                    let built = draw(
                        &self.builder,
                        &mut self.avatar,
                        &mut self.looks,
                        self.measure,
                        last,
                    );
                    overlay.replace(scene, &engine.assets, &built);
                }
            }

            if std::mem::take(&mut self.shared.borrow_mut().tapped) && self.running {
                self.looks.tapped = true;
            }

            for reply in replies {
                let (id, outcome, received_ns) = match reply {
                    Reply::Result {
                        id,
                        bytes,
                        received_ns,
                    } => (
                        id,
                        wire::decode(&bytes, &self.names).map_err(|e| e.to_string()),
                        received_ns,
                    ),
                    Reply::Error { id, message } => (id, Err(message), page_now_ns()),
                };
                if self.in_flight.as_ref().map(|f| f.id) != Some(id) {
                    log::warn!("worker: reply for frame {id}, which is not in flight");
                    continue;
                }
                let Some(mut frame) = self.in_flight.take() else {
                    continue;
                };
                match outcome {
                    Ok(result) => {
                        self.metrics.result_received(received_ns);
                        // A failed frame drops its lease, and the row goes home.
                        if let Some(lease) = frame.lease.take() {
                            if let Err(misfit) = lease.cast(result.faces.first()) {
                                log::error!("head: {misfit}");
                            }
                            self.playback.arrived(
                                Timestamp::from_ns(frame.observed_ns),
                                Timestamp::from_ns(now_ns),
                            );
                            self.metrics.head_delay_ns = self.playback.delay_ns();
                        }
                        self.show(engine, &frame, result, received_ns);
                    }
                    Err(error) => {
                        self.metrics.worker_errors += 1;
                        log::error!("landmarker: {error}");
                    }
                }
            }

            self.move_head(&engine.assets, now_ns, resized || installed);

            let shared = Rc::clone(&self.shared);
            let mut state = shared.borrow_mut();
            let Shared {
                camera: Some(camera),
                models_ready: true,
                ..
            } = &mut *state
            else {
                return;
            };
            if !self.running {
                self.running = true;
                hide_setup();
            }
            self.poll_camera(camera);
            self.metrics.publish();
        }
    }

    pub fn main() -> myth::Result<()> {
        App::new()
            .with_title("Face Landmarker witness")
            .run::<WebWitness>()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    native::main();
}

#[cfg(target_arch = "wasm32")]
#[myth::main]
fn main() -> myth::Result<()> {
    // The same module serves the page and its inference worker.
    if web::in_worker() {
        web::worker_main();
        Ok(())
    } else {
        web::main()
    }
}
