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
//! then tracking). The page is `crates/myth_face_overlay/web/index.html`;
//! build and serve it with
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
//! The oracle lane runs on the page's main thread, so each processed frame
//! blocks the page for the whole landmarker call (hundreds of millions of ns
//! on the oracle lane); moving inference to a worker is later work.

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
    use std::cell::RefCell;
    use std::rc::Rc;

    use myth::prelude::*;
    use myth_face_landmarker::oracle::{DecodedModels, ModelSet};
    use myth_face_landmarker::{
        ExecutionPolicy, FaceLandmarker, FaceLandmarkerConfig, FaceLandmarkerResult, RunningMode,
    };
    use myth_face_overlay::{
        BlendshapeChannels, BrowserCamera, CameraOptions, FrameDisplay, FrameUpdate,
        OverlayBuilder, OverlayLayout, OverlayScene, canvas_camera,
    };
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen::{JsCast, JsValue};
    use wasm_bindgen_futures::{JsFuture, spawn_local};

    /// Page element ids (see `web/index.html`).
    const SETUP: &str = "witness-setup";
    const STATUS: &str = "witness-status";
    const PICKER: &str = "model-files";

    fn config() -> FaceLandmarkerConfig {
        let mut c = FaceLandmarkerConfig::float16_v1(ExecutionPolicy::Oracle);
        c.options.running_mode = RunningMode::Video;
        c.options.output_face_blendshapes = true;
        c
    }

    /// What the asynchronous setup tasks hand to the app. Each status line
    /// carries its own error, so one task never clears the other's.
    #[derive(Default)]
    struct Shared {
        camera: Option<BrowserCamera>,
        landmarker: Option<FaceLandmarker<'static>>,
        camera_line: String,
        models_line: String,
        changed: bool,
    }

    type SharedRef = Rc<RefCell<Shared>>;

    fn document() -> Option<web_sys::Document> {
        web_sys::window()?.document()
    }

    fn element(id: &str) -> Option<web_sys::Element> {
        document()?.get_element_by_id(id)
    }

    fn js_message(e: &JsValue) -> String {
        js_sys::Reflect::get(e, &JsValue::from_str("message"))
            .ok()
            .and_then(|m| m.as_string())
            .unwrap_or_else(|| format!("{e:?}"))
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
        let text = format!("Camera: {}\nModels: {}", s.camera_line, s.models_line);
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
    /// the page's whole life, so both layers are leaked exactly once.
    fn prepare(set: ModelSet) -> Result<FaceLandmarker<'static>, String> {
        let set: &'static ModelSet = Box::leak(Box::new(set));
        let models = DecodedModels::decode(&config(), set).map_err(|e| e.to_string())?;
        let models: &'static DecodedModels<'static> = Box::leak(Box::new(models));
        FaceLandmarker::prepare(config(), models).map_err(|e| e.to_string())
    }

    fn finish_models(shared: &SharedRef, files: Vec<(String, Vec<u8>)>) {
        let prepared = assign(files).and_then(prepare);
        update(shared, |s| match prepared {
            Ok(lm) => {
                s.models_line = format!("ready, pinned SHA-256 verified. Lane: {}", lm.policy());
                s.landmarker = Some(lm);
            }
            Err(e) => s.models_line = format!("refused. {e}"),
        });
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
        Ok(js_sys::Uint8Array::new(&buffer).to_vec())
    }

    async fn models_from_url(shared: SharedRef, base: String) {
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
        update(&shared, |s| {
            s.models_line = "verifying and preparing…".into();
        });
        finish_models(&shared, files);
    }

    async fn models_from_files(shared: SharedRef, list: web_sys::FileList) {
        update(&shared, |s| s.models_line = "reading files…".into());
        let mut files = Vec::new();
        for i in 0..list.length() {
            let Some(file) = list.get(i) else { continue };
            match JsFuture::from(file.array_buffer()).await {
                Ok(buffer) => files.push((file.name(), js_sys::Uint8Array::new(&buffer).to_vec())),
                Err(e) => {
                    let m = format!("not read. {}: {}", file.name(), js_message(&e));
                    update(&shared, |s| s.models_line = m);
                    return;
                }
            }
        }
        update(&shared, |s| {
            s.models_line = "verifying and preparing…".into();
        });
        finish_models(&shared, files);
    }

    /// The file picker: the user selects the three `.tflite` files.
    fn install_picker(shared: &SharedRef) {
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
        let on_change = Closure::<dyn FnMut()>::new(move || {
            if let Some(list) = target.files() {
                spawn_local(models_from_files(shared.clone(), list));
            }
        });
        let _ =
            input.add_event_listener_with_callback("change", on_change.as_ref().unchecked_ref());
        // The page owns the picker for its whole life.
        on_change.forget();
    }

    pub struct WebWitness {
        shared: SharedRef,
        builder: OverlayBuilder,
        camera_node: NodeHandle,
        size: (u32, u32),
        display: Option<FrameDisplay>,
        overlay: Option<OverlayScene>,
        last: Option<FaceLandmarkerResult>,
        frames: u64,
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

    fn builder(size: (u32, u32), mirror: bool) -> OverlayBuilder {
        OverlayBuilder::new(
            OverlayLayout::split(size.0, size.1, 0.4),
            BlendshapeChannels::from_config(&config().blendshapes),
        )
        .mirrored(mirror)
    }

    impl AppHandler for WebWitness {
        fn init(engine: &mut Engine, window: &dyn Window) -> Self {
            let shared: SharedRef = Rc::default();
            update(&shared, |s| {
                s.camera_line = "starting…".into();
                s.models_line = "waiting".into();
            });
            spawn_local(open_camera(shared.clone()));
            if let Some(base) = query("models") {
                spawn_local(models_from_url(shared.clone(), base));
            } else {
                update(&shared, |s| {
                    s.models_line = "select face_detector.tflite, face_landmarks_detector.tflite and face_blendshapes.tflite".into();
                });
                install_picker(&shared);
            }
            let mirror = query("mirror").as_deref() != Some("0");
            let size = window_size(window);
            let scene = engine.scene_manager.create_active();
            let camera_node = spawn_camera(scene, size);
            window.set_title("Face Landmarker witness [oracle lane: evidence, not production]");
            Self {
                shared,
                builder: builder(size, mirror),
                camera_node,
                size,
                display: None,
                overlay: None,
                last: None,
                frames: 0,
                running: false,
            }
        }

        fn update(&mut self, engine: &mut Engine, window: &dyn Window, _frame: &FrameState) {
            {
                let mut s = self.shared.borrow_mut();
                if s.changed {
                    s.changed = false;
                    render_status(&s);
                }
            }
            let Some(scene) = engine.scene_manager.active_scene_mut() else {
                return;
            };

            let size = window_size(window);
            if size != self.size {
                // Presentation only: re-lay out for the new canvas.
                self.size = size;
                self.builder = builder(size, self.builder.is_mirrored());
                scene.remove_node(self.camera_node);
                self.camera_node = spawn_camera(scene, size);
                if let (Some(overlay), Some(last)) = (self.overlay.as_mut(), self.last.as_ref()) {
                    overlay.replace(scene, &engine.assets, &self.builder.build(last));
                }
            }

            let mut state = self.shared.borrow_mut();
            let Shared {
                camera: Some(camera),
                landmarker: Some(landmarker),
                ..
            } = &mut *state
            else {
                return;
            };
            if !self.running {
                self.running = true;
                hide_setup();
            }
            let frame = match camera.capture() {
                Ok(Some(frame)) => frame,
                Ok(None) => return,
                Err(error) => {
                    log::warn!("camera: {error}");
                    return;
                }
            };
            let (width, height) = camera.size();
            if self
                .display
                .as_ref()
                .is_some_and(|display| display.size() != (width, height))
            {
                // A new resolution: the tracked ROI belongs to the old frames.
                landmarker.invalidate_tracking();
            }
            let Some(timestamp) = frame.timestamp else {
                return;
            };
            let result = match landmarker.detect_for_video(&frame.frame.as_frame(), timestamp) {
                Ok(result) => result,
                Err(error) => {
                    log::error!("landmarker: {error}");
                    return;
                }
            };
            self.frames += 1;
            if self.frames <= 5 || self.frames.is_multiple_of(30) {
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

            let rgba = camera.display_rgba();
            match self.display.as_mut() {
                None => match FrameDisplay::new(&engine.assets, width, height, rgba.to_vec()) {
                    Ok(display) => self.display = Some(display),
                    Err(error) => {
                        log::error!("display: {error}");
                        return;
                    }
                },
                Some(display) => match display.show(&engine.assets, width, height, rgba) {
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
            let built = self.builder.build(&result);
            if let Some(overlay) = self.overlay.as_mut() {
                overlay.replace(scene, &engine.assets, &built);
            } else {
                let texture = self.display.as_ref().map(FrameDisplay::texture);
                self.overlay = Some(OverlayScene::spawn(scene, &engine.assets, &built, texture));
            }
            self.last = Some(result);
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
    web::main()
}
