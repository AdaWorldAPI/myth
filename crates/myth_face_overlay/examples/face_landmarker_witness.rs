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
//! On the web this example does not run yet: a browser build needs the user
//! to provide the model files and the image (file input or URL), which is not
//! wired up in this round. The rendering path itself is exercised on WebGL2
//! and WebGPU by `tests/overlay_browser.rs`.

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

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    native::main();
}

#[cfg(target_arch = "wasm32")]
fn main() {
    // A web build would take the model files and the image from the user
    // (file input or URL); nothing is bundled. Not wired up in this round.
}
