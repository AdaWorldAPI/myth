//! **G2 visible witness** for the native Face Landmarker (EXO-640): a
//! presentation-only overlay that turns one [`FaceLandmarkerResult`] into
//! plain unlit myth geometry over the input frame.
//!
//! What it shows, over the frame:
//!
//! * the detected face bounding box (when this frame's detector produced it),
//! * the rotated ROI the landmark model cropped,
//! * all 478 landmarks: the 468 mesh points in one colour, the refined iris
//!   landmarks 468–477 in another, larger, with their contour rings,
//! * the facial contours (lips, eyes, brows, face oval) from
//!   [`myth_face_landmarker::topology`],
//! * the 52 Blendshape V2 channels as named bars in model order,
//! * presence, whether the detector ran or the face was tracked, the ROI
//!   source, and a lost / invalid state,
//! * the execution lane, taken from the result's policy. The only lane today
//!   is the **oracle** lane (EXO-630: float is evidence, not production); the
//!   label says so and never implies production.
//!
//! # Structure
//!
//! * [`overlay`] is pure: [`OverlayBuilder::build`] maps a result to
//!   [`FaceOverlay`], a list of coloured convex quads per [`LayerKind`] in
//!   canvas pixels plus the bookkeeping the tests and the status text read.
//!   It depends on nothing but `myth_face_landmarker`'s public types.
//! * [`scene`] turns a [`FaceOverlay`] into myth meshes: one triangle-list
//!   geometry and one [`UnlitMaterial`](myth_resources::material::UnlitMaterial)
//!   per layer, an orthographic canvas camera, and the frame as a textured
//!   quad. Nothing needs storage buffers, compute, skinning, morph targets or
//!   lighting, so it renders on WebGPU and on the WebGL2 downlevel tier alike.
//! * [`avatar`] is a head that mirrors the face: head pose from the landmarks,
//!   expression from the blendshapes, and a check of one against the other.
//!   [`AvatarScene`] draws it in the panel's place.
//! * [`gaze`] is where the person's eyes look, seen from the camera, from the
//!   irises and the head pose.
//! * [`playback`] is the face at the moment of a picture: it glides between the
//!   landmarker's answers, which come less often than pictures.
//! * [`display`] maps frame pixels to the displayed image quad
//!   deterministically; mirroring is a display option only.
//! * [`font`] is a 5×7 bitmap font drawn as quads, so text needs no egui and
//!   no font atlas.
//! * [`frame_source`] is the frame seam: a still image ([`StillImage`],
//!   IMAGE mode) or, in the browser, the live camera
//!   (`camera::BrowserCamera`, wasm32 only) with strictly increasing
//!   timestamps for VIDEO / LIVE_STREAM mode. [`FrameDisplay`] keeps the
//!   frame texture in step, rewriting it in place per frame.
//!
//! # Left and right
//!
//! Landmarks, contours and irises keep the landmarker's names (subject's
//! view). Mirroring the display flips x in [`DisplayTransform`] only; no side
//! is relabelled, and the status text states that the view is mirrored.
//!
//! # Blendshapes
//!
//! Channel names are resolved once, from configuration
//! ([`BlendshapeChannels`]); every frame reads the scores by index in model
//! order. [`Blendshapes::get`](myth_face_landmarker::Blendshapes::get) (a
//! linear string search) is never called.
//!
//! [`FaceLandmarkerResult`]: myth_face_landmarker::FaceLandmarkerResult

pub mod avatar;
pub mod avatar_scene;
#[cfg(target_arch = "wasm32")]
pub mod camera;
pub mod display;
pub mod font;
pub mod frame_source;
pub mod gaze;
pub mod overlay;
pub mod playback;
pub mod scene;
pub mod wire;

pub use avatar::{Avatar, AvatarError, AvatarPose, Measure, Placement};
pub use avatar_scene::{AvatarScene, beside};
#[cfg(target_arch = "wasm32")]
pub use camera::{BrowserCamera, CameraError, CameraOptions, Facing};
pub use display::{DisplayTransform, Rect};
pub use frame_source::{
    FrameSource, FrameSourceError, SourceFrame, StillImage, StreamClock, rgba_to_rgb,
};
pub use gaze::{Gaze, Place};
pub use overlay::{
    BlendshapeChannels, BlendshapeRow, FaceGraphics, FaceOverlay, Layer, LayerKind, OverlayBuilder,
    OverlayLayout, OverlayStyle, Quad, TrackingState, WitnessStatus,
};
pub use playback::FacePlayback;
pub use scene::{
    FrameDisplay, FrameDisplayError, FrameUpdate, OverlayScene, canvas_camera, frame_texture,
};
