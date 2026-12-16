//! [`FaceOverlay`] → myth scene: one unlit triangle-list mesh per layer, the
//! frame as a textured quad, and an orthographic camera that maps one world
//! unit to one canvas pixel.
//!
//! # Why this renders on the WebGL2 downlevel tier
//!
//! Every mesh is a plain indexed `TriangleList` with `position`, `normal`
//! and `uv` vertex attributes and an [`UnlitMaterial`] (a uniform colour, an
//! optional 2D texture). There are no line or point primitives (whose width
//! the GL backend cannot widen), no storage buffers, no compute, no skinning,
//! no morph targets, no lights and no gizmo helpers. Depth order comes from
//! each layer's z, so no blending or sorting is needed.
//!
//! # Ownership
//!
//! The overlay is presentation only: it owns nothing but its own disposable
//! meshes. [`OverlayScene::replace`] drops the previous frame's meshes and
//! spawns the new ones; no geometry is retained or deformed across frames.

use glam::{Affine3A, Vec3, Vec4};
use myth_assets::{AssetServer, SceneExt};
use myth_core::NodeHandle;
use myth_resources::geometry::{Attribute, Geometry, VertexFormat};
use myth_resources::image::{ImageDimension, PixelFormat};
use myth_resources::{
    AntiAliasingMode, ColorSpace, Image, Texture, TextureHandle, TextureSampler, UnlitMaterial,
};
use myth_scene::{Camera, Scene};

use crate::display::Rect;
use crate::overlay::{FaceOverlay, Layer, LayerKind, OverlayLayout, Quad};

/// Camera distance from the canvas plane.
const CAMERA_Z: f32 = 100.0;
/// Depth step between layers (world units).
const LAYER_DZ: f32 = 0.5;

/// An orthographic camera over a `width × height` canvas, one world unit per
/// pixel, and its world transform. Anti-aliasing is off so strokes keep their
/// exact colour.
#[must_use]
pub fn canvas_camera(width: u32, height: u32) -> (Camera, Affine3A) {
    let (w, h) = (width.max(1) as f32, height.max(1) as f32);
    let mut camera = Camera::new_orthographic(h / 2.0, w / h, 0.1, 1000.0);
    camera.set_viewport_size(w, h);
    camera.set_aa_mode(AntiAliasingMode::None);
    let transform = Affine3A::from_translation(Vec3::new(0.0, 0.0, CAMERA_Z));
    camera.update_view_projection(&transform);
    (camera, transform)
}

/// Upload an RGBA8 frame (rows top to bottom) as an sRGB display texture.
///
/// The image is dynamic: a later camera source updates the same texture with
/// [`AssetServer::update_dynamic_texture`] instead of creating a new one.
#[must_use]
pub fn frame_texture(
    assets: &AssetServer,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
) -> TextureHandle {
    let image = Image::new_dynamic(
        width,
        height,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        rgba,
    );
    let mut texture = Texture::new_2d(Some("face-witness-frame"), assets.images.add(image));
    texture.color_space = ColorSpace::Srgb;
    texture.sampler = TextureSampler::LINEAR_CLAMP;
    assets.textures.add(texture)
}

/// The live frame on screen: one dynamic RGBA8 texture, rewritten in place
/// for every new frame of the same size (the renderer re-uploads it when its
/// version advances) and replaced only when the frame size changes.
#[derive(Debug)]
pub struct FrameDisplay {
    texture: TextureHandle,
    width: u32,
    height: u32,
}

/// Why a frame could not be shown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameDisplayError {
    /// `rgba` is not `width · height · 4` bytes.
    Size { expected: usize, got: usize },
    /// The asset server refused the in-place update.
    Update(String),
}

impl std::fmt::Display for FrameDisplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Size { expected, got } => {
                write!(f, "frame is {got} bytes, expected {expected}")
            }
            Self::Update(m) => write!(f, "texture update refused: {m}"),
        }
    }
}

impl std::error::Error for FrameDisplayError {}

/// Whether [`FrameDisplay::show`] kept the texture or made a new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameUpdate {
    /// Same size: the texture was rewritten in place.
    InPlace,
    /// New size: a new texture was created; hand it to
    /// [`OverlayScene::set_frame`].
    Replaced,
}

fn rgba_len(width: u32, height: u32) -> usize {
    width as usize * height as usize * 4
}

impl FrameDisplay {
    /// A display texture holding `rgba` (`width × height`, rows top to bottom).
    pub fn new(
        assets: &AssetServer,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> Result<Self, FrameDisplayError> {
        let expected = rgba_len(width, height);
        if rgba.len() != expected || expected == 0 {
            return Err(FrameDisplayError::Size {
                expected,
                got: rgba.len(),
            });
        }
        Ok(Self {
            texture: frame_texture(assets, width, height, rgba),
            width,
            height,
        })
    }

    /// Show the next frame.
    pub fn show(
        &mut self,
        assets: &AssetServer,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<FrameUpdate, FrameDisplayError> {
        let expected = rgba_len(width, height);
        if rgba.len() != expected || expected == 0 {
            return Err(FrameDisplayError::Size {
                expected,
                got: rgba.len(),
            });
        }
        if (width, height) == (self.width, self.height) {
            assets
                .update_dynamic_texture(self.texture, rgba)
                .map_err(|e| FrameDisplayError::Update(e.to_string()))?;
            return Ok(FrameUpdate::InPlace);
        }
        *self = Self::new(assets, width, height, rgba.to_vec())?;
        Ok(FrameUpdate::Replaced)
    }

    #[must_use]
    pub fn texture(&self) -> TextureHandle {
        self.texture
    }

    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// Canvas pixel → world position on the canvas plane.
fn world(layout: &OverlayLayout, p: [f32; 2], z: f32) -> [f32; 3] {
    [
        p[0] - layout.canvas_width / 2.0,
        layout.canvas_height / 2.0 - p[1],
        z,
    ]
}

/// One triangle-list geometry from quads (two triangles each, wound
/// counter-clockwise as seen by the camera). `uvs` gives per-quad corner
/// texture coordinates; `None` uses zeros.
fn quads_geometry(
    layout: &OverlayLayout,
    quads: &[Quad],
    uvs: Option<&[[f32; 2]; 4]>,
    z: f32,
) -> Geometry {
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(quads.len() * 4);
    let mut tex: Vec<[f32; 2]> = Vec::with_capacity(quads.len() * 4);
    let mut indices: Vec<u32> = Vec::with_capacity(quads.len() * 6);
    for q in quads {
        let w = q.map(|p| world(layout, p, z));
        // Signed area in world (y up): positive is counter-clockwise.
        let area: f32 = (0..4)
            .map(|i| {
                let (a, b) = (w[i], w[(i + 1) % 4]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum();
        let order: [usize; 4] = if area >= 0.0 {
            [0, 1, 2, 3]
        } else {
            [0, 3, 2, 1]
        };
        let base = positions.len() as u32;
        for &i in &order {
            positions.push(w[i]);
            tex.push(uvs.map_or([0.0, 0.0], |u| u[i]));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let normals = vec![[0.0f32, 0.0, 1.0]; positions.len()];
    let mut g = Geometry::new();
    g.set_attribute(
        "position",
        Attribute::new_planar(&positions, VertexFormat::Float32x3),
    );
    g.set_attribute(
        "normal",
        Attribute::new_planar(&normals, VertexFormat::Float32x3),
    );
    g.set_attribute("uv", Attribute::new_planar(&tex, VertexFormat::Float32x2));
    g.set_indices_u32(&indices);
    g.compute_bounding_volume();
    g
}

/// The geometry of one layer at its depth, `None` when it is empty.
#[must_use]
pub fn layer_geometry(layout: &OverlayLayout, layer: &Layer) -> Option<Geometry> {
    if layer.quads.is_empty() {
        return None;
    }
    let z = (layer.kind.depth() + 1) as f32 * LAYER_DZ;
    Some(quads_geometry(layout, &layer.quads, None, z))
}

/// The frame quad (z = 0) with texture coordinates from the display transform.
#[must_use]
pub fn image_geometry(layout: &OverlayLayout, quad: Rect, uv: [[f32; 2]; 4]) -> Geometry {
    quads_geometry(layout, &[quad.corners()], Some(&uv), 0.0)
}

/// The meshes of one overlay in a scene.
#[derive(Debug)]
pub struct OverlayScene {
    frame: Option<TextureHandle>,
    nodes: Vec<NodeHandle>,
}

impl OverlayScene {
    /// Spawn `overlay` (and the frame quad when `frame` is given) into `scene`.
    pub fn spawn(
        scene: &mut Scene,
        assets: &AssetServer,
        overlay: &FaceOverlay,
        frame: Option<TextureHandle>,
    ) -> Self {
        let mut s = Self {
            frame,
            nodes: Vec::new(),
        };
        s.spawn_meshes(scene, assets, overlay);
        s
    }

    fn spawn_meshes(&mut self, scene: &mut Scene, assets: &AssetServer, overlay: &FaceOverlay) {
        let layout = &overlay.layout;
        if let Some(tex) = self.frame {
            let d = overlay.display;
            let g = image_geometry(layout, d.quad(), d.uv_corners());
            let material = UnlitMaterial::new(Vec4::ONE).with_map(tex);
            self.nodes.push(scene.spawn(g, material, assets));
        }
        for kind in LayerKind::ALL {
            let layer = overlay.layer(kind);
            if let Some(g) = layer_geometry(layout, layer) {
                let material = UnlitMaterial::new(Vec4::from_array(layer.color));
                self.nodes.push(scene.spawn(g, material, assets));
            }
        }
    }

    /// Use `frame` for the frame quad from the next [`replace`](Self::replace)
    /// on (after [`FrameUpdate::Replaced`]).
    pub fn set_frame(&mut self, frame: Option<TextureHandle>) {
        self.frame = frame;
    }

    /// Replace the previous overlay with `overlay` (same frame texture).
    pub fn replace(&mut self, scene: &mut Scene, assets: &AssetServer, overlay: &FaceOverlay) {
        for n in self.nodes.drain(..) {
            scene.remove_node(n);
        }
        self.spawn_meshes(scene, assets, overlay);
    }

    /// Remove every mesh of the overlay.
    pub fn remove(mut self, scene: &mut Scene) {
        for n in self.nodes.drain(..) {
            scene.remove_node(n);
        }
    }

    /// The mesh nodes (frame quad first when present, then non-empty layers
    /// back to front).
    #[must_use]
    pub fn nodes(&self) -> &[NodeHandle] {
        &self.nodes
    }
}

#[cfg(test)]
mod tests {
    // Exact float comparison is the point; short names mirror the geometry.
    #![allow(clippy::float_cmp, clippy::many_single_char_names)]
    use super::*;

    #[test]
    fn quads_become_counter_clockwise_world_triangles() {
        let layout = OverlayLayout::split(100, 50, 0.0);
        // A canvas-space quad listed clockwise on screen (y down).
        let q: Quad = [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]];
        let g = quads_geometry(&layout, &[q], None, 1.0);
        let pos = g.get_attribute("position").unwrap();
        assert_eq!(pos.count, 4);
        let p = positions(pos.data.as_ref().unwrap());
        // Canvas (10, 10) is world (-40, 15).
        assert_eq!(p[0], [-40.0, 15.0, 1.0]);
        let area: f32 = (0..4)
            .map(|i| {
                let (a, b) = (p[i], p[(i + 1) % 4]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum();
        assert!(area > 0.0);
        assert_eq!(g.index_attribute().unwrap().count, 6);
    }

    #[test]
    fn frame_display_updates_in_place_and_replaces_on_resize() {
        let assets = AssetServer::new();
        let mut d = FrameDisplay::new(&assets, 2, 1, vec![9; 8]).unwrap();
        let first = d.texture();
        assert_eq!(
            d.show(&assets, 2, 1, &[1, 2, 3, 255, 4, 5, 6, 255]),
            Ok(FrameUpdate::InPlace)
        );
        assert_eq!(d.texture(), first);
        let image = assets.textures.get(first).unwrap().image;
        let data = assets.images.get(image).unwrap();
        assert!(data.is_dynamic());
        assert_eq!(
            data.with_data(<[u8]>::to_vec).unwrap(),
            vec![1, 2, 3, 255, 4, 5, 6, 255]
        );
        assert_eq!(d.show(&assets, 1, 1, &[7; 4]), Ok(FrameUpdate::Replaced));
        assert_ne!(d.texture(), first);
        assert_eq!(d.size(), (1, 1));
        assert_eq!(
            d.show(&assets, 1, 1, &[7; 3]),
            Err(FrameDisplayError::Size {
                expected: 4,
                got: 3
            })
        );
        assert!(FrameDisplay::new(&assets, 0, 1, Vec::new()).is_err());
    }

    fn positions(b: &[u8]) -> Vec<[f32; 3]> {
        assert_eq!(b.len() % 12, 0);
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect::<Vec<f32>>()
            .as_chunks::<3>()
            .0
            .to_vec()
    }
}
