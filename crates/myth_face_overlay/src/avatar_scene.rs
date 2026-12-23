//! Draws the mirrored head ([`Avatar`]) in the panel, beside the camera image.
//!
//! One lit mesh per part. Vertices and normals are computed on the CPU and
//! rewritten in place for every result, so this needs no skinning, no morph
//! targets and no storage buffers and looks the same on WebGPU and WebGL2.

use std::ops::Range;

use glam::{Vec3, Vec4};
use myth_assets::{AssetServer, GeometryHandle, SceneExt};
use myth_core::NodeHandle;
use myth_resources::PhysicalMaterial;
use myth_resources::geometry::{Attribute, Geometry, IndexAttribute, VertexFormat};
use myth_scene::{Light, Scene};

use crate::avatar::{Avatar, AvatarPose, PartKind, Placement};
use crate::display::{DisplayTransform, Rect};
use crate::overlay::OverlayLayout;

/// The head lies between the panel backdrop (depth 0.5) and the panel text
/// (above 5): its centre and half its depth range in world units.
const DEPTH: (f32, f32) = (3.0, 2.0);
/// No vertex is farther than this from the model origin (centimetres).
const REACH: f32 = 25.0;
/// The room the head gets in centimetres: across, and from throat to crown.
const SIZE: [f32; 2] = [26.0, 30.0];

/// Colour (linear) and roughness of a part.
fn material(kind: PartKind) -> PhysicalMaterial {
    let (rgb, roughness) = match kind {
        PartKind::Skin => ([0.60, 0.34, 0.24], 0.55),
        PartKind::Mouth => ([0.30, 0.07, 0.07], 0.45),
        PartKind::Teeth => ([0.72, 0.68, 0.58], 0.30),
        PartKind::Sclera => ([0.80, 0.78, 0.75], 0.20),
        PartKind::Iris => ([0.10, 0.20, 0.26], 0.20),
        PartKind::Lips => ([0.46, 0.15, 0.13], 0.35),
        PartKind::Brows => ([0.12, 0.06, 0.04], 0.80),
        PartKind::Pupil => ([0.005, 0.005, 0.005], 0.10),
    };
    PhysicalMaterial::new(Vec4::new(rgb[0], rgb[1], rgb[2], 1.0)).with_roughness(roughness)
}

/// Where the head goes: as large as the person appears beside it and at the
/// same height, but never outside `region`.
#[must_use]
pub fn beside(pose: &AvatarPose, display: &DisplayTransform, region: Rect) -> Placement {
    let quad = display.quad();
    let fit = (region.width / SIZE[0]).min(region.height / SIZE[1]);
    let scale = (pose.scale * display.scale().0).min(fit);
    // The person's offset from the middle of the image, about the panel's.
    let at = display.map(pose.origin[0], pose.origin[1]);
    let from_middle = at[0] - (quad.x + quad.width / 2.0);
    let keep = |v: f32, start: f32, length: f32, half: f32| {
        let half = half.min(length / 2.0);
        v.clamp(start + half, start + length - half)
    };
    Placement {
        scale,
        origin: [
            keep(
                region.x + region.width / 2.0 + from_middle,
                region.x,
                region.width,
                scale * SIZE[0] / 2.0,
            ),
            keep(at[1], region.y, region.height, scale * SIZE[1] / 2.0),
        ],
        mirror: display.mirrored(),
    }
}

/// One part on the GPU: its buffers keep their identity, so a new expression
/// rewrites them instead of allocating new ones.
#[derive(Debug)]
struct PartMesh {
    handle: GeometryHandle,
    position: Attribute,
    normal: Attribute,
    uv: Attribute,
    indices: Option<IndexAttribute>,
    vertices: Range<usize>,
}

impl PartMesh {
    fn geometry(&self) -> Geometry {
        let mut g = Geometry::new();
        g.set_attribute("position", self.position.clone());
        g.set_attribute("normal", self.normal.clone());
        g.set_attribute("uv", self.uv.clone());
        g.index_attribute_mut().clone_from(&self.indices);
        g.compute_bounding_volume();
        g
    }
}

/// The head's meshes and lights in a scene.
#[derive(Debug)]
pub struct AvatarScene {
    parts: Vec<PartMesh>,
    nodes: Vec<NodeHandle>,
}

impl AvatarScene {
    /// Spawn the head, not shown until the first [`Self::show`]. `mirror` is
    /// fixed for its life: it decides which side of a triangle is outside.
    pub fn spawn(scene: &mut Scene, assets: &AssetServer, avatar: &Avatar, mirror: bool) -> Self {
        let mut nodes = Vec::new();
        let mut parts = Vec::new();
        for part in avatar.parts() {
            let first = part.vertices.start;
            let mut indices: Vec<u32> = avatar.indices()[part.indices.clone()]
                .iter()
                .map(|&i| (usize::from(i) - first) as u32)
                .collect();
            if mirror {
                for t in indices.as_chunks_mut::<3>().0 {
                    t.swap(1, 2);
                }
            }
            let mut indexed = Geometry::new();
            indexed.set_indices_u32(&indices);
            let n = part.vertices.len();
            let zeros = Attribute::new_planar(&vec![[0f32; 3]; n], VertexFormat::Float32x3);
            let mut mesh = PartMesh {
                handle: GeometryHandle::default(),
                position: zeros,
                normal: Attribute::new_planar(&vec![[0f32; 3]; n], VertexFormat::Float32x3),
                uv: Attribute::new_planar(&vec![[0f32; 2]; n], VertexFormat::Float32x2),
                indices: indexed.index_attribute().cloned(),
                vertices: part.vertices.clone(),
            };
            mesh.handle = assets.geometries.add(mesh.geometry());
            nodes.push(scene.spawn(mesh.handle, material(part.kind), assets));
            parts.push(mesh);
        }
        // A key light from above the camera, a weaker one from the other side.
        for (from, colour, intensity) in [
            (Vec3::new(-0.5, 0.7, 1.0), Vec3::new(1.0, 0.96, 0.90), 2.6),
            (Vec3::new(0.9, 0.1, 0.6), Vec3::new(0.75, 0.85, 1.0), 0.9),
        ] {
            let light = scene.add_light(Light::new_directional(colour, intensity));
            scene
                .edit_node(light)
                .set_position_vec(from * 100.0)
                .look_at(Vec3::ZERO);
            nodes.push(light);
        }
        Self { parts, nodes }
    }

    /// Redraw the head with its current expression, turned as `pose` says.
    pub fn show(
        &mut self,
        assets: &AssetServer,
        layout: &OverlayLayout,
        avatar: &Avatar,
        pose: &AvatarPose,
        to: Placement,
    ) {
        let (vertices, normals) = avatar.place(pose.rotation, to);
        let depth = DEPTH.1 / (REACH * to.scale.max(f32::MIN_POSITIVE));
        // Canvas pixels (y up from the top edge) to the canvas camera's world.
        let world = |v: &Vec3| {
            [
                v.x - layout.canvas_width / 2.0,
                v.y + layout.canvas_height / 2.0,
                DEPTH.0 + v.z * depth,
            ]
        };
        for mesh in &mut self.parts {
            let range = mesh.vertices.clone();
            let positions: Vec<[f32; 3]> = vertices[range.clone()].iter().map(world).collect();
            let normals: Vec<[f32; 3]> = normals[range].iter().map(Vec3::to_array).collect();
            mesh.position.update_data(&positions);
            mesh.normal.update_data(&normals);
            assets.geometries.update(mesh.handle, mesh.geometry());
        }
    }

    /// Remove the head and its lights.
    pub fn remove(self, scene: &mut Scene) {
        for n in self.nodes {
            scene.remove_node(n);
        }
    }
}
