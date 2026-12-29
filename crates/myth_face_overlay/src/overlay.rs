//! The pure overlay builder: [`FaceLandmarkerResult`] → coloured quads.
//!
//! Every primitive is a convex quad in canvas pixels (lines are thin quads,
//! points are small squares, text is runs of font cells). A layer holds the
//! quads of one colour; layers are drawn back to front in
//! [`LayerKind::ALL`] order. The scene module turns each layer into one
//! triangle-list mesh with an unlit material.

use std::sync::Arc;

use myth_face_landmarker::config::BlendshapesConfig;
use myth_face_landmarker::topology::{self, Edge, SubjectSide};
use myth_face_landmarker::{
    ExecutionPolicy, Face, FaceLandmarkerResult, FrameTimings, Landmark, NormRect, RoiSource,
};

use crate::display::{DisplayTransform, Rect};
use crate::font;

/// A convex quad in canvas pixels, corners in drawing order.
pub type Quad = [[f32; 2]; 4];

/// One overlay layer: everything of one colour at one depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayerKind {
    /// The status / blendshape panel backdrop.
    PanelBackground,
    /// The empty track behind each blendshape bar and the presence bar.
    BarTrack,
    /// The rotated ROI the landmark model cropped.
    Roi,
    /// The detector's face box (only when this frame's detector produced it).
    FaceBox,
    /// Lips, eyes, brows and face oval.
    Contours,
    /// Landmarks 0–467.
    MeshPoints,
    /// The two 4-edge iris rings.
    IrisContours,
    /// The refined iris landmarks 468–477.
    IrisPoints,
    /// Blendshape V2 score bars.
    BlendshapeBars,
    /// The presence score bar.
    PresenceBar,
    /// Status text and blendshape names/values.
    Text,
    /// The state line when the observation is valid.
    StateValid,
    /// The state line when the face is lost or the result is invalid.
    StateAlert,
    /// The execution-lane label.
    Lane,
}

impl LayerKind {
    /// Back to front.
    pub const ALL: [Self; 14] = [
        Self::PanelBackground,
        Self::BarTrack,
        Self::Roi,
        Self::FaceBox,
        Self::Contours,
        Self::MeshPoints,
        Self::IrisContours,
        Self::IrisPoints,
        Self::BlendshapeBars,
        Self::PresenceBar,
        Self::Text,
        Self::StateValid,
        Self::StateAlert,
        Self::Lane,
    ];

    /// Draw order: larger is nearer the viewer.
    #[must_use]
    pub fn depth(self) -> usize {
        Self::ALL.iter().position(|&k| k == self).unwrap_or(0)
    }

    /// Whether it lies on the face in the image, not in the panel.
    #[must_use]
    pub fn on_face(self) -> bool {
        matches!(
            self,
            Self::Roi
                | Self::FaceBox
                | Self::Contours
                | Self::MeshPoints
                | Self::IrisContours
                | Self::IrisPoints
        )
    }
}

/// Colours (linear RGBA, unlit) and stroke sizes in canvas pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayStyle {
    pub line_width: f32,
    pub box_width: f32,
    pub roi_width: f32,
    pub point_size: f32,
    pub iris_point_size: f32,
}

impl Default for OverlayStyle {
    fn default() -> Self {
        Self {
            line_width: 2.0,
            box_width: 3.0,
            roi_width: 2.0,
            point_size: 3.0,
            iris_point_size: 5.0,
        }
    }
}

impl OverlayStyle {
    /// The colour of `kind`. Overlay colours over the image are saturated
    /// primaries/secondaries so they stay distinct after any output encoding.
    #[must_use]
    pub fn color(&self, kind: LayerKind) -> [f32; 4] {
        match kind {
            LayerKind::PanelBackground => [0.02, 0.02, 0.03, 1.0],
            LayerKind::BarTrack => [0.15, 0.15, 0.15, 1.0],
            LayerKind::Roi => [1.0, 1.0, 0.0, 1.0],
            LayerKind::FaceBox | LayerKind::PresenceBar | LayerKind::StateValid => {
                [0.0, 1.0, 0.0, 1.0]
            }
            LayerKind::Contours => [1.0, 0.0, 1.0, 1.0],
            LayerKind::MeshPoints => [0.0, 1.0, 1.0, 1.0],
            LayerKind::IrisContours | LayerKind::IrisPoints | LayerKind::StateAlert => {
                [1.0, 0.0, 0.0, 1.0]
            }
            LayerKind::BlendshapeBars => [0.0, 0.0, 1.0, 1.0],
            LayerKind::Text => [1.0, 1.0, 1.0, 1.0],
            LayerKind::Lane => [1.0, 0.5, 0.0, 1.0],
        }
    }
}

/// Canvas split: the image region (left) and the panel (right).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlayLayout {
    pub canvas_width: f32,
    pub canvas_height: f32,
    pub image_region: Rect,
    pub panel: Rect,
}

impl OverlayLayout {
    /// The panel takes the right `panel_fraction` of the canvas.
    #[must_use]
    pub fn split(canvas_width: u32, canvas_height: u32, panel_fraction: f32) -> Self {
        let (w, h) = (canvas_width as f32, canvas_height as f32);
        let pw = (w * panel_fraction.clamp(0.0, 0.9)).round();
        Self {
            canvas_width: w,
            canvas_height: h,
            image_region: Rect::new(0.0, 0.0, w - pw, h),
            panel: Rect::new(w - pw, 0.0, pw, h),
        }
    }
}

/// Blendshape channel names, resolved once (cold) from configuration.
///
/// Every frame reads scores **by index in model order**; the names here label
/// the rows and are never searched.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendshapeChannels {
    names: Arc<[String]>,
}

impl BlendshapeChannels {
    /// From the landmarker's blendshape configuration (`output_names`, in
    /// model order).
    #[must_use]
    pub fn from_config(config: &BlendshapesConfig) -> Self {
        Self::from_names(&config.output_names)
    }

    #[must_use]
    pub fn from_names(names: &[String]) -> Self {
        Self {
            names: names.iter().cloned().collect(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Names in model order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

/// Whether the frame's observation can be trusted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrackingState {
    /// At least one present face with a complete, finite result.
    Valid,
    /// No face passed the presence gate.
    Lost,
    /// A face was emitted but its result is inconsistent (the reason).
    Invalid(String),
}

/// The status the panel shows, as data.
#[derive(Clone, Debug, PartialEq)]
pub struct WitnessStatus {
    /// The lane every neural stage of the frame ran on.
    pub policy: ExecutionPolicy,
    /// Upper-case lane label shown, e.g. `ORACLE`.
    pub lane_label: String,
    /// `policy.is_production()`; false for every lane today.
    pub production: bool,
    pub state: TrackingState,
    pub detector_ran: bool,
    pub faces: usize,
    /// Face 0's ROI source.
    pub roi_source: Option<RoiSource>,
    /// Face 0's presence score.
    pub presence: Option<f32>,
    /// Every text line in the panel with its layer, top to bottom.
    pub lines: Vec<(LayerKind, String)>,
}

/// The per-face drawing bookkeeping.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceGraphics {
    /// The detector box corners (canvas px), when this frame's detector made it.
    pub face_box: Option<Quad>,
    pub face_box_edges: usize,
    /// The ROI corners (canvas px): top-left, top-right, bottom-right,
    /// bottom-left of the crop (before any display mirroring).
    pub roi: Quad,
    pub roi_edges: usize,
    /// Landmarks 0–467 in canvas px.
    pub mesh_points: Vec<[f32; 2]>,
    /// Landmarks 468–477 in canvas px.
    pub iris_points: Vec<[f32; 2]>,
    pub contour_edges: usize,
    pub iris_edges: usize,
}

/// One blendshape panel row.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendshapeRow {
    /// Model output index.
    pub index: usize,
    /// The score read at `index`, when face 0 has blendshapes.
    pub score: Option<f32>,
    /// The bar track (full scale) in canvas px.
    pub track: Rect,
}

/// One frame's overlay.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceOverlay {
    pub layout: OverlayLayout,
    pub display: DisplayTransform,
    /// One per [`LayerKind`], in [`LayerKind::ALL`] order.
    pub layers: Vec<Layer>,
    pub faces: Vec<FaceGraphics>,
    pub status: WitnessStatus,
    /// One row per configured channel, in model order; none beside the head.
    pub blendshapes: Vec<BlendshapeRow>,
    pub channels: BlendshapeChannels,
}

/// The quads of one colour.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub kind: LayerKind,
    pub color: [f32; 4],
    pub quads: Vec<Quad>,
}

impl FaceOverlay {
    #[must_use]
    pub fn layer(&self, kind: LayerKind) -> &Layer {
        &self.layers[kind.depth()]
    }

    /// The front-most layer covering canvas point `(x, y)` (CPU hit test of
    /// the same quads the GPU draws).
    #[must_use]
    pub fn topmost_at(&self, x: f32, y: f32) -> Option<LayerKind> {
        self.layers
            .iter()
            .rev()
            .find(|l| l.quads.iter().any(|q| quad_contains(q, x, y)))
            .map(|l| l.kind)
    }

    /// The channel name of panel row `index`.
    #[must_use]
    pub fn blendshape_name(&self, index: usize) -> Option<&str> {
        self.channels.names().get(index).map(String::as_str)
    }
}

/// Whether the convex quad `q` contains `(x, y)` (either winding).
#[must_use]
pub fn quad_contains(quad: &Quad, x: f32, y: f32) -> bool {
    let (mut left, mut right) = (false, false);
    for i in 0..4 {
        let (from, to) = (quad[i], quad[(i + 1) % 4]);
        let cross = (to[0] - from[0]) * (y - from[1]) - (to[1] - from[1]) * (x - from[0]);
        left |= cross > 0.0;
        right |= cross < 0.0;
    }
    !(left && right)
}

fn rect_quad(r: [f32; 4]) -> Quad {
    [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]]
}

/// A line `a → b` of width `w`, extended by `w / 2` at both ends so corners close.
fn segment(a: [f32; 2], b: [f32; 2], w: f32) -> Quad {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = (dx * dx + dy * dy).sqrt();
    if len.is_nan() || len <= 1e-6 {
        return point(a, w);
    }
    let (ux, uy) = (dx / len * w / 2.0, dy / len * w / 2.0);
    let (nx, ny) = (-uy, ux);
    let a = [a[0] - ux, a[1] - uy];
    let b = [b[0] + ux, b[1] + uy];
    [
        [a[0] + nx, a[1] + ny],
        [b[0] + nx, b[1] + ny],
        [b[0] - nx, b[1] - ny],
        [a[0] - nx, a[1] - ny],
    ]
}

fn point(c: [f32; 2], s: f32) -> Quad {
    let h = s / 2.0;
    rect_quad([c[0] - h, c[1] - h, c[0] + h, c[1] + h])
}

fn finite(p: [f32; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite()
}

/// The ROI corners in frame pixels: top-left, top-right, bottom-right,
/// bottom-left of the crop. The crop's x axis is `(cos r, sin r)` in image
/// coordinates (y down), as `SubRectTransform` maps it.
#[must_use]
pub fn roi_corners_px(roi: &NormRect, frame_w: usize, frame_h: usize) -> [[f32; 2]; 4] {
    let r = roi.to_pixels(frame_w, frame_h);
    let (c, s) = (r.rotation.cos(), r.rotation.sin());
    let (hw, hh) = (r.width / 2.0, r.height / 2.0);
    let at = |u: f32, v: f32| [r.center_x + u * c - v * s, r.center_y + u * s + v * c];
    [at(-hw, -hh), at(hw, -hh), at(hw, hh), at(-hw, hh)]
}

/// Panel slots computed once from the layout.
#[derive(Clone, Debug, PartialEq)]
struct PanelGeometry {
    status_cell: f32,
    status_origin: [f32; 2],
    presence_track: Rect,
    header_y: f32,
    rows: Vec<RowSlot>,
    name_cell: f32,
}

#[derive(Clone, Debug, PartialEq)]
struct RowSlot {
    /// Name glyph rectangles, laid out once.
    name: Vec<[f32; 4]>,
    track: Rect,
    value_origin: [f32; 2],
}

/// Status text lines reserved above the blendshape list (the lane label
/// counts twice: it is drawn at double size).
const STATUS_LINES: f32 = 14.0;
/// Characters a status line may hold at the chosen size.
const STATUS_CHARS: f32 = 44.0;
/// Status lines kept above the mirrored head: lane, its meaning, state.
const AVATAR_STATUS_LINES: usize = 3;
/// Blendshape name column width in characters (longest name is 19).
const NAME_CHARS: f32 = 20.0;
/// Value column width in characters (`0.123`).
const VALUE_CHARS: f32 = 6.0;
const COLUMNS: usize = 2;
/// Narrowest blendshape bar track the name size may leave (canvas px).
const MIN_BAR: f32 = 40.0;

impl PanelGeometry {
    fn new(panel: Rect, channels: &BlendshapeChannels) -> Self {
        // Text origins are whole pixels so font cells land on the pixel grid.
        let margin = (panel.width * 0.02).max(4.0).round();
        let inner_w = (panel.width - 2.0 * margin).max(1.0);
        let status_cell = (inner_w / (STATUS_CHARS * font::ADVANCE))
            .min(panel.height * 0.4 / (STATUS_LINES * font::LINE))
            .floor()
            .max(1.0);
        let status_origin = [(panel.x + margin).round(), (panel.y + margin).round()];
        let status_bottom = status_origin[1] + STATUS_LINES * font::LINE * status_cell;
        let presence_track = Rect::new(
            panel.x + margin,
            status_bottom,
            inner_w,
            (status_cell * 4.0).max(3.0),
        );
        let header_y = (presence_track.y + presence_track.height + status_cell * 3.0).round();
        let list_top = header_y + font::LINE * status_cell;
        let per_column = channels.len().div_ceil(COLUMNS).max(1);
        let row_h = ((panel.y + panel.height - margin - list_top) / per_column as f32).max(1.0);
        let col_w = inner_w / COLUMNS as f32;
        // Half-pixel steps: names stay legible in a narrow column.
        let name_cell = ((row_h * 0.75 / font::GLYPH_H as f32)
            .min((col_w - MIN_BAR - margin) / ((NAME_CHARS + VALUE_CHARS) * font::ADVANCE))
            * 2.0)
            .floor()
            .max(2.0)
            / 2.0;
        let rows = channels
            .names()
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let (col, row) = (i / per_column, i % per_column);
                let x = (panel.x + margin + col as f32 * col_w).round();
                let y = list_top + row as f32 * row_h;
                let text_y = (y + (row_h - font::GLYPH_H as f32 * name_cell) / 2.0).round();
                let mut name = Vec::new();
                font::layout_text(n, x, text_y, name_cell, &mut name);
                let name_w = NAME_CHARS * font::ADVANCE * name_cell;
                let value_w = VALUE_CHARS * font::ADVANCE * name_cell;
                let bar_h = (row_h * 0.6).max(2.0);
                let track = Rect::new(
                    x + name_w,
                    y + (row_h - bar_h) / 2.0,
                    (col_w - name_w - value_w - margin).max(2.0),
                    bar_h,
                );
                RowSlot {
                    name,
                    value_origin: [(track.x + track.width + name_cell * 2.0).round(), text_y],
                    track,
                }
            })
            .collect();
        Self {
            status_cell,
            status_origin,
            presence_track,
            header_y,
            rows,
            name_cell,
        }
    }
}

/// Builds a [`FaceOverlay`] per frame. Everything that does not depend on the
/// frame (topology, channel names and their glyphs, panel slots) is resolved
/// once in [`OverlayBuilder::new`].
#[derive(Clone, Debug)]
pub struct OverlayBuilder {
    layout: OverlayLayout,
    style: OverlayStyle,
    mirror: bool,
    channels: BlendshapeChannels,
    contours: Vec<Edge>,
    panel: PanelGeometry,
}

impl OverlayBuilder {
    #[must_use]
    pub fn new(layout: OverlayLayout, channels: BlendshapeChannels) -> Self {
        Self {
            panel: PanelGeometry::new(layout.panel, &channels),
            layout,
            style: OverlayStyle::default(),
            mirror: false,
            channels,
            contours: topology::contours(),
        }
    }

    #[must_use]
    pub fn with_style(mut self, style: OverlayStyle) -> Self {
        self.style = style;
        self
    }

    /// Mirror the displayed frame (selfie view). Display only: no side is
    /// relabelled.
    #[must_use]
    pub fn mirrored(mut self, mirror: bool) -> Self {
        self.mirror = mirror;
        self
    }

    #[must_use]
    pub fn is_mirrored(&self) -> bool {
        self.mirror
    }

    #[must_use]
    pub fn layout(&self) -> &OverlayLayout {
        &self.layout
    }

    #[must_use]
    pub fn style(&self) -> &OverlayStyle {
        &self.style
    }

    #[must_use]
    pub fn channels(&self) -> &BlendshapeChannels {
        &self.channels
    }

    /// How a `frame_width × frame_height` frame is displayed.
    #[must_use]
    pub fn display(&self, frame_width: usize, frame_height: usize) -> DisplayTransform {
        DisplayTransform::fit(
            frame_width,
            frame_height,
            self.layout.image_region,
            self.mirror,
        )
    }

    /// The overlay of one result.
    #[must_use]
    pub fn build(&self, result: &FaceLandmarkerResult) -> FaceOverlay {
        self.build_panel(result, None)
    }

    /// The overlay of one result with room for the mirrored head: the panel
    /// shows the lane, the state and `lines`, and no blendshape rows.
    #[must_use]
    pub fn build_avatar(&self, result: &FaceLandmarkerResult, lines: &[String]) -> FaceOverlay {
        self.build_panel(result, Some(lines))
    }

    /// The overlay of one result without anything of the panel: for a page that
    /// shows the numbers itself.
    #[must_use]
    pub fn build_face(&self, result: &FaceLandmarkerResult) -> FaceOverlay {
        let mut overlay = self.build_avatar(result, &[]);
        for layer in overlay.layers.iter_mut().filter(|l| !l.kind.on_face()) {
            layer.quads.clear();
        }
        overlay
    }

    /// The panel below `lines` text lines of [`Self::build_avatar`].
    #[must_use]
    pub fn avatar_region(&self, lines: usize) -> Rect {
        let p = self.layout.panel;
        // The lane name is drawn at double size.
        let text = (AVATAR_STATUS_LINES + 1 + lines) as f32 * font::LINE * self.panel.status_cell;
        let top = (self.panel.status_origin[1] + text).min(p.y + p.height / 2.0);
        Rect::new(p.x, top, p.width, p.y + p.height - top)
    }

    fn build_panel(&self, result: &FaceLandmarkerResult, avatar: Option<&[String]>) -> FaceOverlay {
        let display = self.display(result.image_width, result.image_height);
        let mut q: Vec<Vec<Quad>> = vec![Vec::new(); LayerKind::ALL.len()];
        let push = |q: &mut Vec<Vec<Quad>>, k: LayerKind, quad: Quad| q[k.depth()].push(quad);

        // Panel backdrop.
        push(
            &mut q,
            LayerKind::PanelBackground,
            rect_quad(rect_edges(self.layout.panel)),
        );

        let faces: Vec<FaceGraphics> = result
            .faces
            .iter()
            .map(|f| self.draw_face(f, &display, &mut q))
            .collect();

        let state = self.state(result);
        let mut status = Self::status(result, state, &display);
        if let Some(lines) = avatar {
            status.lines.truncate(AVATAR_STATUS_LINES);
            let lines = lines.iter().cloned().map(|l| (LayerKind::Text, l));
            status.lines.extend(lines);
            // A close face's ROI reaches past the image, across the head.
            q[LayerKind::Roi.depth()].clear();
        }
        self.draw_status(&status, &mut q);
        let blendshapes = if avatar.is_some() {
            Vec::new()
        } else {
            self.draw_scores(result, &status, &mut q)
        };

        let layers = LayerKind::ALL
            .iter()
            .zip(q)
            .map(|(&kind, quads)| Layer {
                kind,
                color: self.style.color(kind),
                quads,
            })
            .collect();
        FaceOverlay {
            layout: self.layout,
            display,
            layers,
            faces,
            status,
            blendshapes,
            channels: self.channels.clone(),
        }
    }

    /// The presence bar and the blendshape rows.
    fn draw_scores(
        &self,
        result: &FaceLandmarkerResult,
        status: &WitnessStatus,
        q: &mut Vec<Vec<Quad>>,
    ) -> Vec<BlendshapeRow> {
        let push = |q: &mut Vec<Vec<Quad>>, k: LayerKind, quad: Quad| q[k.depth()].push(quad);

        // Presence bar.
        let pt = self.panel.presence_track;
        push(q, LayerKind::BarTrack, rect_quad(rect_edges(pt)));
        if let Some(p) = status.presence.filter(|p| p.is_finite()) {
            let w = pt.width * p.clamp(0.0, 1.0);
            if w > 0.0 {
                push(
                    q,
                    LayerKind::PresenceBar,
                    rect_quad([pt.x, pt.y, pt.x + w, pt.y + pt.height]),
                );
            }
        }

        // Blendshape panel, positional in model order.
        let scores = result
            .faces
            .first()
            .and_then(|f| f.blendshapes.as_ref())
            .map(myth_face_landmarker::Blendshapes::scores)
            .filter(|s| s.len() == self.channels.len());
        let mut text = Vec::new();
        font::layout_text(
            "BLENDSHAPE V2 - MODEL ORDER",
            self.panel.status_origin[0],
            self.panel.header_y,
            self.panel.status_cell,
            &mut text,
        );
        let mut rows = Vec::with_capacity(self.panel.rows.len());
        for (i, slot) in self.panel.rows.iter().enumerate() {
            text.extend_from_slice(&slot.name);
            push(q, LayerKind::BarTrack, rect_quad(rect_edges(slot.track)));
            let score = scores.map(|s| s[i]);
            if let Some(s) = score {
                let t = slot.track;
                let w = t.width
                    * if s.is_finite() {
                        s.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                if w > 0.0 {
                    push(
                        q,
                        LayerKind::BlendshapeBars,
                        rect_quad([t.x, t.y, t.x + w, t.y + t.height]),
                    );
                }
                font::layout_text(
                    &format!("{s:.3}"),
                    slot.value_origin[0],
                    slot.value_origin[1],
                    self.panel.name_cell,
                    &mut text,
                );
            }
            rows.push(BlendshapeRow {
                index: i,
                score,
                track: slot.track,
            });
        }
        q[LayerKind::Text.depth()].extend(text.into_iter().map(rect_quad));
        rows
    }

    fn draw_face(&self, f: &Face, display: &DisplayTransform, q: &mut [Vec<Quad>]) -> FaceGraphics {
        let s = &self.style;
        let (fw, fh) = display.frame_size();
        let map_lm = |l: &Landmark| display.map_normalized(l.x, l.y);

        // ROI: four rotated edges.
        let roi_px = roi_corners_px(&f.roi, fw, fh);
        let roi = roi_px.map(|p| display.map(p[0], p[1]));
        let mut roi_edges = 0;
        if roi.iter().all(|&p| finite(p)) {
            for i in 0..4 {
                q[LayerKind::Roi.depth()].push(segment(roi[i], roi[(i + 1) % 4], s.roi_width));
                roi_edges += 1;
            }
        }

        // Detector box: four axis-aligned edges in frame space.
        let face_box = f.detection.as_ref().map(|d| {
            [
                display.map_normalized(d.xmin, d.ymin),
                display.map_normalized(d.xmin + d.width, d.ymin),
                display.map_normalized(d.xmin + d.width, d.ymin + d.height),
                display.map_normalized(d.xmin, d.ymin + d.height),
            ]
        });
        let mut face_box_edges = 0;
        if let Some(b) = face_box.filter(|b| b.iter().all(|&p| finite(p))) {
            for i in 0..4 {
                q[LayerKind::FaceBox.depth()].push(segment(b[i], b[(i + 1) % 4], s.box_width));
                face_box_edges += 1;
            }
        }

        let pts: Vec<[f32; 2]> = f.landmarks.iter().map(map_lm).collect();
        let at = |i: u16| pts.get(usize::from(i)).copied().filter(|&p| finite(p));

        let mut contour_edges = 0;
        for &(a, b) in &self.contours {
            if let (Some(a), Some(b)) = (at(a), at(b)) {
                q[LayerKind::Contours.depth()].push(segment(a, b, s.line_width));
                contour_edges += 1;
            }
        }
        let mut iris_edges = 0;
        for side in [SubjectSide::Right, SubjectSide::Left] {
            for &(a, b) in topology::iris_edges(side) {
                if let (Some(a), Some(b)) = (at(a), at(b)) {
                    q[LayerKind::IrisContours.depth()].push(segment(a, b, s.line_width));
                    iris_edges += 1;
                }
            }
        }

        let mesh_n = topology::MESH_LANDMARKS.min(pts.len());
        let mesh_points: Vec<[f32; 2]> = pts[..mesh_n]
            .iter()
            .copied()
            .filter(|&p| finite(p))
            .collect();
        for &p in &mesh_points {
            q[LayerKind::MeshPoints.depth()].push(point(p, s.point_size));
        }
        let iris_points: Vec<[f32; 2]> = pts
            .get(topology::MESH_LANDMARKS..topology::MESH_WITH_IRIS_LANDMARKS.min(pts.len()))
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(|&p| finite(p))
            .collect();
        for &p in &iris_points {
            q[LayerKind::IrisPoints.depth()].push(point(p, s.iris_point_size));
        }

        FaceGraphics {
            face_box,
            face_box_edges,
            roi,
            roi_edges,
            mesh_points,
            iris_points,
            contour_edges,
            iris_edges,
        }
    }

    fn state(&self, result: &FaceLandmarkerResult) -> TrackingState {
        if result.faces.is_empty() {
            return TrackingState::Lost;
        }
        for (k, f) in result.faces.iter().enumerate() {
            let reason = if f.landmarks.len() != topology::MESH_WITH_IRIS_LANDMARKS {
                Some(format!(
                    "FACE {k}: {} LANDMARKS, NOT {}",
                    f.landmarks.len(),
                    topology::MESH_WITH_IRIS_LANDMARKS
                ))
            } else if f
                .landmarks
                .iter()
                .any(|l| !(l.x.is_finite() && l.y.is_finite() && l.z.is_finite()))
            {
                Some(format!("FACE {k}: NON-FINITE LANDMARK"))
            } else if !f.roi.is_valid() {
                Some(format!("FACE {k}: ROI NOT CROPPABLE"))
            } else if !f.presence.is_finite() {
                Some(format!("FACE {k}: PRESENCE NOT FINITE"))
            } else if f.roi_source == RoiSource::Detection && f.detection.is_none() {
                Some(format!("FACE {k}: DETECTION ROI WITHOUT DETECTION"))
            } else {
                f.blendshapes
                    .as_ref()
                    .filter(|b| b.scores().len() != self.channels.len())
                    .map(|b| {
                        format!(
                            "FACE {k}: {} BLENDSHAPES, NOT {}",
                            b.scores().len(),
                            self.channels.len()
                        )
                    })
            };
            if let Some(r) = reason {
                return TrackingState::Invalid(r);
            }
        }
        TrackingState::Valid
    }

    fn status(
        result: &FaceLandmarkerResult,
        state: TrackingState,
        display: &DisplayTransform,
    ) -> WitnessStatus {
        let policy = result.policy();
        let production = policy.is_production();
        let lane_label = policy.label().to_ascii_uppercase();
        let face0 = result.faces.first();
        let mut lines = vec![
            (LayerKind::Lane, format!("LANE: {lane_label}")),
            (
                LayerKind::Lane,
                if production {
                    "ADMITTED PRODUCTION LANE".to_owned()
                } else {
                    "EVIDENCE, NOT PRODUCTION (EXO-630)".to_owned()
                },
            ),
        ];
        lines.push(match &state {
            TrackingState::Valid => (LayerKind::StateValid, "STATE: VALID".to_owned()),
            TrackingState::Lost => (
                LayerKind::StateAlert,
                if result.detector_ran {
                    "STATE: LOST - NO FACE PRESENT".to_owned()
                } else {
                    "STATE: LOST - TRACKED FACE GONE".to_owned()
                },
            ),
            TrackingState::Invalid(r) => (LayerKind::StateAlert, format!("STATE: INVALID - {r}")),
        });
        lines.push((
            LayerKind::Text,
            format!(
                "FACES {}  FRAME {}X{}",
                result.faces.len(),
                result.image_width,
                result.image_height
            ),
        ));
        lines.push((
            LayerKind::Text,
            if result.detector_ran {
                "DETECTOR: RAN THIS FRAME".to_owned()
            } else {
                "DETECTOR: SKIPPED - FACE TRACKED".to_owned()
            },
        ));
        lines.push((
            LayerKind::Text,
            match face0.map(|f| f.roi_source) {
                Some(RoiSource::Detection) => "ROI SOURCE: DETECTION".to_owned(),
                Some(RoiSource::Tracking) => "ROI SOURCE: TRACKING (PREV LANDMARKS)".to_owned(),
                None => "ROI SOURCE: -".to_owned(),
            },
        ));
        lines.push((
            LayerKind::Text,
            match face0 {
                Some(f) => format!("PRESENCE {:.5}", f.presence),
                None => "PRESENCE -".to_owned(),
            },
        ));
        if let Some(t) = face0.and_then(|f| f.tongue_out) {
            lines.push((LayerKind::Text, format!("TONGUE OUT {t:.4}")));
        }
        let t: &FrameTimings = &result.timings;
        lines.push((
            LayerKind::Text,
            format!("NS PRE {} DET {}", t.preprocess_ns, t.detection_ns),
        ));
        lines.push((
            LayerKind::Text,
            format!("NS LM {} BS {}", t.landmarks_ns, t.blendshapes_ns),
        ));
        lines.push((LayerKind::Text, format!("NS TOTAL {}", t.total_ns)));
        if let Some(ts) = result.timestamp {
            lines.push((LayerKind::Text, format!("TIMESTAMP {} NS", ts.ns())));
        }
        if display.mirrored() {
            lines.push((
                LayerKind::Text,
                "DISPLAY MIRRORED - SIDES NOT RELABELLED".to_owned(),
            ));
        }
        WitnessStatus {
            policy,
            lane_label,
            production,
            state,
            detector_ran: result.detector_ran,
            faces: result.faces.len(),
            roi_source: face0.map(|f| f.roi_source),
            presence: face0.map(|f| f.presence),
            lines,
        }
    }

    fn draw_status(&self, status: &WitnessStatus, q: &mut [Vec<Quad>]) {
        let c = self.panel.status_cell;
        let [x, mut y] = self.panel.status_origin;
        for (i, (kind, line)) in status.lines.iter().enumerate() {
            // The lane name is drawn at double size.
            let cell = if i == 0 { 2.0 * c } else { c };
            let mut rects = Vec::new();
            font::layout_text(line, x, y, cell, &mut rects);
            q[kind.depth()].extend(rects.into_iter().map(rect_quad));
            y += font::LINE * cell;
        }
    }
}

fn rect_edges(r: Rect) -> [f32; 4] {
    [r.x, r.y, r.x + r.width, r.y + r.height]
}
