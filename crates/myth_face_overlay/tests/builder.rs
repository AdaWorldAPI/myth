//! The overlay builder on scripted results (no models, no GPU).

// Exact float comparison is the point; short names mirror the geometry
// notation (tl, tr, b, d, o, …).
#![allow(clippy::float_cmp, clippy::many_single_char_names)]

mod common;

use common::{FRAME_H, FRAME_W, PRESENCE, ROI_ROTATION, score};
use glam::Quat;
use myth_face_landmarker::config::{BLENDSHAPE_NAMES, BlendshapesConfig};
use myth_face_landmarker::topology::{self, MESH_LANDMARKS, MESH_WITH_IRIS_LANDMARKS};
use myth_face_landmarker::{Blendshapes, ExecutionPolicy, RoiSource};
use myth_face_overlay::{
    AvatarPose, BlendshapeChannels, BlendshapeRow, FaceOverlay, LayerKind, OverlayBuilder,
    OverlayLayout, Rect, TrackingState, beside,
};

const CANVAS_W: u32 = 1000;
const CANVAS_H: u32 = 500;

fn builder() -> OverlayBuilder {
    OverlayBuilder::new(
        OverlayLayout::split(CANVAS_W, CANVAS_H, 0.4),
        BlendshapeChannels::from_config(&BlendshapesConfig::float16_v1()),
    )
}

fn count(o: &FaceOverlay, k: LayerKind) -> usize {
    o.layer(k).quads.len()
}

fn line(o: &FaceOverlay, needle: &str) -> Option<(LayerKind, String)> {
    o.status
        .lines
        .iter()
        .find(|(_, l)| l.contains(needle))
        .cloned()
}

fn near(a: [f32; 2], b: [f32; 2]) -> bool {
    (a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3
}

#[test]
fn every_element_is_drawn_with_the_topology_counts() {
    let o = builder().build(&common::detected());
    assert_eq!(o.faces.len(), 1);
    let f = &o.faces[0];
    // Box: 4 edges; ROI: 4 rotated edges.
    assert_eq!((f.face_box_edges, count(&o, LayerKind::FaceBox)), (4, 4));
    assert_eq!((f.roi_edges, count(&o, LayerKind::Roi)), (4, 4));
    // All 478 landmarks: 468 mesh + 10 iris, each in its own layer.
    assert_eq!(f.mesh_points.len(), MESH_LANDMARKS);
    assert_eq!(f.iris_points.len(), 10);
    assert_eq!(
        f.mesh_points.len() + f.iris_points.len(),
        MESH_WITH_IRIS_LANDMARKS
    );
    assert_eq!(count(&o, LayerKind::MeshPoints), 468);
    assert_eq!(count(&o, LayerKind::IrisPoints), 10);
    // Contours: lips + eyes + brows + oval exactly as the topology lists them.
    let contour_edges = topology::LIPS.len()
        + topology::LEFT_EYE.len()
        + topology::RIGHT_EYE.len()
        + topology::LEFT_EYEBROW.len()
        + topology::RIGHT_EYEBROW.len()
        + topology::FACE_OVAL.len();
    assert_eq!(contour_edges, 124);
    assert_eq!(topology::contours().len(), contour_edges);
    assert_eq!(f.contour_edges, contour_edges);
    assert_eq!(count(&o, LayerKind::Contours), contour_edges);
    // Iris rings: 4 + 4 edges.
    assert_eq!(f.iris_edges, 8);
    assert_eq!(count(&o, LayerKind::IrisContours), 8);
}

#[test]
fn the_roi_is_drawn_rotated_by_the_roi_rotation() {
    let b = builder();
    let o = b.build(&common::detected());
    let d = b.display(FRAME_W, FRAME_H);
    let (sx, sy) = d.scale();
    assert_eq!(sx, sy);
    let [tl, tr, br, bl] = o.faces[0].roi;
    let angle = (tr[1] - tl[1]).atan2(tr[0] - tl[0]);
    assert!((angle - ROI_ROTATION).abs() < 1e-4, "{angle}");
    let down = (bl[1] - tl[1]).atan2(bl[0] - tl[0]);
    assert!((down - (ROI_ROTATION + std::f32::consts::FRAC_PI_2)).abs() < 1e-4);
    let len = |a: [f32; 2], b: [f32; 2]| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
    let roi = common::roi();
    assert!((len(tl, tr) - roi.width * FRAME_W as f32 * sx).abs() < 1e-2);
    assert!((len(tl, bl) - roi.height * FRAME_H as f32 * sy).abs() < 1e-2);
    // Centred on the ROI centre.
    let c = [f32::midpoint(tl[0], br[0]), f32::midpoint(tl[1], br[1])];
    assert!(near(c, d.map_normalized(0.5, 0.5)));
}

#[test]
fn frame_pixels_map_onto_the_displayed_image_quad() {
    let b = builder();
    // 1000 × 500 canvas, 40 % panel: image region 600 × 500. A 640 × 480
    // frame fits at scale 600/640 = 0.9375: a 600 × 450 quad at y = 25.
    assert_eq!(b.layout().image_region, Rect::new(0.0, 0.0, 600.0, 500.0));
    assert_eq!(b.layout().panel, Rect::new(600.0, 0.0, 400.0, 500.0));
    let d = b.display(FRAME_W, FRAME_H);
    assert_eq!(d.quad(), Rect::new(0.0, 25.0, 600.0, 450.0));
    assert_eq!(d.map(0.0, 0.0), [0.0, 25.0]);
    assert_eq!(d.map(640.0, 480.0), [600.0, 475.0]);
    assert_eq!(d.map(320.0, 240.0), [300.0, 250.0]);

    let r = common::detected();
    let o = b.build(&r);
    assert_eq!(o.display, d);
    let lm = &r.faces[0].landmarks;
    for i in [0usize, 100, 467] {
        let (px, py) = lm[i].to_pixels(FRAME_W, FRAME_H);
        let p = d.map(px, py);
        assert!(near(o.faces[0].mesh_points[i], p));
        // The point quad is centred on the mapped landmark.
        let q = o.layer(LayerKind::MeshPoints).quads[i];
        assert!(near(
            [
                f32::midpoint(q[0][0], q[2][0]),
                f32::midpoint(q[0][1], q[2][1])
            ],
            p
        ));
    }
    for k in 0..10 {
        let (px, py) = lm[468 + k].to_pixels(FRAME_W, FRAME_H);
        assert!(near(o.faces[0].iris_points[k], d.map(px, py)));
    }
    // The detector box corners are the detection's frame pixels.
    let det = common::detection();
    let fb = o.faces[0].face_box.unwrap();
    assert!(near(fb[0], d.map_normalized(det.xmin, det.ymin)));
    assert!(near(
        fb[2],
        d.map_normalized(det.xmin + det.width, det.ymin + det.height)
    ));
    // CPU hit test: the subject's right iris centre (468) is drawn on top.
    let c = o.faces[0].iris_points[0];
    assert_eq!(o.topmost_at(c[0], c[1]), Some(LayerKind::IrisPoints));
}

#[test]
fn the_oracle_lane_is_labelled_and_never_production() {
    let o = builder().build(&common::detected());
    assert_eq!(o.status.policy, ExecutionPolicy::Oracle);
    assert_eq!(o.status.lane_label, "ORACLE");
    assert!(!o.status.production);
    assert_eq!(
        line(&o, "LANE:"),
        Some((LayerKind::Lane, "LANE: ORACLE".to_owned()))
    );
    assert_eq!(
        line(&o, "PRODUCTION").map(|l| l.1),
        Some("EVIDENCE, NOT PRODUCTION (EXO-630)".to_owned())
    );
    assert!(count(&o, LayerKind::Lane) > 0);
    // Nothing claims production.
    assert!(!o.status.lines.iter().any(|(_, l)| l.contains("ADMITTED")));
}

#[test]
fn presence_and_detection_state_are_shown() {
    let o = builder().build(&common::detected());
    assert_eq!(o.status.state, TrackingState::Valid);
    assert_eq!(
        line(&o, "STATE"),
        Some((LayerKind::StateValid, "STATE: VALID".to_owned()))
    );
    assert!(o.status.detector_ran);
    assert!(line(&o, "DETECTOR: RAN THIS FRAME").is_some());
    assert_eq!(o.status.roi_source, Some(RoiSource::Detection));
    assert!(line(&o, "ROI SOURCE: DETECTION").is_some());
    assert_eq!(o.status.presence, Some(PRESENCE));
    assert!(line(&o, "PRESENCE 0.98700").is_some());
    assert!(line(&o, "TONGUE OUT 0.0123").is_some());
    // Timings are in ns, never ms.
    assert!(line(&o, "NS TOTAL 10000").is_some());
    assert!(!o.status.lines.iter().any(|(_, l)| l.contains("MS")));
    // The presence bar is the presence fraction of its track.
    assert_eq!(count(&o, LayerKind::PresenceBar), 1);
    assert_eq!(count(&o, LayerKind::StateAlert), 0);
}

#[test]
fn a_tracked_face_shows_no_detector_box_and_says_so() {
    let o = builder().build(&common::tracked());
    assert_eq!(o.status.state, TrackingState::Valid);
    assert!(!o.status.detector_ran);
    assert!(line(&o, "DETECTOR: SKIPPED - FACE TRACKED").is_some());
    assert_eq!(o.status.roi_source, Some(RoiSource::Tracking));
    assert!(line(&o, "ROI SOURCE: TRACKING").is_some());
    assert!(line(&o, "TIMESTAMP 33333333 NS").is_some());
    let f = &o.faces[0];
    assert_eq!(f.face_box, None);
    assert_eq!((f.face_box_edges, count(&o, LayerKind::FaceBox)), (0, 0));
    // The ROI the crop used is still drawn.
    assert_eq!(count(&o, LayerKind::Roi), 4);
}

#[test]
fn a_lost_face_is_an_alert_with_nothing_drawn_over_the_frame() {
    let o = builder().build(&common::lost());
    assert_eq!(o.status.state, TrackingState::Lost);
    assert_eq!(
        line(&o, "STATE"),
        Some((
            LayerKind::StateAlert,
            "STATE: LOST - NO FACE PRESENT".to_owned()
        ))
    );
    assert!(line(&o, "PRESENCE -").is_some());
    assert_eq!(o.faces.len(), 0);
    for k in [
        LayerKind::FaceBox,
        LayerKind::Roi,
        LayerKind::Contours,
        LayerKind::MeshPoints,
        LayerKind::IrisContours,
        LayerKind::IrisPoints,
        LayerKind::BlendshapeBars,
        LayerKind::PresenceBar,
        LayerKind::StateValid,
    ] {
        assert_eq!(count(&o, k), 0, "{k:?}");
    }
    // The panel keeps its 52 rows, empty, and the lane label.
    assert_eq!(o.blendshapes.len(), 52);
    assert!(o.blendshapes.iter().all(|r| r.score.is_none()));
    assert!(count(&o, LayerKind::Lane) > 0);
    // A tracked face that dropped out is lost too, and named so.
    let mut r = common::lost();
    r.detector_ran = false;
    assert!(line(&builder().build(&r), "STATE: LOST - TRACKED FACE GONE").is_some());
}

#[test]
fn inconsistent_results_are_flagged_invalid() {
    let mut r = common::detected();
    r.faces[0].landmarks.truncate(300);
    let o = builder().build(&r);
    assert_eq!(
        o.status.state,
        TrackingState::Invalid("FACE 0: 300 LANDMARKS, NOT 478".to_owned())
    );
    assert_eq!(line(&o, "STATE").map(|l| l.0), Some(LayerKind::StateAlert));
    // Only the landmarks that exist are drawn, no iris.
    assert_eq!(o.faces[0].mesh_points.len(), 300);
    assert_eq!(o.faces[0].iris_points.len(), 0);

    let mut r = common::detected();
    r.faces[0].blendshapes = Some(Blendshapes::new(
        common::names()[..51].iter().cloned().collect(),
        vec![0.5; 51],
    ));
    let o = builder().build(&r);
    assert_eq!(
        o.status.state,
        TrackingState::Invalid("FACE 0: 51 BLENDSHAPES, NOT 52".to_owned())
    );
    // A wrong-sized score vector is never drawn against the configured names.
    assert!(o.blendshapes.iter().all(|r| r.score.is_none()));

    let mut r = common::detected();
    r.faces[0].roi.width = f32::NAN;
    assert_eq!(
        builder().build(&r).status.state,
        TrackingState::Invalid("FACE 0: ROI NOT CROPPABLE".to_owned())
    );
}

#[test]
fn the_blendshape_panel_has_52_rows_in_model_order_read_by_index() {
    let o = builder().build(&common::detected());
    assert_eq!(o.channels.len(), 52);
    assert_eq!(o.blendshapes.len(), 52);
    for (i, row) in o.blendshapes.iter().enumerate() {
        assert_eq!(row.index, i);
        assert_eq!(o.blendshape_name(i), Some(BLENDSHAPE_NAMES[i]));
        assert_eq!(row.score, Some(score(i)));
    }
    // One bar per non-zero score (channel 0 scores 0), full width at 1.0.
    assert_eq!(count(&o, LayerKind::BlendshapeBars), 51);
    let last = o.layer(LayerKind::BlendshapeBars).quads[50];
    let track = o.blendshapes[51].track;
    assert!((last[1][0] - last[0][0] - track.width).abs() < 1e-3);

    // Positional, not by name: scores arrive with their names in reverse
    // order, and the panel still shows score i in configured row i.
    let mut r = common::detected();
    let reversed: Vec<String> = common::names().iter().rev().cloned().collect();
    r.faces[0].blendshapes = Some(Blendshapes::new(
        reversed.into(),
        (0..52).map(score).collect(),
    ));
    let o = builder().build(&r);
    assert_eq!(o.blendshape_name(9), Some("eyeBlinkLeft"));
    assert_eq!(o.blendshapes[9].score, Some(score(9)));
}

#[test]
fn mirroring_moves_pixels_and_relabels_nothing() {
    let plain = builder().build(&common::detected());
    let mirrored = builder().mirrored(true).build(&common::detected());
    assert!(line(&mirrored, "DISPLAY MIRRORED - SIDES NOT RELABELLED").is_some());
    assert!(line(&plain, "MIRRORED").is_none());
    let (p, m) = (&plain.faces[0], &mirrored.faces[0]);
    let q = plain.display.quad();
    // Same counts; x reflected about the quad's centre line.
    assert_eq!(p.contour_edges, m.contour_edges);
    assert_eq!(p.iris_points.len(), m.iris_points.len());
    for (a, b) in p.mesh_points.iter().zip(&m.mesh_points) {
        assert!((a[0] - q.x - (q.x + q.width - b[0])).abs() < 1e-3);
        assert!((a[1] - b[1]).abs() < 1e-6);
    }
    // Landmark 468 (the subject's right iris centre) keeps its index: it is
    // image-left un-mirrored and image-right mirrored.
    assert!(p.iris_points[0][0] < p.iris_points[5][0]);
    assert!(m.iris_points[0][0] > m.iris_points[5][0]);
}

#[test]
fn the_head_view_keeps_the_face_and_frees_the_panel() {
    let b = builder();
    let r = common::detected();
    let lines = ["TURN +0".to_owned(), "POSE ERROR 1.6%".to_owned()];
    let o = b.build_avatar(&r, &lines);
    // Lane, evidence notice and state stay; then the given lines, nothing else.
    let shown: Vec<&str> = o.status.lines.iter().map(|(_, l)| l.as_str()).collect();
    assert_eq!(
        shown,
        [
            "LANE: ORACLE",
            "EVIDENCE, NOT PRODUCTION (EXO-630)",
            "STATE: VALID",
            "TURN +0",
            "POSE ERROR 1.6%"
        ]
    );
    assert_eq!(o.blendshapes, [] as [BlendshapeRow; 0]);
    for k in [
        LayerKind::BarTrack,
        LayerKind::BlendshapeBars,
        LayerKind::PresenceBar,
        LayerKind::Roi,
    ] {
        assert_eq!(count(&o, k), 0, "{k:?}");
    }
    let plain = b.build(&r);
    assert_eq!(o.faces, plain.faces, "the face is drawn as before");
    // No text reaches the room for the head, and that room is most of the panel.
    let room = b.avatar_region(lines.len());
    for k in [LayerKind::Text, LayerKind::Lane, LayerKind::StateValid] {
        for q in &o.layer(k).quads {
            assert!(q.iter().all(|p| p[1] <= room.y), "{k:?} {q:?}");
        }
    }
    assert!(count(&o, LayerKind::Text) > 0 && room.height > 0.7 * b.layout().panel.height);
    assert_eq!(
        (room.x, room.width),
        (b.layout().panel.x, b.layout().panel.width)
    );
    assert!(b.avatar_region(2).y < b.avatar_region(7).y);
}

#[test]
fn a_view_that_only_measures_draws_the_face_and_no_panel() {
    let channels = BlendshapeChannels::from_config(&BlendshapesConfig::float16_v1());
    let whole = OverlayLayout::split(CANVAS_W, CANVAS_H, 0.0);
    let b = OverlayBuilder::new(whole, channels);
    let r = common::detected();
    let (o, plain) = (b.build_face(&r), b.build(&r));
    // The image has the whole canvas.
    assert_eq!(o.layout.image_region, Rect::new(0.0, 0.0, 1000.0, 500.0));
    assert_eq!(o.faces, plain.faces, "the face is drawn as before");
    assert_eq!(o.status.state, TrackingState::Valid);
    for k in LayerKind::ALL {
        let expected = if k.on_face() && k != LayerKind::Roi {
            count(&plain, k)
        } else {
            0
        };
        assert_eq!(count(&o, k), expected, "{k:?}");
    }
    assert!(count(&o, LayerKind::MeshPoints) > 0 && count(&plain, LayerKind::Text) > 0);
}

#[test]
fn the_head_stands_beside_the_person_inside_its_room() {
    let b = builder();
    let (d, room) = (b.display(FRAME_W, FRAME_H), b.avatar_region(7));
    let pose = |scale: f32, x: f32, y: f32| AvatarPose {
        rotation: Quat::IDENTITY,
        scale,
        origin: [x, y],
        error: 0.0,
    };
    let at = |scale, x, y| beside(&pose(scale, x, y), &d, room);
    let middle = room.x + room.width / 2.0;
    // A small face: same size, same height, same side of the middle.
    let small = at(4.0, 320.0, 300.0);
    assert!((small.scale - 4.0 * d.scale().0).abs() < 1e-4 && !small.mirror);
    assert!(near(
        small.origin,
        [middle, d.map_normalized(0.0, 300.0 / 480.0)[1]]
    ));
    assert!(at(4.0, 400.0, 300.0).origin[0] > middle);
    // A close face is held to what fits.
    let close = at(400.0, 0.0, 0.0);
    assert!(close.scale < small.scale * 100.0 && close.scale > small.scale);
    // And no face pushes the head out of its room.
    for (x, y) in [(-900.0, -900.0), (2000.0, 2000.0)] {
        let p = at(4.0, x, y).origin;
        assert!(p[0] > room.x + 30.0 && p[0] < room.x + room.width - 30.0);
        assert!(p[1] > room.y + 30.0 && p[1] < room.y + room.height - 30.0);
    }
    let selfie = b.mirrored(true).display(FRAME_W, FRAME_H);
    assert!(beside(&pose(4.0, 320.0, 240.0), &selfie, room).mirror);
}
