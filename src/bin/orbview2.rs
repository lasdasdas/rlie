use bevy::asset::RenderAssetUsages;
use bevy::camera::Viewport;
use bevy::camera::visibility::RenderLayers;
use bevy::gizmos::prelude::{DefaultGizmoConfigGroup, GizmoConfigStore, Gizmos};
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::render::view::screenshot::{Screenshot, save_to_disk};
use opencv::prelude::*;
use std::sync::{Mutex, mpsc};
use std::thread;

use rsophus::lie_types::lie::ManifoldW;
use rsophus::lie_types::se3::SE3;
use rsophus::orb::{
    FrameFeatures, MapOptimizationOptions, MapTracker, MatchConfig, OrbExtractor, TrackerConfig,
    VideoSource, calibrated_camera_matrix, optimize_map,
};
use rsophus::orb_traj::TrajectoryEstimator;

// ── layout ───────────────────────────────────────────────────────────
const PANEL_SPLIT: f32 = 0.5;

// ── colours ──────────────────────────────────────────────────────────
const COLOR_BG: Color = Color::srgb(0.08, 0.08, 0.08);
const COLOR_BG_3D: Color = Color::srgb(0.02, 0.02, 0.02);
const COLOR_PANEL: Color = Color::srgb(0.18, 0.18, 0.18);
const COLOR_TEXT: Color = Color::srgb(1.0, 1.0, 1.0);
const COLOR_ACCENT: Color = Color::srgb(0.2, 0.7, 1.0);
const COLOR_AXIS_X: Color = Color::srgb(1.0, 0.0, 0.0);
const COLOR_AXIS_Y: Color = Color::srgb(0.0, 1.0, 0.0);
const COLOR_AXIS_Z: Color = Color::srgb(0.0, 0.0, 1.0);
const COLOR_TRAJECTORY: Color = Color::srgb(0.2, 0.7, 1.0);
const COLOR_KEYFRAME: Color = Color::srgb(1.0, 0.65, 0.1);
const COLOR_KEYPATH: Color = Color::srgb(0.15, 0.4, 0.9);
const COLOR_FOV: Color = Color::srgb(0.55, 0.55, 0.55);

// ── 3-D geometry ─────────────────────────────────────────────────────
/// Half-extent of the cube drawn for each landmark, in display units.
const LANDMARK_HALF: f32 = 0.015;
const KEYFRAME_RADIUS: f32 = 0.03;
const KEYPATH_RADIUS: f32 = 0.01;
/// Target diagonal extent of the normalized SLAM scene, in display units.
const SCENE_EXTENT: f64 = 4.0;

// ── 3-D axis geometry ───────────────────────────────────────────────
const AXIS_SHAFT_LEN: f32 = 0.35;
const AXIS_HEAD_LEN: f32 = 0.12;
const TRAJ_LINE_RADIUS: f32 = 0.015;

// ── pose trail / camera FOV ──────────────────────────────────────────
/// Camera field of view as normalized image-plane offsets at unit depth,
/// from the EuRoC cam0 pinhole intrinsics: (u - cx)/fx and (v - cy)/fy.
/// Those ratios are invariant to image downscaling, and the camera looks
/// down +Z in `T_wc` coordinates.
const FOV_LEFT: f32 = -367.215 / 458.654;
const FOV_RIGHT: f32 = (752.0 - 367.215) / 458.654;
const FOV_TOP: f32 = -248.375 / 457.296;
const FOV_BOTTOM: f32 = (480.0 - 248.375) / 457.296;
/// Frustum depth of the drawn FOV, in axis units.
const FOV_DEPTH: f32 = 0.6;
/// Render layer the gizmo trail lives on; only the 3-D camera sees it.
const GIZMO_LAYER: usize = 1;

// ── data sent from the video thread ──────────────────────────────────
struct VizFrame {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    frame_id: u64,
    keypoint_count: usize,
    match_count: usize,
    status: String,
    abs_t: f64,
    rot_deg: f64,
    total_pairs: u64,
    lost_frames: u64,
    abs_matrix: [f64; 16],
    // ── SLAM (map-tracker) mode only; zeros otherwise ─────────────────
    /// Callback for the 3-D view to resync the landmark cloud.
    sync_points: bool,
    points: Vec<[f32; 3]>,
    /// Linear RGBA sampled from the frame at each landmark's projection.
    point_colors: Vec<[f32; 4]>,
    /// Whole-path keyframe positions; empty unless `sync_points`.
    kf_positions: Vec<[f32; 3]>,
    map_points: usize,
    keyframes: usize,
}

impl VizFrame {
    fn empty_tail() -> Self {
        Self {
            rgba: Vec::new(),
            width: 0,
            height: 0,
            frame_id: 0,
            keypoint_count: 0,
            match_count: 0,
            status: String::new(),
            abs_t: 0.0,
            rot_deg: 0.0,
            total_pairs: 0,
            lost_frames: 0,
            abs_matrix: [0.0; 16],
            sync_points: false,
            points: Vec::new(),
            point_colors: Vec::new(),
            kf_positions: Vec::new(),
            map_points: 0,
            keyframes: 0,
        }
    }
}

#[derive(Resource)]
struct FrameReceiver {
    rx: Mutex<mpsc::Receiver<VizFrame>>,
}

// ── 3-D pose resources ──────────────────────────────────────────────
#[derive(Resource)]
struct LatestPose {
    matrix: [f64; 16],
    frame_id: u64,
}

impl Default for LatestPose {
    fn default() -> Self {
        let mut id = [0.0f64; 16];
        id[0] = 1.0;
        id[5] = 1.0;
        id[10] = 1.0;
        id[15] = 1.0;
        Self {
            matrix: id,
            frame_id: u64::MAX,
        }
    }
}

#[derive(Resource)]
struct PoseHistory {
    frames: Vec<[f64; 16]>,
    last_processed: u64,
}

impl Default for PoseHistory {
    fn default() -> Self {
        Self {
            frames: Vec::new(),
            last_processed: u64::MAX,
        }
    }
}

#[derive(Resource)]
struct AxisScale(f32);

/// Debug capture: when `ORBVIEW_SHOT_DIR` is set, save a window screenshot
/// every few seconds so the rendered scene can be inspected without a
/// display grab.
#[derive(Resource, Default)]
struct ScreenshotTimer {
    elapsed: f32,
    index: u32,
}

#[derive(Resource)]
struct ScreenshotDir(Option<String>);

/// Shared meshes/materials for the pose visuals. The pose axes themselves are
/// drawn with gizmos (see `draw_pose_trail`); only the two-view trajectory
/// segments still spawn entities.
#[derive(Resource)]
struct AxisAssets {
    traj_mesh: Handle<Mesh>,
    traj_material: Handle<StandardMaterial>,
}

#[derive(Resource)]
struct AutoFollow(bool);

/// One entity carrying a single vertex-coloured mesh for every landmark.
#[derive(Resource)]
struct LandmarkCloud {
    mesh: Handle<Mesh>,
    /// Raw map-unit positions and linear RGBA colours of the last sync.
    points: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    /// `AxisScale` the mesh geometry was last built with.
    built_scale: f32,
}

/// Points handed over by the newest SLAM frame, consumed by `update_slam_scene`.
#[derive(Resource, Default)]
struct PendingPoints {
    sync: bool,
    points: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
}

/// Whole-path keyframe positions handed over with each SLAM sync frame.
#[derive(Resource, Default)]
struct PendingKeyframes {
    positions: Vec<[f32; 3]>,
}

#[derive(Resource)]
struct PosePrint(u64);

/// Maps raw map-unit coordinates to display units so the normalized scene
/// (keyframes, landmarks, camera) is always on screen:
/// `display = (raw - center) * factor`. Re-estimated around the cloud's median
/// on every landmark/keyframe resync, so a moving local map stays centered
/// instead of shrinking toward the world origin as the camera travels.
#[derive(Resource, Clone, Copy)]
struct SceneScale {
    factor: f64,
    center: [f64; 3],
}

impl Default for SceneScale {
    fn default() -> Self {
        Self {
            factor: 1.0,
            center: [0.0; 3],
        }
    }
}

impl SceneScale {
    fn to_display(&self, raw: Vec3) -> Vec3 {
        let s = self.factor as f32;
        Vec3::new(
            (f64::from(raw.x) - self.center[0]) as f32 * s,
            (f64::from(raw.y) - self.center[1]) as f32 * s,
            (f64::from(raw.z) - self.center[2]) as f32 * s,
        )
    }
}

/// Whether the video thread runs the SLAM (map tracker) pipeline; two-view
/// mode never sends keyframes or landmarks.
#[derive(Resource)]
struct SlamMode(bool);

#[derive(Resource)]
struct KeyframeCloud {
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
    path_material: Handle<StandardMaterial>,
    /// Unit cylinder (radius 1, height 1) scaled per path segment.
    path_mesh: Handle<Mesh>,
    entities: Vec<Entity>,
}

// ── components ───────────────────────────────────────────────────────
#[derive(Component)]
struct OrbitCamera2d;

#[derive(Component)]
struct VideoSprite;

#[derive(Component)]
struct InfoText;

#[derive(Component)]
struct StatsText;

/// Live estimated-pose readout for the 3-D / stats panel.
#[derive(Component)]
struct PoseText;

/// Visual elements whose size follows the +/- `AxisScale` multiplier
/// (camera axis, landmark dots, keyframe dots). Keypath lines are
/// endpoint-anchored and excluded.
#[derive(Component)]
struct AxisScaled;

/// Keypath cylinders: rescaled thickness-only (local X/Z) so they stay
/// anchored between the keyframe dots.
#[derive(Component)]
struct KeyPathLine {
    /// Radius before the `AxisScale` multiplier.
    radius: f32,
    /// Fixed segment length (cylinder local Y).
    length: f32,
}

#[derive(Component)]
struct OrbitCamera3d {
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
}

// ── main ─────────────────────────────────────────────────────────────
fn main() {
    let mut video_path = "datasets/V1_01_easy.mp4".to_string();
    let mut slam = false;
    let mut opt_every = 10_u64;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--slam" => slam = true,
            "--opt-every" => {
                opt_every = args.next().and_then(|v| v.parse().ok()).unwrap_or(10);
            }
            _ if arg.starts_with('-') => {}
            _ => video_path = arg,
        }
    }

    let (tx, rx) = mpsc::channel::<VizFrame>();

    let shot_dir = std::env::var("ORBVIEW_SHOT_DIR").ok();
    if let Some(dir) = &shot_dir {
        let _ = std::fs::create_dir_all(dir);
    }

    let video_thread = thread::spawn(move || {
        if slam {
            video_thread_slam(&video_path, opt_every, tx);
        } else {
            video_thread_twoview(video_path, tx);
        }
    });

    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "orbview2".into(),
                mode: bevy::window::WindowMode::Windowed,
                ..default()
            }),
            ..default()
        }))
        .insert_resource(ClearColor(COLOR_BG))
        .insert_resource(FrameReceiver { rx: Mutex::new(rx) })
        .insert_resource(LatestPose::default())
        .insert_resource(PoseHistory::default())
        .insert_resource(AxisScale(1.0))
        .insert_resource(ScreenshotDir(shot_dir))
        .init_resource::<ScreenshotTimer>()
        .insert_resource(AutoFollow(true))
        .insert_resource(SlamMode(slam))
        .insert_resource(SceneScale::default())
        .insert_resource(PendingPoints::default())
        .insert_resource(PendingKeyframes::default())
        .insert_resource(PosePrint(0))
        .insert_resource(PosePrint(0))
        .add_systems(Startup, (setup, configure_gizmos))
        .add_systems(
            Update,
            (
                poll_frame,
                update_3d_poses,
                update_slam_scene,
                adjust_axis_scale,
                re_enable_auto_follow,
                quit_app,
            ),
        )
        .add_systems(Update, (draw_pose_trail, auto_screenshot))
        .add_systems(
            Update,
            (
                auto_fit_camera,
                orbit_camera_rotate_3d,
                pan_camera_3d,
                zoom_camera_3d,
                orbit_camera_pan_2d,
                zoom_video,
                update_viewports,
            )
                .chain(),
        )
        .run();

    // Wait for the video thread (OpenCV) to unwind before the process exits;
    // killing it mid-call segfaults at shutdown.
    let _ = video_thread.join();
}

// ── video processing thread (two-view front end) ─────────────────────
fn video_thread_twoview(path: String, tx: mpsc::Sender<VizFrame>) {
    loop {
        let mut video = match VideoSource::new(&path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("failed to open video: {e}");
                return;
            }
        };
        let mut extractor = match OrbExtractor::new() {
            Ok(e) => e,
            Err(e) => {
                eprintln!("failed to create ORB extractor: {e}");
                return;
            }
        };

        let first_frame = match video.next_frame() {
            Ok(Some(f)) => f,
            Ok(None) => {
                eprintln!("empty video");
                return;
            }
            Err(e) => {
                eprintln!("failed to read frame: {e}");
                return;
            }
        };
        let w = first_frame.cols() as f64;
        let h = first_frame.rows() as f64;
        let k_matrix = match calibrated_camera_matrix(w, h, 752.0, 480.0) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("failed to create camera matrix: {e}");
                return;
            }
        };

        let first_feats = match extractor.extract(&first_frame) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("failed to extract first frame: {e}");
                return;
            }
        };
        let match_config = MatchConfig {
            ratio_threshold: 0.9,
            ..MatchConfig::default()
        };
        let mut traj = TrajectoryEstimator::new();
        let mut prev: Option<FrameFeatures> = Some(first_feats);

        while let Ok(Some(frame)) = video.next_frame() {
            let feats = match extractor.extract(&frame) {
                Ok(f) => f,
                Err(_) => continue,
            };

            let step = prev
                .as_ref()
                .and_then(|p| feats.step_with_config(p, &k_matrix, &match_config).ok());

            let matches_len = step.as_ref().map(|s| s.matches.len()).unwrap_or(0);
            let (status, rot_deg, _rel_tx, _rel_ty, _rel_tz) = traj.process(step.as_ref());

            let vis = frame.clone();
            let mut rgba = opencv::core::Mat::default();
            let _ =
                opencv::imgproc::cvt_color_def(&vis, &mut rgba, opencv::imgproc::COLOR_BGR2RGBA);
            let rgba_data = rgba.data_bytes().unwrap_or(&[]).to_vec();

            let abs_t = traj.abs_t();
            let abs_matrix = traj.abs_matrix();

            if tx
                .send(VizFrame {
                    rgba: rgba_data,
                    width: rgba.cols() as u32,
                    height: rgba.rows() as u32,
                    frame_id: traj.frame_id,
                    keypoint_count: feats.keypoint_count(),
                    match_count: matches_len,
                    status,
                    abs_t,
                    rot_deg,
                    total_pairs: traj.total_pairs,
                    lost_frames: traj.lost_frames,
                    abs_matrix,
                    ..VizFrame::empty_tail()
                })
                .is_err()
            {
                break;
            }

            prev = Some(feats);
        }
        // video ended — loop back and reopen
    }
}

// ── video processing thread (map tracker + local bundle adjustment) ──
#[allow(clippy::needless_pass_by_value)]
fn video_thread_slam(path: &str, opt_every: u64, tx: mpsc::Sender<VizFrame>) {
    loop {
        let mut video = match VideoSource::new(path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("failed to open video: {e}");
                return;
            }
        };
        let mut extractor = match OrbExtractor::new() {
            Ok(e) => e,
            Err(e) => {
                eprintln!("failed to create ORB extractor: {e}");
                return;
            }
        };

        let first_frame = match video.next_frame() {
            Ok(Some(f)) => f,
            Ok(None) => {
                eprintln!("empty video");
                return;
            }
            Err(e) => {
                eprintln!("failed to read frame: {e}");
                return;
            }
        };
        let w = first_frame.cols() as f64;
        let h = first_frame.rows() as f64;
        let k_matrix = match calibrated_camera_matrix(w, h, 752.0, 480.0) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("failed to create camera matrix: {e}");
                return;
            }
        };

        // Same tuned values the `orbmap` driver exposes as its CLI defaults:
        // the library defaults are far more conservative and, on this dataset,
        // never grow a map big enough for PnP to engage.
        let tracker_config = TrackerConfig {
            min_parallax_deg: 1.0,
            kf_max_frame_gap: 10,
            kf_max_baseline_ratio: 0.05,
            association_ratio: 0.8,
            refine_landmarks: false,
            ..TrackerConfig::default()
        };
        let mut tracker = match MapTracker::new(k_matrix, tracker_config) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("failed to create map tracker: {e}");
                return;
            }
        };

        // Identity until the first pose exists; Lost frames hold the last one.
        let mut last_matrix = {
            let mut id = [0.0f64; 16];
            id[0] = 1.0;
            id[5] = 1.0;
            id[10] = 1.0;
            id[15] = 1.0;
            id
        };
        let mut prev_pose: Option<ManifoldW<SE3>> = None;
        let mut pending_first = Some(first_frame);

        loop {
            let frame = match pending_first.take() {
                Some(frame) => frame,
                None => match video.next_frame() {
                    Ok(Some(frame)) => frame,
                    Ok(None) | Err(_) => break,
                },
            };
            let feats = match extractor.extract(&frame) {
                Ok(f) => f,
                Err(_) => continue,
            };

            let result = match tracker.process(&feats) {
                Ok(r) => r,
                Err(_) => continue,
            };

            // Local bundle adjustment, like the headless driver.
            if opt_every > 0 && result.frame_id % opt_every == 0 {
                let options = MapOptimizationOptions::default();
                let _ = optimize_map(&mut tracker, &options);
            }

            let stats = tracker.stats().clone();
            // Read the pose after optimization: `result.pose` is the
            // pre-optimization estimate, so carrying it into the viewer would
            // leave the frustum and keyframe path a correction behind the map.
            let pose = tracker.world_from_camera();

            // Relative rotation to the previous frame, in degrees.
            let rot_deg = pose
                .as_ref()
                .zip(prev_pose.as_ref())
                .map(|(curr, prev)| relative_rot_deg(prev, curr))
                .unwrap_or(0.0);

            if let Some(p) = pose {
                last_matrix = pose_matrix(p);
                prev_pose = Some(p);
            }

            // Refresh the landmark cloud in the 3-D view on keyframes and
            // every 25 frames, as a compromise between freshness and churn.
            let sync_points = result.keyframe.is_some() || result.frame_id % 25 == 0;
            let mut points = Vec::new();
            let mut point_colors = Vec::new();
            if sync_points {
                let pose = tracker.world_from_camera();
                for p in tracker.map_points().filter(|p| !p.bad) {
                    // Only landmarks the camera currently sees: ones behind it
                    // or outside the image can't be coloured and show up as
                    // stray dots detached from the view.
                    let Some((u, v, depth)) =
                        pose.and_then(|pose| tracker.project_point(pose, &p.position))
                    else {
                        continue;
                    };
                    if depth <= 0.0 {
                        continue;
                    }
                    let Some(color) = sample_frame_color(&frame, u, v) else {
                        continue;
                    };
                    points.push([
                        p.position[0] as f32,
                        p.position[1] as f32,
                        p.position[2] as f32,
                    ]);
                    point_colors.push(color);
                }
            }

            let (tp, ty, tz) = (last_matrix[12], last_matrix[13], last_matrix[14]);
            let abs_t = (tp * tp + ty * ty + tz * tz).sqrt();

            let vis = frame.clone();
            let mut rgba = opencv::core::Mat::default();
            let _ =
                opencv::imgproc::cvt_color_def(&vis, &mut rgba, opencv::imgproc::COLOR_BGR2RGBA);
            let rgba_data = rgba.data_bytes().unwrap_or(&[]).to_vec();

            if tx
                .send(VizFrame {
                    rgba: rgba_data,
                    width: rgba.cols() as u32,
                    height: rgba.rows() as u32,
                    frame_id: result.frame_id,
                    keypoint_count: feats.keypoint_count(),
                    match_count: result.tracked,
                    status: result.status.as_str().to_string(),
                    abs_t,
                    rot_deg,
                    total_pairs: stats.frames,
                    lost_frames: stats.lost_frames,
                    abs_matrix: last_matrix,
                    sync_points,
                    points,
                    point_colors,
                    // Send the tracker's current keyframe poses rather than an
                    // accumulated history: the optimizer moves keyframes, and a
                    // viewer-side trail of old estimates would zigzag away from
                    // the map it just corrected.
                    kf_positions: if sync_points {
                        tracker
                            .history()
                            .iter()
                            .chain(tracker.keyframes())
                            .map(|kf| {
                                let m = kf.pose.as_inner();
                                [m[(0, 3)] as f32, m[(1, 3)] as f32, m[(2, 3)] as f32]
                            })
                            .collect()
                    } else {
                        Vec::new()
                    },
                    map_points: tracker.map_size(),
                    keyframes: stats.keyframes as usize,
                })
                .is_err()
            {
                break;
            }
        }
        // video ended — loop back and reopen
    }
}

/// `T_wc` as a column-major 4x4, the layout the Bevy helpers expect.
fn pose_matrix(pose: ManifoldW<SE3>) -> [f64; 16] {
    let m = pose.as_inner();
    let mut arr = [0.0f64; 16];
    for j in 0..4 {
        for i in 0..4 {
            arr[j * 4 + i] = m[(i, j)];
        }
    }
    arr
}

/// Rotation angle between two poses, in degrees. `Tr(Rp^-1 Rc)` is the
/// Frobenius dot product of the two rotation matrices, so no inverse is needed.
fn relative_rot_deg(prev: &ManifoldW<SE3>, curr: &ManifoldW<SE3>) -> f64 {
    let (p, c) = (prev.as_inner(), curr.as_inner());
    let mut cos = 0.0f64;
    for i in 0..3 {
        for j in 0..3 {
            cos += p[(i, j)] * c[(i, j)];
        }
    }
    (((cos - 1.0) / 2.0).clamp(-1.0, 1.0)).acos().to_degrees()
}

// ── Bevy setup ───────────────────────────────────────────────────────
fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    windows: Query<&Window>,
) {
    let win = windows.single().unwrap();
    let ww = win.physical_width() as f32;
    let wh = win.physical_height() as f32;
    let split_x = (ww * PANEL_SPLIT) as u32;

    // ── 2-D camera (left half) ───────────────────────────────────────
    commands.spawn((
        Camera2d,
        Camera {
            viewport: Some(Viewport {
                physical_position: UVec2::ZERO,
                physical_size: UVec2::new(split_x, wh as u32),
                ..default()
            }),
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 999.0),
        OrbitCamera2d,
    ));

    // ── placeholder texture ──────────────────────────────────────────
    let placeholder = Image::new(
        Extent3d {
            width: 640,
            height: 480,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![60u8; 640 * 480 * 4],
        TextureFormat::Rgba8UnormSrgb,
        Default::default(),
    );
    let h = images.add(placeholder);

    commands.spawn((
        Sprite {
            image: h,
            custom_size: Some(Vec2::new(640.0, 480.0)),
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0),
        VideoSprite,
    ));

    // ── left info panel ──────────────────────────────────────────────
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(0.0),
                width: Val::Px(220.0),
                height: Val::Percent(100.0),
                display: Display::Flex,
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::FlexStart,
                align_items: AlignItems::FlexStart,
                padding: UiRect::all(Val::Px(16.0)),
                ..default()
            },
            BackgroundColor(COLOR_PANEL),
        ))
        .with_children(|root| {
            root.spawn((
                Text::new(
                    "orbview2\n\n\
                     Right-drag : pan\n\
                     Scroll     : zoom\n\n\
                     Waiting for frames...",
                ),
                TextFont {
                    font_size: 16.0,
                    ..default()
                },
                TextColor(COLOR_TEXT),
                InfoText,
            ));

            root.spawn(Node {
                height: Val::Px(12.0),
                ..default()
            });

            root.spawn((
                Text::new(""),
                TextFont {
                    font_size: 14.0,
                    ..default()
                },
                TextColor(COLOR_ACCENT),
                StatsText,
            ));

            root.spawn((
                Text::new(""),
                TextFont {
                    font_size: 14.0,
                    ..default()
                },
                TextColor(COLOR_ACCENT),
                PoseText,
            ));
        });

    // ── 3-D camera (right half) ──────────────────────────────────────
    let distance = 1.0_f32;
    commands.spawn((
        Camera3d::default(),
        Camera {
            viewport: Some(Viewport {
                physical_position: UVec2::new(split_x, 0),
                physical_size: UVec2::new(ww as u32 - split_x, wh as u32),
                ..default()
            }),
            order: 1,
            clear_color: ClearColorConfig::Custom(COLOR_BG_3D),
            ..default()
        },
        Transform::from_xyz(0.0, 1.0, distance).looking_at(Vec3::ZERO, Vec3::Y),
        // Layer 0 is the world; layer 1 carries the pose gizmos, so they
        // stay out of the 2-D viewport.
        RenderLayers::from_layers(&[0, GIZMO_LAYER]),
        OrbitCamera3d {
            yaw: 0.0,
            pitch: -0.3,
            distance,
            focus: Vec3::ZERO,
        },
    ));

    // ── 3-D light ────────────────────────────────────────────────────
    commands.spawn((
        PointLight {
            intensity: 2500.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0),
    ));

    // ── landmark + keyframe clouds (SLAM mode) ───────────────────────
    // One mesh holds every landmark; its geometry is rebuilt in place on
    // each sync, coloured per vertex from the source frame's pixels.
    //
    // The entity is drawn from the first frame, before any SLAM data
    // arrives. The prepass vertex shader always declares a `position`
    // input, so a mesh with no POSITION attribute makes wgpu reject the
    // pipeline and abort the process. Start with the same attribute set
    // `build_landmark_mesh` produces, just empty, so the pipeline layout
    // is valid and stays the same once real points arrive.
    let mut landmark_mesh_asset = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    landmark_mesh_asset.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<[f32; 3]>::new());
    landmark_mesh_asset.insert_attribute(Mesh::ATTRIBUTE_NORMAL, Vec::<[f32; 3]>::new());
    landmark_mesh_asset.insert_attribute(Mesh::ATTRIBUTE_COLOR, Vec::<[f32; 4]>::new());
    let landmark_mesh = meshes.add(landmark_mesh_asset);
    let landmark_material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        unlit: true,
        cull_mode: None,
        ..default()
    });
    commands.spawn((
        Mesh3d(landmark_mesh.clone()),
        MeshMaterial3d(landmark_material),
        Transform::default(),
    ));
    commands.insert_resource(LandmarkCloud {
        mesh: landmark_mesh,
        points: Vec::new(),
        colors: Vec::new(),
        built_scale: 1.0,
    });

    let keyframe_mesh = meshes.add(Sphere::new(KEYFRAME_RADIUS));
    let keyframe_material = materials.add(StandardMaterial {
        base_color: COLOR_KEYFRAME,
        emissive: LinearRgba::from(COLOR_KEYFRAME),
        unlit: true,
        ..default()
    });
    let keypath_material = materials.add(StandardMaterial {
        base_color: COLOR_KEYPATH,
        emissive: LinearRgba::from(COLOR_KEYPATH),
        unlit: true,
        ..default()
    });
    let keypath_mesh = meshes.add(Cylinder::new(1.0, 1.0));
    commands.insert_resource(KeyframeCloud {
        mesh: keyframe_mesh,
        material: keyframe_material,
        path_material: keypath_material,
        path_mesh: keypath_mesh,
        entities: Vec::new(),
    });

    // ── pose visuals ────────────────────────────────────────────────
    // Per-pose axes and the camera FOV are drawn immediate-mode from
    // `PoseHistory` by `draw_pose_trail`; only the two-view trajectory
    // segments are entities.
    let traj_mesh = meshes.add(Cylinder::new(1.0, 1.0));
    let traj_material = materials.add(COLOR_TRAJECTORY);
    commands.insert_resource(AxisAssets {
        traj_mesh,
        traj_material,
    });

    // ── 3-D panel title ──────────────────────────────────────────────
    commands.spawn((
        Text::new(
            "3D Pose View\n\n\
             Left-drag : orbit\n\
             Mid-drag  : pan\n\
             Scroll    : zoom\n\
             +/-       : axis scale\n\
             F         : auto-follow",
        ),
        TextFont {
            font_size: 14.0,
            ..default()
        },
        TextColor(Color::srgba(1.0, 1.0, 1.0, 0.6)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(split_x as f32 + 8.0),
            top: Val::Px(4.0),
            ..default()
        },
    ));
}

// ── systems ──────────────────────────────────────────────────────────

/// Keep viewport sizes in sync with the actual window size (for fullscreen / resize).
#[allow(clippy::type_complexity)]
fn update_viewports(
    windows: Query<&Window, Changed<Window>>,
    mut cameras: ParamSet<(
        Query<(&mut Camera, &OrbitCamera2d)>,
        Query<(&mut Camera, &OrbitCamera3d)>,
    )>,
) {
    let Ok(win) = windows.single() else {
        return;
    };
    let ww = win.physical_width() as f32;
    let wh = win.physical_height() as f32;
    let split_x = (ww * PANEL_SPLIT) as u32;

    if let Ok((mut cam, _)) = cameras.p0().single_mut() {
        cam.viewport = Some(Viewport {
            physical_position: UVec2::ZERO,
            physical_size: UVec2::new(split_x, wh as u32),
            ..default()
        });
    }
    if let Ok((mut cam, _)) = cameras.p1().single_mut() {
        cam.viewport = Some(Viewport {
            physical_position: UVec2::new(split_x, 0),
            physical_size: UVec2::new(ww as u32 - split_x, wh as u32),
            ..default()
        });
    }
}

/// Drain the channel, keep only the latest frame, update texture + UI + latest pose.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn poll_frame(
    receiver: Res<FrameReceiver>,
    mut images: ResMut<Assets<Image>>,
    mut sprite_q: Query<&mut Sprite, With<VideoSprite>>,
    mut info_q: Query<&mut Text, With<InfoText>>,
    mut stats_q: Query<&mut Text, (With<StatsText>, Without<InfoText>)>,
    mut pose_text_q: Query<&mut Text, (With<PoseText>, Without<StatsText>, Without<InfoText>)>,
    mut latest_pose: ResMut<LatestPose>,
    mut pending_points: ResMut<PendingPoints>,
    mut pending_keyframes: ResMut<PendingKeyframes>,
    mut pose_print: ResMut<PosePrint>,
) {
    let mut latest: Option<VizFrame> = None;
    {
        let rx = receiver.rx.lock().unwrap();
        while let Ok(f) = rx.try_recv() {
            latest = Some(f);
        }
    }
    let mut frame = match latest {
        Some(f) => f,
        None => return,
    };

    // ── landmark/keyframe handover for the 3-D view ──────────────────
    if frame.sync_points {
        pending_points.sync = true;
        pending_points.points = std::mem::take(&mut frame.points);
        pending_points.colors = std::mem::take(&mut frame.point_colors);
        pending_keyframes.positions = std::mem::take(&mut frame.kf_positions);
    }

    // ── texture ──────────────────────────────────────────────────────
    // Only upload if the RGBA buffer exactly matches the declared size; a
    // mismatch (e.g. a failed cvt_color handing back an empty buffer) would
    // otherwise crash the renderer.
    if let Ok(mut sprite) = sprite_q.single_mut()
        && let Some(img) = images.get_mut(&sprite.image)
        && frame.rgba.len() == (frame.width as usize) * (frame.height as usize) * 4
    {
        if img.width() != frame.width || img.height() != frame.height {
            img.texture_descriptor.size = Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            };
            img.data = Some(std::mem::take(&mut frame.rgba));
            sprite.custom_size = Some(Vec2::new(frame.width as f32, frame.height as f32));
        } else {
            img.data = Some(std::mem::take(&mut frame.rgba));
        }
    }

    // ── info text ────────────────────────────────────────────────────
    if let Ok(mut text) = info_q.single_mut() {
        *text = Text::new(
            "orbview2\n\n\
             Right-drag : pan\n\
             Scroll     : zoom",
        );
    }

    // ── stats text ───────────────────────────────────────────────────
    if let Ok(mut text) = stats_q.single_mut() {
        let match_rate = if frame.total_pairs > 0 {
            (frame.total_pairs - frame.lost_frames) as f64 / frame.total_pairs as f64 * 100.0
        } else {
            0.0
        };
        let slam_rows = if frame.map_points > 0 {
            format!(
                "\n map points  : {}\n keyframes   : {}",
                frame.map_points, frame.keyframes
            )
        } else {
            String::new()
        };
        *text = Text::new(format!(
            "frame       : {}\n\
             keypoints   : {}\n\
             matches     : {}\n\
             rotation    : {:.1}°\n\
             status      : {}\n\
             abs_t       : {:.3}\n\n\
             frames      : {}\n\
             lost        : {}\n\
             match rate  : {:.1}%{slam_rows}",
            frame.frame_id,
            frame.keypoint_count,
            frame.match_count,
            frame.rot_deg,
            frame.status,
            frame.abs_t,
            frame.total_pairs,
            frame.lost_frames,
            match_rate,
        ));
    }

    // ── latest pose for 3-D ──────────────────────────────────────────
    latest_pose.matrix = frame.abs_matrix;
    latest_pose.frame_id = frame.frame_id;

    // pose text (GUI)
    if let Ok(mut text) = pose_text_q.single_mut() {
        let t = se3_translation(&latest_pose.matrix);
        let rot = se3_rotation_quat(&latest_pose.matrix);
        *text = Text::new(format!(
            "pose         : pos=({:.3}, {:.3}, {:.3})\n\
             quat        : ({:.2}, {:.2}, {:.2}, {:.2})",
            t.x, t.y, t.z, rot.x, rot.y, rot.z, rot.w
        ));
    }

    // terminal: current estimated pose (throttled to pose changes)
    if frame.frame_id != pose_print.0 {
        pose_print.0 = frame.frame_id;
        let t = se3_translation(&latest_pose.matrix);
        let rot = se3_rotation_quat(&latest_pose.matrix);
        eprintln!(
            "[dbg] pose frame={} pos=({:.3}, {:.3}, {:.3}) quat=({:.2}, {:.2}, {:.2}, {:.2}) abs_t={:.3}",
            frame.frame_id, t.x, t.y, t.z, rot.x, rot.y, rot.z, rot.w, frame.abs_t
        );
    }
}

/// Move the camera axis marker to the newest pose (and draw trajectory
/// segments in two-view mode).
/// Record the newest pose in the history (the trail itself is drawn by
/// `draw_pose_trail`) and draw two-view trajectory segments.
fn update_3d_poses(
    latest_pose: Res<LatestPose>,
    scene_scale: Res<SceneScale>,
    slam_mode: Res<SlamMode>,
    mut pose_history: ResMut<PoseHistory>,
    axis: Res<AxisAssets>,
    mut commands: Commands,
) {
    if latest_pose.frame_id == pose_history.last_processed {
        return;
    }

    let matrix = latest_pose.matrix;
    pose_history.last_processed = latest_pose.frame_id;

    let prev_pos = pose_history.frames.last().map(se3_translation);
    pose_history.frames.push(matrix);

    // Raw map units → display units; two-view mode stays at identity.
    let pos = scene_scale.to_display(se3_translation(&matrix));

    // ── trajectory line from previous pose (two-view only; SLAM draws
    //    the whole keyframe path in `update_slam_scene`) ───────────────
    if !slam_mode.0
        && let Some(prev) = prev_pos
    {
        let start = scene_scale.to_display(prev);
        let end = pos;
        let direction = end - start;
        let length = direction.length();
        if length > 1e-6 {
            let midpoint = (start + end) / 2.0;
            let rotation = Quat::from_rotation_arc(Vec3::Y, direction.normalize());
            commands.spawn((
                Mesh3d(axis.traj_mesh.clone()),
                MeshMaterial3d(axis.traj_material.clone()),
                Transform::from_translation(midpoint)
                    .with_rotation(rotation)
                    .with_scale(Vec3::new(TRAJ_LINE_RADIUS, length, TRAJ_LINE_RADIUS)),
            ));
        }
    }
}

/// Debug capture: save a numbered window screenshot every few seconds when
/// `ORBVIEW_SHOT_DIR` points at a directory.
fn auto_screenshot(
    mut commands: Commands,
    time: Res<Time>,
    mut timer: ResMut<ScreenshotTimer>,
    dir: Res<ScreenshotDir>,
) {
    let Some(dir) = dir.0.as_deref() else {
        return;
    };
    timer.elapsed += time.delta_secs();
    if timer.elapsed < 3.0 {
        return;
    }
    timer.elapsed = 0.0;
    timer.index += 1;
    let path = format!("{dir}/orbview_{:03}.png", timer.index);
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk(path));
}

/// Keep gizmos in the 3-D viewport: they are drawn for every camera whose
/// render layers intersect this one, and the default layer would put them in
/// the 2-D panel as well.
fn configure_gizmos(mut config: ResMut<GizmoConfigStore>) {
    let (gizmo, _) = config.config_mut::<DefaultGizmoConfigGroup>();
    gizmo.render_layers = RenderLayers::layer(GIZMO_LAYER);
}

/// Draw the axis marker and camera FOV frustum for the latest pose, and the
/// full trajectory as a strip. Gizmos are immediate-mode, so nothing
/// accumulates in the world.
fn draw_pose_trail(
    mut gizmos: Gizmos,
    pose_history: Res<PoseHistory>,
    scene_scale: Res<SceneScale>,
    axis_scale: Res<AxisScale>,
) {
    let axis_len = (AXIS_SHAFT_LEN + AXIS_HEAD_LEN) * axis_scale.0;
    let fov_depth = FOV_DEPTH * axis_scale.0;

    if pose_history.frames.len() > 1 {
        gizmos.linestrip(
            pose_history
                .frames
                .iter()
                .map(|m| scene_scale.to_display(se3_translation(m))),
            COLOR_TRAJECTORY,
        );
    }

    let Some(m) = pose_history.frames.last() else {
        return;
    };
    let t = scene_scale.to_display(se3_translation(m));
    let r = se3_rotation_quat(m);
    let at = |v: Vec3| t + r * v;

    gizmos.line(t, at(Vec3::X * axis_len), COLOR_AXIS_X);
    gizmos.line(t, at(Vec3::Y * axis_len), COLOR_AXIS_Y);
    gizmos.line(t, at(Vec3::Z * axis_len), COLOR_AXIS_Z);

    // FOV frustum: unproject the image corners to a fixed depth.
    let corners = [
        Vec3::new(FOV_LEFT, FOV_TOP, 1.0),
        Vec3::new(FOV_RIGHT, FOV_TOP, 1.0),
        Vec3::new(FOV_RIGHT, FOV_BOTTOM, 1.0),
        Vec3::new(FOV_LEFT, FOV_BOTTOM, 1.0),
    ]
    .map(|corner| at(corner * fov_depth));
    for corner in corners {
        gizmos.line(t, corner, COLOR_FOV);
    }
    gizmos.linestrip(corners.into_iter().chain([corners[0]]), COLOR_FOV);
}

/// Rebuild the normalized SLAM scene (keyframes, keyframe path, landmarks)
/// each time the video thread hands a new cloud over.
#[allow(clippy::too_many_arguments)]
fn update_slam_scene(
    mut pending_points: ResMut<PendingPoints>,
    mut pending_keyframes: ResMut<PendingKeyframes>,
    mut scene_scale: ResMut<SceneScale>,
    camera_pose: Res<LatestPose>,
    axis_scale: Res<AxisScale>,
    mut cloud: ResMut<LandmarkCloud>,
    mut keyframe_cloud: ResMut<KeyframeCloud>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let scale_changed = (cloud.built_scale - axis_scale.0).abs() > 1e-6;
    if !pending_points.sync && !scale_changed {
        return;
    }
    let fresh = pending_points.sync;
    pending_points.sync = false;

    if !fresh {
        if !cloud.points.is_empty()
            && let Some(mesh) = meshes.get_mut(&cloud.mesh)
        {
            *mesh = build_landmark_mesh(
                &cloud.points,
                &cloud.colors,
                LANDMARK_HALF * axis_scale.0,
                *scene_scale,
            );
        }
        cloud.built_scale = axis_scale.0;
        return;
    }

    let fresh_keyframes = !pending_keyframes.positions.is_empty();

    // ── scene normalization over everything on screen ────────────────
    // Recenter on the median of the displayed scene, then scale by the p90
    // radius around that center. A percentile ignores stray triangulations
    // hundreds of units out, and centering on the cloud (rather than the
    // world origin, which is the first camera) keeps a local map visible and
    // consistently sized as the trajectory travels away from the start.
    {
        let mut positions: Vec<[f32; 3]> = Vec::new();
        positions.extend(pending_keyframes.positions.iter().copied());
        positions.extend(pending_points.points.iter().copied());
        if camera_pose.frame_id != u64::MAX {
            let t = se3_translation(&camera_pose.matrix);
            positions.push([t.x, t.y, t.z]);
        }

        if !positions.is_empty() {
            let median = |mut values: Vec<f64>| {
                values.sort_by(f64::total_cmp);
                values[values.len() / 2]
            };
            let center = [
                median(positions.iter().map(|p| f64::from(p[0])).collect()),
                median(positions.iter().map(|p| f64::from(p[1])).collect()),
                median(positions.iter().map(|p| f64::from(p[2])).collect()),
            ];
            let mut radii: Vec<f64> = positions
                .iter()
                .map(|p| {
                    (f64::from(p[0]) - center[0])
                        .hypot(f64::from(p[1]) - center[1])
                        .hypot(f64::from(p[2]) - center[2])
                })
                .collect();
            radii.sort_by(f64::total_cmp);
            let radius = radii[((radii.len() - 1) as f64 * 0.9) as usize];
            scene_scale.center = center;
            if radius > 1e-9 {
                scene_scale.factor = SCENE_EXTENT / (2.0 * radius);
            }
        }
    }

    let display = scene_scale.factor as f32;
    let scale = Vec3::splat(axis_scale.0);

    // ── keyframes + their connecting path ─────────────────────────────
    for entity in keyframe_cloud.entities.drain(..) {
        commands.entity(entity).despawn();
    }
    if fresh_keyframes {
        let mut prev: Option<Vec3> = None;
        for kf in &pending_keyframes.positions {
            let position = scene_scale.to_display(Vec3::from(*kf));
            let id = commands
                .spawn((
                    Mesh3d(keyframe_cloud.mesh.clone()),
                    MeshMaterial3d(keyframe_cloud.material.clone()),
                    Transform::from_translation(position).with_scale(scale),
                    AxisScaled,
                ))
                .id();
            keyframe_cloud.entities.push(id);
            if let Some(start) = prev
                && let Some(line) = spawn_keypath_line(
                    &mut commands,
                    &keyframe_cloud.path_mesh,
                    &keyframe_cloud.path_material,
                    start,
                    position,
                    KEYPATH_RADIUS,
                    axis_scale.0,
                )
            {
                keyframe_cloud.entities.push(line);
            }
            prev = Some(position);
        }
        pending_keyframes.positions.clear();
    }

    // ── landmarks ─────────────────────────────────────────────────----
    cloud.points = std::mem::take(&mut pending_points.points);
    cloud.colors = std::mem::take(&mut pending_points.colors);
    dbg_landmark_rebuild(&cloud.points, display, *scene_scale);
    if !cloud.points.is_empty()
        && let Some(mesh) = meshes.get_mut(&cloud.mesh)
    {
        *mesh = build_landmark_mesh(
            &cloud.points,
            &cloud.colors,
            LANDMARK_HALF * axis_scale.0,
            *scene_scale,
        );
    }
    cloud.built_scale = axis_scale.0;
}

/// A thin cylinder between two points, used for the keyframe path. Uses the
/// shared unit-cylinder mesh, scaled to the segment length and radius so no
/// per-segment mesh assets are created.
fn spawn_keypath_line(
    commands: &mut Commands,
    path_mesh: &Handle<Mesh>,
    path_material: &Handle<StandardMaterial>,
    start: Vec3,
    end: Vec3,
    radius: f32,
    axis_scale: f32,
) -> Option<Entity> {
    let direction = end - start;
    let length = direction.length();
    if length < 1e-6 {
        return None;
    }
    let midpoint = (start + end) / 2.0;
    let rotation = Quat::from_rotation_arc(Vec3::Y, direction.normalize());
    Some(
        commands
            .spawn((
                Mesh3d(path_mesh.clone()),
                MeshMaterial3d(path_material.clone()),
                Transform::from_translation(midpoint)
                    .with_rotation(rotation)
                    .with_scale(Vec3::new(radius * axis_scale, length, radius * axis_scale)),
                KeyPathLine { radius, length },
            ))
            .id(),
    )
}

/// Auto-fit the 3-D camera to encompass the trajectory and the bulk of the
/// landmark cloud (in display units).
fn auto_fit_camera(
    pose_history: Res<PoseHistory>,
    cloud: Res<LandmarkCloud>,
    auto_follow: Res<AutoFollow>,
    scene_scale: Res<SceneScale>,
    mut query: Query<(&mut OrbitCamera3d, &mut Transform)>,
) {
    if !auto_follow.0 {
        return;
    }

    let mut min_pos = Vec3::splat(f32::MAX);
    let mut max_pos = Vec3::splat(f32::MIN);
    let mut any = false;
    let mut include = |p: Vec3| {
        any = true;
        min_pos = min_pos.min(p);
        max_pos = max_pos.max(p);
    };

    for m in &pose_history.frames {
        include(scene_scale.to_display(se3_translation(m)));
    }
    // The p90 radius maps to `SCENE_EXTENT / 2`; including points out to
    // `SCENE_EXTENT` covers the cloud while ignoring stray far triangulations
    // that would otherwise blow the auto-fitted bounds up.
    let cutoff = SCENE_EXTENT as f32;
    for p in &cloud.points {
        let p = scene_scale.to_display(Vec3::from(*p));
        if p.length() <= cutoff {
            include(p);
        }
    }
    if !any {
        return;
    }

    // single point: give it some size
    if min_pos == max_pos {
        min_pos -= Vec3::splat(0.5);
        max_pos += Vec3::splat(0.5);
    }

    let center = (min_pos + max_pos) / 2.0;
    let extent = (max_pos - min_pos).length();
    let distance = (extent * 1.5).max(1.0);

    for (mut orbit, mut transform) in &mut query {
        orbit.distance = distance;
        orbit.focus = center;

        let rot =
            Quat::from_axis_angle(Vec3::Y, orbit.yaw) * Quat::from_axis_angle(Vec3::X, orbit.pitch);
        transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
        transform.look_at(orbit.focus, Vec3::Y);
    }
}

/// Press F to re-enable auto-follow.
fn re_enable_auto_follow(keys: Res<ButtonInput<KeyCode>>, mut auto_follow: ResMut<AutoFollow>) {
    if keys.just_pressed(KeyCode::KeyF) {
        auto_follow.0 = true;
    }
}

fn quit_app(keys: Res<ButtonInput<KeyCode>>, mut exit: MessageWriter<AppExit>) {
    if keys.just_pressed(KeyCode::KeyQ) {
        exit.write(AppExit::Success);
    }
}

// ── 3-D orbit camera systems ────────────────────────────────────────

/// Left-drag rotates the 3-D camera (orbit). Disables auto-follow.
fn orbit_camera_rotate_3d(
    mouse_button_input: Res<ButtonInput<MouseButton>>,
    accumulated_mouse_motion: Res<AccumulatedMouseMotion>,
    windows: Query<&Window>,
    mut query: Query<(&mut OrbitCamera3d, &mut Transform)>,
    mut auto_follow: ResMut<AutoFollow>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        return;
    };
    let split = window.physical_width() as f32 * PANEL_SPLIT;
    if cursor.x < split {
        return;
    }
    if !mouse_button_input.pressed(MouseButton::Left) {
        return;
    }
    let delta = accumulated_mouse_motion.delta;
    if delta.x == 0.0 && delta.y == 0.0 {
        return;
    }
    auto_follow.0 = false;
    for (mut orbit, mut transform) in &mut query {
        orbit.yaw -= delta.x * 0.008;
        orbit.pitch += delta.y * 0.008;
        orbit.pitch = orbit.pitch.clamp(-1.5, 1.5);

        let rot =
            Quat::from_axis_angle(Vec3::Y, orbit.yaw) * Quat::from_axis_angle(Vec3::X, orbit.pitch);
        transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
        transform.look_at(orbit.focus, Vec3::Y);
    }
}

/// Middle-drag pans the 3-D camera. Disables auto-follow.
fn pan_camera_3d(
    mouse_button_input: Res<ButtonInput<MouseButton>>,
    accumulated_mouse_motion: Res<AccumulatedMouseMotion>,
    windows: Query<&Window>,
    mut query: Query<(&mut OrbitCamera3d, &mut Transform)>,
    mut auto_follow: ResMut<AutoFollow>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        return;
    };
    let split = window.physical_width() as f32 * PANEL_SPLIT;
    if cursor.x < split {
        return;
    }
    if !mouse_button_input.pressed(MouseButton::Middle) {
        return;
    }
    let delta = accumulated_mouse_motion.delta;
    if delta.x == 0.0 && delta.y == 0.0 {
        return;
    }
    auto_follow.0 = false;
    for (mut orbit, mut transform) in &mut query {
        let right = transform.rotation * Vec3::X;
        let up = transform.rotation * Vec3::Y;
        let pan_speed = orbit.distance * 0.002;

        orbit.focus -= right * delta.x * pan_speed;
        orbit.focus += up * delta.y * pan_speed;

        let rot =
            Quat::from_axis_angle(Vec3::Y, orbit.yaw) * Quat::from_axis_angle(Vec3::X, orbit.pitch);
        transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
        transform.look_at(orbit.focus, Vec3::Y);
    }
}

/// Scroll zooms the 3-D camera. Disables auto-follow.
fn zoom_camera_3d(
    accumulated_mouse_scroll: Res<AccumulatedMouseScroll>,
    windows: Query<&Window>,
    mut query: Query<(&mut OrbitCamera3d, &mut Transform)>,
    mut auto_follow: ResMut<AutoFollow>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        return;
    };
    let split = window.physical_width() as f32 * PANEL_SPLIT;
    if cursor.x < split {
        return;
    }
    let sy = accumulated_mouse_scroll.delta.y;
    if sy == 0.0 {
        return;
    }
    auto_follow.0 = false;
    for (mut orbit, mut transform) in &mut query {
        let zoom_factor = 1.0_f32 + sy.abs() * 0.05;
        if sy > 0.0 {
            orbit.distance /= zoom_factor;
        } else {
            orbit.distance *= zoom_factor;
        }
        orbit.distance = orbit.distance.clamp(0.05, 5000.0);

        let rot =
            Quat::from_axis_angle(Vec3::Y, orbit.yaw) * Quat::from_axis_angle(Vec3::X, orbit.pitch);
        transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
        transform.look_at(orbit.focus, Vec3::Y);
    }
}

// ── 2-D camera systems (with viewport guard) ────────────────────────

/// Right-drag pans the 2-D camera (only in left viewport).
fn orbit_camera_pan_2d(
    mouse_button_input: Res<ButtonInput<MouseButton>>,
    accumulated_mouse_motion: Res<AccumulatedMouseMotion>,
    windows: Query<&Window>,
    mut q: Query<&mut Transform, With<OrbitCamera2d>>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        return;
    };
    let split = window.physical_width() as f32 * PANEL_SPLIT;
    if cursor.x >= split {
        return;
    }
    if !mouse_button_input.pressed(MouseButton::Right) {
        return;
    }
    let delta = accumulated_mouse_motion.delta;
    if delta.x == 0.0 && delta.y == 0.0 {
        return;
    }
    for mut tf in &mut q {
        tf.translation.x -= delta.x * 0.5;
        tf.translation.y += delta.y * 0.5;
    }
}

/// Scroll zooms the video sprite (only in left viewport).
fn zoom_video(
    accumulated_mouse_scroll: Res<AccumulatedMouseScroll>,
    windows: Query<&Window>,
    mut q: Query<&mut Transform, (With<VideoSprite>, Without<OrbitCamera2d>)>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        return;
    };
    let split = window.physical_width() as f32 * PANEL_SPLIT;
    if cursor.x >= split {
        return;
    }
    let sy = accumulated_mouse_scroll.delta.y;
    if sy == 0.0 {
        return;
    }
    for mut tf in &mut q {
        let factor = 1.0 + sy.abs() * 0.06;
        if sy > 0.0 {
            tf.scale.x /= factor;
            tf.scale.y /= factor;
        } else {
            tf.scale.x *= factor;
            tf.scale.y *= factor;
        }
        let s = tf.scale.x.clamp(0.1, 10.0);
        tf.scale.x = s;
        tf.scale.y = s;
    }
}
/// +/- keys adjust the visual size of the camera axis and the landmark and
/// keyframe clouds immediately. Matches the layout-aware logical key so it
/// works on non-US keyboard layouts, with the numpad keys as fallback.
fn adjust_axis_scale(
    mut inputs: MessageReader<KeyboardInput>,
    mut axis_scale: ResMut<AxisScale>,
    mut query: Query<&mut Transform, With<AxisScaled>>,
    mut line_query: Query<(&mut Transform, &KeyPathLine), Without<AxisScaled>>,
) {
    let mut plus = false;
    let mut minus = false;
    for ev in inputs.read() {
        if !ev.state.is_pressed() || ev.repeat {
            continue;
        }
        match &ev.logical_key {
            Key::Character(c) if c.as_str() == "+" || c.as_str() == "=" => plus = true,
            Key::Character(c) if c.as_str() == "-" || c.as_str() == "_" => minus = true,
            _ => match ev.key_code {
                KeyCode::NumpadAdd => plus = true,
                KeyCode::NumpadSubtract => minus = true,
                _ => {}
            },
        }
    }
    if !plus && !minus {
        return;
    }

    if plus {
        axis_scale.0 = (axis_scale.0 * 1.25).min(1000.0);
    }
    if minus {
        axis_scale.0 = (axis_scale.0 / 1.25).max(0.05);
    }
    let s = Vec3::splat(axis_scale.0);
    eprintln!("[axis] scale={:.3}", axis_scale.0);

    for mut tf in &mut query {
        tf.scale = s;
    }
    // Keypath lines: thickness only, so they stay anchored at their ends.
    for (mut tf, line) in &mut line_query {
        tf.scale = Vec3::new(
            line.radius * axis_scale.0,
            line.length,
            line.radius * axis_scale.0,
        );
    }
}

// ── helpers ──────────────────────────────────────────────────────────

/// Build the whole landmark cloud as one triangle-list mesh: a tiny cube per
/// point, coloured by that point's sampled frame pixel.
fn build_landmark_mesh(
    points: &[[f32; 3]],
    colors: &[[f32; 4]],
    half: f32,
    scene: SceneScale,
) -> Mesh {
    const CORNERS: [[f32; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    const FACES: [[u32; 3]; 12] = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 6, 2],
        [3, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let white = [1.0, 1.0, 1.0, 1.0];
    // A `StandardMaterial` (even `unlit`) renders through Bevy's deferred
    // pipeline, whose `pbr_prepass_pipeline` needs a normal varying. A mesh
    // without `Mesh::ATTRIBUTE_NORMAL` makes the vertex stage fail to feed the
    // fragment stage and wgpu aborts the process, so emit a normal per vertex.
    // Each cube corner points outward along its own diagonal, so the corner
    // offset (all components ±1) is already the normal up to `1/sqrt(3)`.
    let inv_sqrt3 = 1.0 / 3.0f32.sqrt();
    let mut positions = Vec::with_capacity(points.len() * 8);
    let mut normals = Vec::with_capacity(points.len() * 8);
    let mut vertex_colors = Vec::with_capacity(points.len() * 8);
    let mut indices = Vec::with_capacity(points.len() * 36);
    for (i, p) in points.iter().enumerate() {
        let color = colors.get(i).copied().unwrap_or(white);
        let base = positions.len() as u32;
        let center = scene.to_display(Vec3::from(*p)).to_array();
        for corner in CORNERS {
            positions.push([
                center[0] + corner[0] * half,
                center[1] + corner[1] * half,
                center[2] + corner[2] * half,
            ]);
            normals.push([
                corner[0] * inv_sqrt3,
                corner[1] * inv_sqrt3,
                corner[2] * inv_sqrt3,
            ]);
            vertex_colors.push(color);
        }
        for face in FACES {
            indices.extend_from_slice(&[base + face[0], base + face[1], base + face[2]]);
        }
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    let n_pos = positions.len();
    let n_col = vertex_colors.len();
    let n_idx = indices.len();
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vertex_colors);
    eprintln!(
        "[dbg] build_landmark_mesh points={} positions={} colors={} indices={}",
        points.len(),
        n_pos,
        n_col,
        n_idx
    );
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Debug: one line per landmark-cloud rebuild. Radii are measured from the
/// scene centre the cloud is displayed around, not from the world origin,
/// which is just the first camera.
fn dbg_landmark_rebuild(points: &[[f32; 3]], display: f32, scene: SceneScale) {
    let radius = |p: &[f32; 3]| {
        (f64::from(p[0]) - scene.center[0])
            .hypot(f64::from(p[1]) - scene.center[1])
            .hypot(f64::from(p[2]) - scene.center[2])
    };
    let mut radii: Vec<f64> = points.iter().map(radius).collect();
    radii.sort_by(f64::total_cmp);
    let at = |q: f64| radii.get(((radii.len() - 1) as f64 * q) as usize).copied();
    // Principal spreads of the bulk (inside the p90 radius, so stray
    // triangulations don't dominate): sd1 >> sd2 ~= sd3 means a line,
    // sd1 ~= sd2 >> sd3 a plane.
    let mut spread = [0.0f64; 3];
    let cutoff = at(0.9).unwrap_or(f64::MAX);
    let bulk: Vec<&[f32; 3]> = points.iter().filter(|p| radius(p) <= cutoff).collect();
    let n = bulk.len() as f64;
    if n > 2.0 {
        let mut mean = [0.0f64; 3];
        for p in &bulk {
            for (i, m) in mean.iter_mut().enumerate() {
                *m += p[i] as f64 / n;
            }
        }
        let mut cov = nalgebra::Matrix3::<f64>::zeros();
        for p in &bulk {
            let d = nalgebra::Vector3::new(
                p[0] as f64 - mean[0],
                p[1] as f64 - mean[1],
                p[2] as f64 - mean[2],
            );
            cov += d * d.transpose() / n;
        }
        let mut eig: Vec<f64> = cov.symmetric_eigen().eigenvalues.iter().copied().collect();
        eig.sort_by(|a, b| b.total_cmp(a));
        for i in 0..3 {
            spread[i] = eig[i].max(0.0).sqrt();
        }
    }
    eprintln!(
        "[dbg] rebuild cloud points={} display={:.4} radius p50={:?} p90={:?} max={:?} spread sd=({:.2}, {:.2}, {:.2})",
        points.len(),
        display,
        at(0.5),
        at(0.9),
        at(1.0),
        spread[0],
        spread[1],
        spread[2],
    );
}

/// Linear RGBA of the BGR frame pixel nearest `(u, v)`.
fn sample_frame_color(frame: &opencv::core::Mat, u: f64, v: f64) -> Option<[f32; 4]> {
    let x = u.round() as i32;
    let y = v.round() as i32;
    if x < 0 || y < 0 || x >= frame.cols() || y >= frame.rows() || frame.channels() < 3 {
        return None;
    }
    let [b, g, r] = frame.at_2d::<opencv::core::Vec3b>(y, x).ok()?.0;
    Some([srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), 1.0])
}

fn srgb_to_linear(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn se3_translation(m: &[f64; 16]) -> Vec3 {
    Vec3::new(m[12] as f32, m[13] as f32, m[14] as f32)
}

fn se3_rotation_quat(m: &[f64; 16]) -> Quat {
    // column-major 4×4 → nalgebra-like indexing  m[col*4 + row]
    let r = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
    mat3_to_quat(&r)
}

fn mat3_to_quat(m: &[[f64; 3]; 3]) -> Quat {
    let trace = m[0][0] + m[1][1] + m[2][2];
    if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        let inv_s = 1.0 / s;
        Quat::from_xyzw(
            (m[2][1] - m[1][2]) as f32 * inv_s as f32,
            (m[0][2] - m[2][0]) as f32 * inv_s as f32,
            (m[1][0] - m[0][1]) as f32 * inv_s as f32,
            s as f32 * 0.25,
        )
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        let inv_s = 1.0 / s;
        Quat::from_xyzw(
            s as f32 * 0.25,
            (m[0][1] + m[1][0]) as f32 * inv_s as f32,
            (m[0][2] + m[2][0]) as f32 * inv_s as f32,
            (m[2][1] - m[1][2]) as f32 * inv_s as f32,
        )
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        let inv_s = 1.0 / s;
        Quat::from_xyzw(
            (m[0][1] + m[1][0]) as f32 * inv_s as f32,
            s as f32 * 0.25,
            (m[1][2] + m[2][1]) as f32 * inv_s as f32,
            (m[0][2] - m[2][0]) as f32 * inv_s as f32,
        )
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        let inv_s = 1.0 / s;
        Quat::from_xyzw(
            (m[0][2] + m[2][0]) as f32 * inv_s as f32,
            (m[1][2] + m[2][1]) as f32 * inv_s as f32,
            s as f32 * 0.25,
            (m[1][0] - m[0][1]) as f32 * inv_s as f32,
        )
    }
}
