use bevy::camera::Viewport;
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::window::MonitorSelection;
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
const COLOR_VERTEX_3D: Color = Color::srgb(0.0, 1.0, 1.0);
const COLOR_LANDMARK: Color = Color::srgb(0.3, 0.95, 0.55);
const COLOR_KEYFRAME: Color = Color::srgb(1.0, 0.65, 0.1);
const COLOR_KEYPATH: Color = Color::srgb(0.15, 0.4, 0.9);

// ── 3-D geometry ─────────────────────────────────────────────────────
const LANDMARK_RADIUS: f32 = 0.012;
const KEYFRAME_RADIUS: f32 = 0.02;
const KEYPATH_RADIUS: f32 = 0.03;
/// Target diagonal extent of the normalized SLAM scene, in display units.
const SCENE_EXTENT: f64 = 4.0;

// ── 3-D axis geometry ───────────────────────────────────────────────
const AXIS_SHAFT_RADIUS: f32 = 0.003;
const AXIS_SHAFT_LEN: f32 = 0.05;
const AXIS_HEAD_RADIUS: f32 = 0.008;
const AXIS_HEAD_LEN: f32 = 0.015;
const POSE_SPHERE_RADIUS: f32 = 0.01;
const TRAJ_LINE_RADIUS: f32 = 0.012;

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

#[derive(Resource)]
struct AxisEntities(Vec<Entity>);

#[derive(Resource)]
struct AutoFollow(bool);

#[derive(Resource)]
struct LandmarkCloud {
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
    entities: Vec<Entity>,
}

/// Points handed over by the newest SLAM frame, consumed by `update_slam_scene`.
#[derive(Resource, Default)]
struct PendingPoints {
    sync: bool,
    points: Vec<[f32; 3]>,
}

/// Whole-path keyframe positions handed over with each SLAM sync frame.
#[derive(Resource, Default)]
struct PendingKeyframes {
    positions: Vec<[f32; 3]>,
}

/// Maps raw map-unit coordinates to display units so the normalized scene
/// (keyframes, landmarks, camera) is always on screen: display = raw * factor.
/// Re-estimated from the scene AABB on every landmark/keyframe resync.
#[derive(Resource)]
struct SceneScale(f64);

impl Default for SceneScale {
    fn default() -> Self {
        Self(1.0)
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

/// Visual elements whose size follows the +/- `AxisScale` multiplier
/// (camera axis, landmark dots, keyframe dots). Keypath lines are
/// endpoint-anchored and excluded.
#[derive(Component)]
struct AxisScaled;

/// Keypath cylinders: rescaled thickness-only (local X/Z) so they stay
/// anchored between the keyframe dots.
#[derive(Component)]
struct KeyPathLine;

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
                mode: bevy::window::WindowMode::BorderlessFullscreen(MonitorSelection::Current),
                ..default()
            }),
            ..default()
        }))
        .insert_resource(ClearColor(COLOR_BG))
        .insert_resource(FrameReceiver { rx: Mutex::new(rx) })
        .insert_resource(LatestPose::default())
        .insert_resource(PoseHistory::default())
        .insert_resource(AxisScale(1.0))
        .insert_resource(AxisEntities(Vec::new()))
        .insert_resource(AutoFollow(true))
        .insert_resource(SlamMode(slam))
        .insert_resource(SceneScale::default())
        .insert_resource(PendingPoints::default())
        .insert_resource(PendingKeyframes::default())
        .add_systems(Startup, setup)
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

        let mut tracker = match MapTracker::new(k_matrix, TrackerConfig::default()) {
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
        let mut keyframe_positions: Vec<[f32; 3]> = Vec::new();

        while let Ok(Some(frame)) = video.next_frame() {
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
            let pose = result.pose;

            // Relative rotation to the previous frame, in degrees.
            let rot_deg = pose
                .as_ref()
                .zip(prev_pose.as_ref())
                .map(|(curr, prev)| relative_rot_deg(prev, curr))
                .unwrap_or(0.0);

            if let Some(p) = pose {
                last_matrix = pose_matrix(p);
                prev_pose = Some(p);
                // The local map only keeps the newest keyframes; the viewer
                // wants the whole path, so record each keyframe's position.
                if result.keyframe.is_some() {
                    keyframe_positions.push([
                        last_matrix[12] as f32,
                        last_matrix[13] as f32,
                        last_matrix[14] as f32,
                    ]);
                }
            }

            // Refresh the landmark cloud in the 3-D view on keyframes and
            // every 25 frames, as a compromise between freshness and churn.
            let sync_points = result.keyframe.is_some() || result.frame_id % 25 == 0;
            let points = if sync_points {
                tracker
                    .map_points()
                    .filter(|p| !p.bad)
                    .map(|p| {
                        [
                            p.position[0] as f32,
                            p.position[1] as f32,
                            p.position[2] as f32,
                        ]
                    })
                    .collect()
            } else {
                Vec::new()
            };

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
                    kf_positions: if sync_points {
                        keyframe_positions.clone()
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
    let landmark_mesh = meshes.add(Sphere::new(LANDMARK_RADIUS));
    let landmark_material = materials.add(StandardMaterial {
        base_color: COLOR_LANDMARK,
        emissive: LinearRgba::from(COLOR_LANDMARK),
        unlit: true,
        ..default()
    });
    commands.insert_resource(LandmarkCloud {
        mesh: landmark_mesh,
        material: landmark_material,
        entities: Vec::new(),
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
    commands.insert_resource(KeyframeCloud {
        mesh: keyframe_mesh,
        material: keyframe_material,
        path_material: keypath_material,
        entities: Vec::new(),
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
    mut latest_pose: ResMut<LatestPose>,
    mut pending_points: ResMut<PendingPoints>,
    mut pending_keyframes: ResMut<PendingKeyframes>,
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
}

/// Spawn RGB axes (and trajectory lines in two-view mode) for new poses.
#[allow(clippy::too_many_arguments)]
fn update_3d_poses(
    latest_pose: Res<LatestPose>,
    axis_scale: Res<AxisScale>,
    scene_scale: Res<SceneScale>,
    slam_mode: Res<SlamMode>,
    mut pose_history: ResMut<PoseHistory>,
    mut axis_entities: ResMut<AxisEntities>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if latest_pose.frame_id == pose_history.last_processed {
        return;
    }

    let matrix = latest_pose.matrix;
    pose_history.last_processed = latest_pose.frame_id;

    let prev_pos = pose_history.frames.last().map(se3_translation);
    pose_history.frames.push(matrix);

    // Raw map units → display units; two-view mode stays at factor 1.
    let display = scene_scale.0 as f32;
    let pos = se3_translation(&matrix) * display;
    let rot = se3_rotation_quat(&matrix);
    let s = Vec3::splat(axis_scale.0);

    let x_rot = Quat::from_rotation_arc(Vec3::Y, Vec3::X);
    let y_rot = Quat::from_rotation_arc(Vec3::Y, Vec3::Y);
    let z_rot = Quat::from_rotation_arc(Vec3::Y, Vec3::Z);

    let shaft_len = Vec3::Y * (AXIS_SHAFT_LEN / 2.0);
    let head_len = Vec3::Y * (AXIS_SHAFT_LEN + AXIS_HEAD_LEN / 2.0);

    // Despawn old axis parent entities recursively
    for entity in &axis_entities.0 {
        commands.entity(*entity).despawn();
    }
    axis_entities.0.clear();

    // Parent needs the visibility components its mesh children carry,
    // otherwise B0004 (inconsistent hierarchy) fires on every rebuild.
    let parent = commands
        .spawn((
            Transform::default(),
            Visibility::default(),
            InheritedVisibility::default(),
            ViewVisibility::default(),
            AxisScaled,
        ))
        .id();

    // center sphere
    commands.entity(parent).with_children(|children| {
        children.spawn((
            Mesh3d(meshes.add(Sphere::new(POSE_SPHERE_RADIUS))),
            MeshMaterial3d(materials.add(COLOR_VERTEX_3D)),
            Transform::IDENTITY,
        ));

        // X axis — Red
        children.spawn((
            Mesh3d(meshes.add(Cylinder::new(AXIS_SHAFT_RADIUS, AXIS_SHAFT_LEN))),
            MeshMaterial3d(materials.add(COLOR_AXIS_X)),
            Transform::from_translation(x_rot * shaft_len).with_rotation(x_rot),
        ));
        children.spawn((
            Mesh3d(meshes.add(Cone::new(AXIS_HEAD_RADIUS, AXIS_HEAD_LEN))),
            MeshMaterial3d(materials.add(COLOR_AXIS_X)),
            Transform::from_translation(x_rot * head_len).with_rotation(x_rot),
        ));

        // Y axis — Green
        children.spawn((
            Mesh3d(meshes.add(Cylinder::new(AXIS_SHAFT_RADIUS, AXIS_SHAFT_LEN))),
            MeshMaterial3d(materials.add(COLOR_AXIS_Y)),
            Transform::from_translation(y_rot * shaft_len).with_rotation(y_rot),
        ));
        children.spawn((
            Mesh3d(meshes.add(Cone::new(AXIS_HEAD_RADIUS, AXIS_HEAD_LEN))),
            MeshMaterial3d(materials.add(COLOR_AXIS_Y)),
            Transform::from_translation(y_rot * head_len).with_rotation(y_rot),
        ));

        // Z axis — Blue
        children.spawn((
            Mesh3d(meshes.add(Cylinder::new(AXIS_SHAFT_RADIUS, AXIS_SHAFT_LEN))),
            MeshMaterial3d(materials.add(COLOR_AXIS_Z)),
            Transform::from_translation(z_rot * shaft_len).with_rotation(z_rot),
        ));
        children.spawn((
            Mesh3d(meshes.add(Cone::new(AXIS_HEAD_RADIUS, AXIS_HEAD_LEN))),
            MeshMaterial3d(materials.add(COLOR_AXIS_Z)),
            Transform::from_translation(z_rot * head_len).with_rotation(z_rot),
        ));
    });

    commands.entity(parent).insert(
        Transform::from_translation(pos)
            .with_rotation(rot)
            .with_scale(s),
    );
    axis_entities.0.push(parent);

    // ── trajectory line from previous pose (two-view only; SLAM draws
    //    the whole keyframe path in `update_slam_scene`) ───────────────
    if !slam_mode.0
        && let Some(prev) = prev_pos
    {
        let start = prev * display;
        let end = pos;
        let direction = end - start;
        let length = direction.length();
        if length > 1e-6 {
            let midpoint = (start + end) / 2.0;
            let rotation = Quat::from_rotation_arc(Vec3::Y, direction.normalize());
            commands.spawn((
                Mesh3d(meshes.add(Cylinder::new(TRAJ_LINE_RADIUS, length))),
                MeshMaterial3d(materials.add(COLOR_TRAJECTORY)),
                Transform::from_translation(midpoint).with_rotation(rotation),
            ));
        }
    }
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
    if !pending_points.sync {
        return;
    }
    pending_points.sync = false;

    let fresh_keyframes = !pending_keyframes.positions.is_empty();

    // ── scene normalization from the AABB of everything on screen ────
    let mut new_factor = scene_scale.0;
    {
        let mut min = [f64::MAX; 3];
        let mut max = [f64::MIN; 3];
        let mut include = |p: [f32; 3]| {
            for i in 0..3 {
                min[i] = min[i].min(p[i] as f64);
                max[i] = max[i].max(p[i] as f64);
            }
        };
        for p in &pending_keyframes.positions {
            include(*p);
        }
        for p in &pending_points.points {
            include(*p);
        }
        if camera_pose.frame_id != u64::MAX {
            let t = se3_translation(&camera_pose.matrix);
            include([t.x, t.y, t.z]);
        }

        if min[0] <= max[0] {
            let d = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
            let extent = d[0].hypot(d[1]).hypot(d[2]);
            if extent > 1e-9 {
                // factor only ever decreases, so the scene shrinks to fit
                // and never scale-jumps back up mid-run
                new_factor = scene_scale.0.min(SCENE_EXTENT / extent);
            }
        }
    }
    scene_scale.0 = new_factor;

    let display = scene_scale.0 as f32;
    let scale = Vec3::splat(axis_scale.0);
    // Lines grow in thickness only: X/Z scale (radius), Y stays 1 (length).
    let line_scale = Vec3::new(axis_scale.0, 1.0, axis_scale.0);

    // ── keyframes + their connecting path ─────────────────────────────
    for entity in keyframe_cloud.entities.drain(..) {
        commands.entity(entity).despawn();
    }
    if fresh_keyframes {
        let mut prev: Option<Vec3> = None;
        for kf in &pending_keyframes.positions {
            let position = Vec3::from(*kf) * display;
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
                    &mut meshes,
                    &keyframe_cloud.path_material.clone(),
                    start,
                    position,
                    KEYPATH_RADIUS,
                    line_scale,
                )
            {
                keyframe_cloud.entities.push(line);
            }
            prev = Some(position);
        }
        pending_keyframes.positions.clear();
    }

    // ── landmarks ─────────────────────────────────────────────────----
    for entity in cloud.entities.drain(..) {
        commands.entity(entity).despawn();
    }
    for point in pending_points.points.drain(..) {
        let id = commands
            .spawn((
                Mesh3d(cloud.mesh.clone()),
                MeshMaterial3d(cloud.material.clone()),
                Transform::from_translation(Vec3::from(point) * display).with_scale(scale),
                AxisScaled,
            ))
            .id();
        cloud.entities.push(id);
    }
}

/// A thin cylinder between two points, used for the keyframe path. Rescaled
/// thickness-only on +/- (the `scale` argument's X/Z), staying anchored.
fn spawn_keypath_line(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    path_material: &Handle<StandardMaterial>,
    start: Vec3,
    end: Vec3,
    radius: f32,
    scale: Vec3,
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
                Mesh3d(meshes.add(Cylinder::new(radius, length))),
                MeshMaterial3d(path_material.clone()),
                Transform::from_translation(midpoint)
                    .with_rotation(rotation)
                    .with_scale(scale),
                KeyPathLine,
            ))
            .id(),
    )
}

/// Auto-fit the 3-D camera to encompass all poses (in display units).
fn auto_fit_camera(
    pose_history: Res<PoseHistory>,
    auto_follow: Res<AutoFollow>,
    scene_scale: Res<SceneScale>,
    mut query: Query<(&mut OrbitCamera3d, &mut Transform)>,
) {
    if !auto_follow.0 || pose_history.frames.is_empty() {
        return;
    }

    let display = scene_scale.0 as f32;
    let mut min_pos = Vec3::splat(f32::MAX);
    let mut max_pos = Vec3::splat(f32::MIN);

    for m in &pose_history.frames {
        let p = se3_translation(m) * display;
        min_pos = min_pos.min(p);
        max_pos = max_pos.max(p);
    }

    // single point: give it some size
    if min_pos == max_pos {
        min_pos -= Vec3::splat(0.5);
        max_pos += Vec3::splat(0.5);
    }

    let center = (min_pos + max_pos) / 2.0;
    let extent = (max_pos - min_pos).length();
    let distance = (extent * 1.5).max(0.5);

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
    mut line_query: Query<&mut Transform, (With<KeyPathLine>, Without<AxisScaled>)>,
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
    for mut tf in &mut line_query {
        tf.scale = Vec3::new(axis_scale.0, 1.0, axis_scale.0);
    }
}

// ── helpers ──────────────────────────────────────────────────────────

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
