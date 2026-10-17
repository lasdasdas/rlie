use bevy::camera::Viewport;
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::window::MonitorSelection;
use opencv::prelude::*;
use std::sync::{Mutex, mpsc};
use std::thread;

use rsophus::orb::{
    FrameFeatures, MatchConfig, OrbExtractor, VideoSource, calibrated_camera_matrix,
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

// ── 3-D axis geometry ───────────────────────────────────────────────
const AXIS_SHAFT_RADIUS: f32 = 0.003;
const AXIS_SHAFT_LEN: f32 = 0.05;
const AXIS_HEAD_RADIUS: f32 = 0.008;
const AXIS_HEAD_LEN: f32 = 0.015;
const POSE_SPHERE_RADIUS: f32 = 0.01;
const TRAJ_LINE_RADIUS: f32 = 0.004;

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
    carried_frames: u64,
    abs_matrix: [f64; 16],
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

// ── components ───────────────────────────────────────────────────────
#[derive(Component)]
struct OrbitCamera2d;

#[derive(Component)]
struct VideoSprite;

#[derive(Component)]
struct InfoText;

#[derive(Component)]
struct StatsText;

#[derive(Component)]
struct OrbitCamera3d {
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
}

// ── main ─────────────────────────────────────────────────────────────
fn main() {
    let video_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "datasets/V1_01_easy.mp4".to_string());

    let (tx, rx) = mpsc::channel::<VizFrame>();

    thread::spawn(move || video_thread(video_path, tx));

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
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                poll_frame,
                update_3d_poses,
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
}

// ── video processing thread ──────────────────────────────────────────
fn video_thread(path: String, tx: mpsc::Sender<VizFrame>) {
    loop {
        let mut video = match VideoSource::new(&path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("failed to open video: {e}");
                return;
            }
        };
        let mut extractor = match OrbExtractor::with_params(4000, 1.2, 8, 20) {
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
            ratio_threshold: 0.7,
            min_inliers: 15,
            max_rot_angle: 0.5,
            ransac_threshold: 1.5,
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
                    carried_frames: traj.carried_frames,
                    abs_matrix,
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

// ── Bevy setup ───────────────────────────────────────────────────────
fn setup(mut commands: Commands, mut images: ResMut<Assets<Image>>, windows: Query<&Window>) {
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
fn poll_frame(
    receiver: Res<FrameReceiver>,
    mut images: ResMut<Assets<Image>>,
    mut sprite_q: Query<&mut Sprite, With<VideoSprite>>,
    mut info_q: Query<&mut Text, With<InfoText>>,
    mut stats_q: Query<&mut Text, (With<StatsText>, Without<InfoText>)>,
    mut latest_pose: ResMut<LatestPose>,
) {
    let mut latest: Option<VizFrame> = None;
    {
        let rx = receiver.rx.lock().unwrap();
        while let Ok(f) = rx.try_recv() {
            latest = Some(f);
        }
    }
    let frame = match latest {
        Some(f) => f,
        None => return,
    };

    // ── texture ──────────────────────────────────────────────────────
    if let Ok(mut sprite) = sprite_q.single_mut()
        && let Some(img) = images.get_mut(&sprite.image)
    {
        if img.width() != frame.width || img.height() != frame.height {
            img.texture_descriptor.size = Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            };
            img.data = Some(frame.rgba);
            sprite.custom_size = Some(Vec2::new(frame.width as f32, frame.height as f32));
        } else {
            img.data = Some(frame.rgba);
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
        *text = Text::new(format!(
            "frame       : {}\n\
             keypoints   : {}\n\
             matches     : {}\n\
             rotation    : {:.1}°\n\
             status      : {}\n\
             abs_t       : {:.4}\n\n\
             pairs       : {}\n\
             lost        : {}\n\
             carried     : {}\n\
             match rate  : {:.1}%",
            frame.frame_id,
            frame.keypoint_count,
            frame.match_count,
            frame.rot_deg,
            frame.status,
            frame.abs_t,
            frame.total_pairs,
            frame.lost_frames,
            frame.carried_frames,
            match_rate,
        ));
    }

    // ── latest pose for 3-D ──────────────────────────────────────────
    latest_pose.matrix = frame.abs_matrix;
    latest_pose.frame_id = frame.frame_id;
}

/// Spawn RGB axes and trajectory lines for new poses.
fn update_3d_poses(
    latest_pose: Res<LatestPose>,
    axis_scale: Res<AxisScale>,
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

    let pos = se3_translation(&matrix);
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

    let parent = commands.spawn(Transform::default()).id();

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

    // ── trajectory line from previous pose ───────────────────────────
    if let Some(prev) = prev_pos {
        let start = prev;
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

/// Auto-fit the 3-D camera to encompass all poses.
fn auto_fit_camera(
    pose_history: Res<PoseHistory>,
    auto_follow: Res<AutoFollow>,
    mut query: Query<(&mut OrbitCamera3d, &mut Transform)>,
) {
    if !auto_follow.0 || pose_history.frames.is_empty() {
        return;
    }

    let mut min_pos = Vec3::splat(f32::MAX);
    let mut max_pos = Vec3::splat(f32::MIN);

    for m in &pose_history.frames {
        let p = se3_translation(m);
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

/// +/- keys adjust the axis scale for 3-D pose axes.
fn adjust_axis_scale(world: &mut World) {
    let plus = world
        .resource::<ButtonInput<KeyCode>>()
        .just_pressed(KeyCode::Equal)
        || world
            .resource::<ButtonInput<KeyCode>>()
            .just_pressed(KeyCode::NumpadAdd);
    let minus = world
        .resource::<ButtonInput<KeyCode>>()
        .just_pressed(KeyCode::Minus)
        || world
            .resource::<ButtonInput<KeyCode>>()
            .just_pressed(KeyCode::NumpadSubtract);
    if !plus && !minus {
        return;
    }

    let mut axis_scale = world.resource_mut::<AxisScale>();
    if plus {
        axis_scale.0 = (axis_scale.0 * 1.25).min(10.0);
    }
    if minus {
        axis_scale.0 = (axis_scale.0 / 1.25).max(0.05);
    }
    let s = Vec3::splat(axis_scale.0);
    eprintln!("[axis] scale={:.3}", axis_scale.0);

    let entities = world.resource::<AxisEntities>().0.clone();
    for entity in &entities {
        if let Some(mut tf) = world.get_mut::<Transform>(*entity) {
            tf.scale = s;
        }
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
