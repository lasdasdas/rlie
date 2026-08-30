use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
#[cfg(feature = "viz")]
use bevy::prelude::*;
use rsophus::solvers::bayes_solver::BayesSolver;
use rsophus::solvers::graph::Graph;
use rsophus::solvers::solver_traits::{LM, LMOpts, SolverTraits};
use rsophus::solvers::sparse_solver::SparseSolver;
use std::collections::HashMap;

// === COLORS ===
const COLOR_PANEL_LEFT: Color = Color::srgb(0.35, 0.35, 0.35);
const COLOR_BG_3D: Color = Color::srgb(0.02, 0.02, 0.02);
const COLOR_AXIS_X: Color = Color::srgb(1.0, 0.0, 0.0);
const COLOR_AXIS_Y: Color = Color::srgb(0.0, 1.0, 0.0);
const COLOR_AXIS_Z: Color = Color::srgb(0.0, 0.0, 1.0);
const COLOR_VERTEX: Color = Color::srgb(0.0, 1.0, 1.0);
const COLOR_TEXT: Color = Color::srgb(1.0, 1.0, 1.0);
const COLOR_HIGHLIGHT: Color = Color::srgb(1.0, 1.0, 1.0);

use rsophus::io::parse_to_solver;
use rsophus::lie_types::se3::SE3;
use rsophus::vertices::vertex::{LieVertex, VertexTrait};

#[derive(Component)]
struct OrbitCamera {
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
}

#[derive(Component)]
struct GraphVertex {
    id: usize,
    position: Vec3,
}

#[derive(Component)]
struct GraphEdge {
    id: usize,
    error: f64,
    vertices: Vec<usize>,
}

#[derive(Component)]
struct InfoPanel;

#[derive(Component)]
struct InfoText;

#[derive(Component)]
struct Highlighted;

#[derive(Resource)]
struct GraphData {
    solver: Graph,
    vertex_entities: HashMap<usize, Entity>,
    edge_entities: HashMap<usize, Entity>,
    original_solver: Option<Graph>,
    vertex_positions: HashMap<usize, Vec3>,
    max_error: f64,
    min_error: f64,
    hovered_vertex: Option<usize>,
    hovered_edge: Option<usize>,
}

impl Default for GraphData {
    fn default() -> Self {
        Self {
            solver: Graph::default(),
            vertex_entities: HashMap::new(),
            edge_entities: HashMap::new(),
            original_solver: None,
            vertex_positions: HashMap::new(),
            max_error: 1.0,
            min_error: 0.0,
            hovered_vertex: None,
            hovered_edge: None,
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let g2o_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "./src/rsophus/io/data/MIT.g2o".to_string());

    let solver = parse_to_solver(g2o_path).expect("Failed to parse g2o file");

    let mut app = App::new();
    app.insert_resource(GraphData {
        solver,
        vertex_entities: HashMap::new(),
        edge_entities: HashMap::new(),
        original_solver: None,
        vertex_positions: HashMap::new(),
        max_error: 1.0,
        min_error: 0.0,
        hovered_vertex: None,
        hovered_edge: None,
    });

    app.add_plugins(DefaultPlugins)
        .insert_resource(ClearColor(COLOR_BG_3D))
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                orbit_camera_right_drag,
                pan_camera_middle_drag,
                zoom_camera_scroll,
                handle_hover,
                handle_optimize,
            ),
        )
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut graph_data: ResMut<GraphData>,
) {
    let mut min_pos = Vec3::splat(f32::MAX);
    let mut max_pos = Vec3::splat(f32::MIN);

    for vertex in graph_data.solver.vertices.values() {
        let pos = extract_se3_position(vertex);
        min_pos = min_pos.min(pos);
        max_pos = max_pos.max(pos);
    }

    if min_pos.x == f32::MAX {
        min_pos = Vec3::splat(-5.0);
        max_pos = Vec3::splat(5.0);
    }

    let center = (min_pos + max_pos) / 2.0;
    let size = (max_pos - min_pos).length();
    let distance = size.max(10.0) * 1.5;

    commands.spawn((
        PointLight {
            intensity: 1500.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0),
    ));

    // 3D Camera
    commands.spawn((
        Camera3d::default(),
        GlobalTransform::default(),
        Transform::from_xyz(center.x, center.y + distance * 0.3, center.z + distance)
            .looking_at(center, Vec3::Y),
        OrbitCamera {
            yaw: 0.0,
            pitch: -0.3,
            distance,
            focus: center,
        },
    ));

    // Store original solver and spawn initial graph
    graph_data.original_solver = Some(graph_data.solver.clone());
    spawn_graph(
        &mut commands,
        &mut meshes,
        &mut materials,
        &mut graph_data,
        false,
    );

    // Left panel for info
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(0.0),
                width: Val::Percent(25.0),
                height: Val::Percent(100.0),
                display: Display::Flex,
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::FlexStart,
                align_items: AlignItems::FlexStart,
                padding: UiRect::all(Val::Px(20.0)),
                ..default()
            },
            BackgroundColor(COLOR_PANEL_LEFT),
            InfoPanel,
        ))
        .with_children(|parent| {
            parent.spawn((
                Text::new("Controls:\n\nRight-drag: Rotate\nMiddle-drag: Pan\nScroll: Zoom\nSpace: LM\nEnter: Bayes\nL: LMBayes"),
                TextFont {
                    font_size: 20.0,
                    ..default()
                },
                TextColor(COLOR_TEXT),
                InfoText,
            ));
        });
}

fn spawn_graph(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    graph_data: &mut GraphData,
    store_original_edges: bool,
) {
    let mut errors: Vec<f64> = Vec::new();

    for (_edge_id, edge) in graph_data.solver.edges.iter() {
        let vertices = edge.get_vertices();
        if vertices.len() >= 2 {
            let v0 = graph_data.solver.vertices.get(&vertices[0]);
            let v1 = graph_data.solver.vertices.get(&vertices[1]);
            if let (Some(v0), Some(v1)) = (v0, v1) {
                let vertex_refs: Vec<&dyn VertexTrait> = vec![v0.as_ref(), v1.as_ref()];
                let residual = edge.get_residual(&vertex_refs);
                let err = residual.norm();
                errors.push(err);
            }
        }
    }

    if !errors.is_empty() {
        graph_data.max_error = errors.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        graph_data.min_error = errors.iter().cloned().fold(f64::INFINITY, f64::min);
    }

    for (vertex_id, vertex) in graph_data.solver.vertices.iter() {
        let position = extract_se3_position(vertex);
        graph_data.vertex_positions.insert(*vertex_id, position);

        let entity = spawn_arrow(
            commands,
            meshes,
            materials,
            position,
            Quat::IDENTITY,
            *vertex_id,
        );
        graph_data.vertex_entities.insert(*vertex_id, entity);
    }

    for (edge_id, edge) in graph_data.solver.edges.iter() {
        let vertices = edge.get_vertices();

        let (start_pos, end_pos, edge_vertices) = if vertices.len() >= 2 {
            let p0 = graph_data.vertex_positions.get(&vertices[0]).copied();
            let p1 = graph_data.vertex_positions.get(&vertices[1]).copied();

            match (p0, p1) {
                (Some(pos0), Some(pos1)) => (pos0, pos1, vertices.clone()),
                _ => (Vec3::ZERO, Vec3::ZERO, vertices.clone()),
            }
        } else if vertices.len() == 1 {
            let p0 = graph_data.vertex_positions.get(&vertices[0]).copied();
            match p0 {
                Some(pos0) => (pos0, pos0 + Vec3::new(0.0, 0.0, 1.0), vertices.clone()),
                None => (Vec3::ZERO, Vec3::ZERO, vertices.clone()),
            }
        } else {
            continue;
        };

        let err = if vertices.len() >= 2 {
            let v0 = graph_data.solver.vertices.get(&vertices[0]);
            let v1 = graph_data.solver.vertices.get(&vertices[1]);
            if let (Some(v0), Some(v1)) = (v0, v1) {
                let vertex_refs: Vec<&dyn VertexTrait> = vec![v0.as_ref(), v1.as_ref()];
                let residual = edge.get_residual(&vertex_refs);
                residual.norm()
            } else {
                0.0
            }
        } else {
            0.0
        };

        let color = error_to_color(err, graph_data.min_error, graph_data.max_error);

        let entity = spawn_line(
            commands,
            meshes,
            materials,
            start_pos,
            end_pos,
            color,
            *edge_id,
            err,
            edge_vertices,
        );
        graph_data.edge_entities.insert(*edge_id, entity);
    }
}

fn extract_se3_position(vertex: &Box<dyn VertexTrait>) -> Vec3 {
    let any = vertex.as_ref().as_any();

    if let Some(se3_vertex) = any.downcast_ref::<LieVertex<SE3>>() {
        let matrix = se3_vertex.data.inner;
        let tx = matrix[(0, 3)];
        let ty = matrix[(1, 3)];
        let tz = matrix[(2, 3)];
        Vec3::new(tx as f32, ty as f32, tz as f32)
    } else {
        Vec3::ZERO
    }
}

fn spawn_arrow(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    translation: Vec3,
    rotation: Quat,
    vertex_id: usize,
) -> Entity {
    let parent = commands
        .spawn((
            Transform::from_translation(translation).with_rotation(rotation),
            GlobalTransform::default(),
            GraphVertex {
                id: vertex_id,
                position: translation,
            },
        ))
        .id();

    // Add a sphere at the vertex center for better visibility
    commands.spawn((
        Mesh3d(meshes.add(Sphere::new(0.12))),
        MeshMaterial3d(materials.add(COLOR_VERTEX)),
        Transform::from_translation(Vec3::ZERO),
        ChildOf(parent),
    ));

    let shaft_length = 0.5;
    let shaft_radius = 0.03;
    let head_length = 0.2;
    let head_radius = 0.08;

    // X axis (Red)
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(shaft_radius, shaft_length))),
        MeshMaterial3d(materials.add(COLOR_AXIS_X)),
        Transform::from_rotation(Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2))
            .with_translation(Vec3::new(shaft_length / 2.0, 0.0, 0.0)),
        ChildOf(parent),
    ));

    commands.spawn((
        Mesh3d(meshes.add(Cone::new(head_radius, head_length))),
        MeshMaterial3d(materials.add(COLOR_AXIS_X)),
        Transform::from_rotation(Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2))
            .with_translation(Vec3::new(shaft_length + head_length / 2.0, 0.0, 0.0)),
        ChildOf(parent),
    ));

    // Y axis (Green)
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(shaft_radius, shaft_length))),
        MeshMaterial3d(materials.add(COLOR_AXIS_Y)),
        Transform::from_translation(Vec3::new(0.0, shaft_length / 2.0, 0.0)),
        ChildOf(parent),
    ));

    commands.spawn((
        Mesh3d(meshes.add(Cone::new(head_radius, head_length))),
        MeshMaterial3d(materials.add(COLOR_AXIS_Y)),
        Transform::from_translation(Vec3::new(0.0, shaft_length + head_length / 2.0, 0.0)),
        ChildOf(parent),
    ));

    // Z axis (Blue)
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(shaft_radius, shaft_length))),
        MeshMaterial3d(materials.add(COLOR_AXIS_Z)),
        Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))
            .with_translation(Vec3::new(0.0, 0.0, shaft_length / 2.0)),
        ChildOf(parent),
    ));

    commands.spawn((
        Mesh3d(meshes.add(Cone::new(head_radius, head_length))),
        MeshMaterial3d(materials.add(COLOR_AXIS_Z)),
        Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))
            .with_translation(Vec3::new(0.0, 0.0, shaft_length + head_length / 2.0)),
        ChildOf(parent),
    ));

    parent
}

fn spawn_line(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    start: Vec3,
    end: Vec3,
    color: Color,
    edge_id: usize,
    err: f64,
    vertices: Vec<usize>,
) -> Entity {
    let direction = end - start;
    let length = direction.length();
    let midpoint = (start + end) / 2.0;
    let rotation = if length > 0.001 {
        Quat::from_rotation_arc(Vec3::Y, direction.normalize())
    } else {
        Quat::IDENTITY
    };

    commands
        .spawn((
            Mesh3d(meshes.add(Cylinder::new(0.025, length))),
            MeshMaterial3d(materials.add(color)),
            Transform::from_translation(midpoint).with_rotation(rotation),
            GraphEdge {
                id: edge_id,
                error: err,
                vertices,
            },
        ))
        .id()
}

fn error_to_color(err: f64, min_error: f64, max_error: f64) -> Color {
    if max_error == min_error {
        return COLOR_VERTEX;
    }

    fn spawn_original_edges(
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
        graph_data: &mut GraphData,
    ) {
        // Spawn original edges from the stored original solver in a dim gray color for comparison
        if let Some(original_solver) = &graph_data.original_solver {
            // Update vertex positions based on original solver
            let mut original_vertex_positions: HashMap<usize, Vec3> = HashMap::new();
            for (vertex_id, vertex) in original_solver.vertices.iter() {
                let position = extract_se3_position(vertex);
                original_vertex_positions.insert(*vertex_id, position);
            }

            // Spawn edges from original solver
            for (edge_id_, edge) in original_solver.edges.iter() {
                let vertices = edge.get_vertices();

                let (start_pos, end_pos) = if vertices.len() >= 2 {
                    let p0 = original_vertex_positions.get(&vertices[0]).copied();
                    let p1 = original_vertex_positions.get(&vertices[1]).copied();

                    match (p0, p1) {
                        (Some(pos0), Some(pos1)) => (pos0, pos1),
                        _ => (Vec3::ZERO, Vec3::ZERO),
                    }
                } else if vertices.len() == 1 {
                    let p0 = original_vertex_positions.get(&vertices[0]).copied();
                    match p0 {
                        Some(pos0) => (pos0, pos0 + Vec3::new(0.0, 0.0, 1.0)),
                        None => (Vec3::ZERO, Vec3::ZERO),
                    }
                } else {
                    continue;
                };

                // Create a dim gray color for original edges
                let original_color = Color::srgb(0.5, 0.5, 0.5);

                // Calculate direction and length for the cylinder
                let direction = end_pos - start_pos;
                let length = direction.length();
                let midpoint = (start_pos + end_pos) / 2.0;
                let rotation = if length > 0.001 {
                    Quat::from_rotation_arc(Vec3::Y, direction.normalize())
                } else {
                    Quat::IDENTITY
                };

                // Spawn the edge as a thin gray line
                let entity = commands
                    .spawn((
                        Mesh3d(meshes.add(Cylinder::new(0.01, length))), // Thinner line for original edges
                        MeshMaterial3d(materials.add(original_color)),
                        Transform::from_translation(midpoint).with_rotation(rotation),
                    ))
                    .id();

                // Store reference if needed (optional)
                // We don't need to track these entities since they're just for visualization
            }
        }
    }
    let t = ((err - min_error) / (max_error - min_error)).clamp(0.0, 1.0) as f32;
    // Fully saturated: cyan (0,1,1) -> magenta (1,0,1)
    Color::srgb(t, 1.0 - t, 1.0)
}

fn spawn_original_edges(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    graph_data: &mut GraphData,
) {
    // Spawn original edges from the stored original solver in a dim gray color for comparison
    if let Some(original_solver) = &graph_data.original_solver {
        // Update vertex positions based on original solver
        let mut original_vertex_positions: HashMap<usize, Vec3> = HashMap::new();
        for (vertex_id, vertex) in original_solver.vertices.iter() {
            let position = extract_se3_position(vertex);
            original_vertex_positions.insert(*vertex_id, position);
        }

        // Spawn edges from original solver
        for (edge_id, edge) in original_solver.edges.iter() {
            let vertices = edge.get_vertices();

            let (start_pos, end_pos) = if vertices.len() >= 2 {
                let p0 = original_vertex_positions.get(&vertices[0]).copied();
                let p1 = original_vertex_positions.get(&vertices[1]).copied();

                match (p0, p1) {
                    (Some(pos0), Some(pos1)) => (pos0, pos1),
                    _ => (Vec3::ZERO, Vec3::ZERO),
                }
            } else if vertices.len() == 1 {
                let p0 = original_vertex_positions.get(&vertices[0]).copied();
                match p0 {
                    Some(pos0) => (pos0, pos0 + Vec3::new(0.0, 0.0, 1.0)),
                    None => (Vec3::ZERO, Vec3::ZERO),
                }
            } else {
                continue;
            };

            // Create a dim gray color for original edges
            let original_color = Color::srgb(0.5, 0.5, 0.5);

            // Calculate direction and length for the cylinder
            let direction = end_pos - start_pos;
            let length = direction.length();
            let midpoint = (start_pos + end_pos) / 2.0;
            let rotation = if length > 0.001 {
                Quat::from_rotation_arc(Vec3::Y, direction.normalize())
            } else {
                Quat::IDENTITY
            };

            // Spawn the edge as a thin gray line
            let entity = commands
                .spawn((
                    Mesh3d(meshes.add(Cylinder::new(0.01, length))), // Thinner line for original edges
                    MeshMaterial3d(materials.add(original_color)),
                    Transform::from_translation(midpoint).with_rotation(rotation),
                ))
                .id();

            // Store reference if needed (optional)
            // We don't need to track these entities since they're just for visualization
        }
    }
}

fn orbit_camera_right_drag(
    mouse_button_input: Res<ButtonInput<MouseButton>>,
    accumulated_mouse_motion: Res<AccumulatedMouseMotion>,
    mut query: Query<(&mut OrbitCamera, &mut Transform)>,
) {
    if mouse_button_input.pressed(MouseButton::Right) {
        let delta = accumulated_mouse_motion.delta;
        if delta.x != 0.0 || delta.y != 0.0 {
            for (mut orbit, mut transform) in &mut query {
                orbit.yaw -= delta.x * 0.01;
                orbit.pitch += delta.y * 0.01;
                orbit.pitch = orbit.pitch.clamp(-1.5, 1.5);

                let rot = Quat::from_axis_angle(Vec3::Y, orbit.yaw)
                    * Quat::from_axis_angle(Vec3::X, orbit.pitch);

                transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
                transform.look_at(orbit.focus, Vec3::Y);
            }
        }
    }
}

fn pan_camera_middle_drag(
    mouse_button_input: Res<ButtonInput<MouseButton>>,
    accumulated_mouse_motion: Res<AccumulatedMouseMotion>,
    mut query: Query<(&mut OrbitCamera, &mut Transform)>,
) {
    if mouse_button_input.pressed(MouseButton::Middle) {
        let delta = accumulated_mouse_motion.delta;
        if delta.x != 0.0 || delta.y != 0.0 {
            for (mut orbit, mut transform) in &mut query {
                let right = transform.rotation * Vec3::X;
                let up = transform.rotation * Vec3::Y;
                let pan_speed = orbit.distance * 0.002;

                orbit.focus -= right * delta.x * pan_speed;
                orbit.focus += up * delta.y * pan_speed;

                let rot = Quat::from_axis_angle(Vec3::Y, orbit.yaw)
                    * Quat::from_axis_angle(Vec3::X, orbit.pitch);
                transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
                transform.look_at(orbit.focus, Vec3::Y);
            }
        }
    }
}

fn zoom_camera_scroll(
    mouse_button_input: Res<ButtonInput<MouseButton>>,
    accumulated_mouse_scroll: Res<AccumulatedMouseScroll>,
    mut query: Query<(&mut OrbitCamera, &mut Transform)>,
) {
    let scroll = accumulated_mouse_scroll.delta;
    // Use scroll with Ctrl key or just scroll without modifier
    if scroll.y != 0.0 {
        for (mut orbit, mut transform) in &mut query {
            // Increase sensitivity - scroll.y is typically around 10-100 per tick
            let zoom_factor = 1.0_f32 + scroll.y.abs() * 0.05;
            if scroll.y > 0.0 {
                orbit.distance /= zoom_factor;
            } else {
                orbit.distance *= zoom_factor;
            }
            orbit.distance = orbit.distance.clamp(0.5, 500.0);

            let rot = Quat::from_axis_angle(Vec3::Y, orbit.yaw)
                * Quat::from_axis_angle(Vec3::X, orbit.pitch);
            transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
            transform.look_at(orbit.focus, Vec3::Y);
        }
    }
}

fn handle_hover(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    windows: Query<&Window>,
    cameras: Query<(&Camera, &GlobalTransform)>,
    vertex_query: Query<(Entity, &GraphVertex, &GlobalTransform)>,
    edge_query: Query<(Entity, &GraphEdge, &GlobalTransform)>,
    mut graph_data: ResMut<GraphData>,
    mut ui_query: Query<&mut Text, With<InfoText>>,
    mut highlight_query: Query<(Entity, &mut MeshMaterial3d<StandardMaterial>), With<Highlighted>>,
) {
    let Ok(window) = windows.single() else {
        return;
    };

    let Some(cursor_pos) = window.cursor_position() else {
        return;
    };

    // Check if cursor is in the left panel (first 25% of width)
    let panel_width = window.physical_width() as f32 * 0.25;
    if cursor_pos.x < panel_width {
        // Clear highlight when over UI
        for (entity, _mat) in highlight_query.iter_mut() {
            commands.entity(entity).despawn();
        }
        graph_data.hovered_vertex = None;
        graph_data.hovered_edge = None;
        return;
    }

    let (camera, camera_transform) = match cameras.single() {
        Ok(c) => c,
        Err(_) => return,
    };

    // Find closest vertex to mouse cursor
    let mut closest_vertex_dist = f32::MAX;
    let mut closest_vertex_depth = f32::MAX;
    let mut closest_vertex: Option<(usize, Vec3, Entity)> = None;

    for (entity, vertex, global_transform) in &vertex_query {
        let vertex_pos = global_transform.translation();

        if let Ok(screen_pos) = camera.world_to_viewport(camera_transform, vertex_pos) {
            let screen_dist = ((screen_pos.x - cursor_pos.x).powi(2)
                + (screen_pos.y - cursor_pos.y).powi(2))
            .sqrt();

            let depth = (vertex_pos - camera_transform.translation()).length();

            // 40 pixel threshold for vertex hover
            if screen_dist < 40.0
                && (screen_dist < closest_vertex_dist || depth < closest_vertex_depth)
            {
                closest_vertex_dist = screen_dist;
                closest_vertex_depth = depth;
                closest_vertex = Some((vertex.id, vertex.position, entity));
            }
        }
    }

    // Check edges for hover using ray-line intersection in world space
    let mut closest_edge_dist = f32::MAX;
    let mut closest_edge_depth = f32::MAX;
    let mut closest_edge: Option<(usize, f64, Vec<usize>, Vec3)> = None;

    // Check edges in screen space (like vertices) for consistent detection
    let camera_pos = camera_transform.translation();
    for (entity, edge, _global_transform) in &edge_query {
        if edge.vertices.len() < 2 {
            continue;
        }
        let v0_id = edge.vertices[0];
        let v1_id = edge.vertices[1];

        let Some(&p0) = graph_data.vertex_positions.get(&v0_id) else {
            continue;
        };
        let Some(&p1) = graph_data.vertex_positions.get(&v1_id) else {
            continue;
        };

        // Get both vertices in screen space
        let Some(p0_screen) = camera.world_to_viewport(camera_transform, p0).ok() else {
            continue;
        };
        let Some(p1_screen) = camera.world_to_viewport(camera_transform, p1).ok() else {
            continue;
        };

        // Calculate distance from cursor to line segment in screen space
        let line_dx = p1_screen.x - p0_screen.x;
        let line_dy = p1_screen.y - p0_screen.y;
        let line_len_sq = line_dx * line_dx + line_dy * line_dy;

        if line_len_sq < 1.0 {
            continue;
        }

        // Project cursor onto line segment
        let t = ((cursor_pos.x - p0_screen.x) * line_dx + (cursor_pos.y - p0_screen.y) * line_dy)
            / line_len_sq;
        let t = t.clamp(0.0, 1.0);

        let closest_x = p0_screen.x + t * line_dx;
        let closest_y = p0_screen.y + t * line_dy;

        let screen_dist =
            ((cursor_pos.x - closest_x).powi(2) + (cursor_pos.y - closest_y).powi(2)).sqrt();

        // Calculate depth of closest point on edge (for 3D distance check)
        let closest_point = p0.lerp(p1, t as f32);
        let depth = (closest_point - camera_pos).length();

        // 30 pixel threshold for edge hover, prefer closer edges
        if screen_dist < 30.0 && (screen_dist < closest_edge_dist || depth < closest_edge_depth) {
            closest_edge_dist = screen_dist;
            closest_edge_depth = depth;
            let midpoint = (p0 + p1) / 2.0;
            closest_edge = Some((edge.id, edge.error, edge.vertices.clone(), midpoint));
            println!(
                "Edge: {} verts: {:?} error: {:.4}",
                edge.id, edge.vertices, edge.error
            );
        }
    }

    // Clear previous highlights
    for (entity, _mat) in highlight_query.iter_mut() {
        commands.entity(entity).despawn();
    }

    // Update UI and highlighting - pick closest by depth (vertex or edge)
    match (closest_vertex, closest_edge) {
        (Some((vid, vpos, _ventity)), Some((eid, eerror, verts, epad))) => {
            if closest_vertex_depth < closest_edge_depth {
                graph_data.hovered_vertex = Some(vid);
                graph_data.hovered_edge = None;
                commands.spawn((
                    Mesh3d(meshes.add(Torus::new(0.35, 0.02))),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color: COLOR_HIGHLIGHT,
                        emissive: COLOR_HIGHLIGHT.into(),
                        unlit: true,
                        ..default()
                    })),
                    Transform::from_translation(vpos),
                    Highlighted,
                ));
                if let Ok(mut text) = ui_query.single_mut() {
                    *text = Text::new(format!(
                        "VERTEX\n\nID: {}\n\nPosition:\nX: {:.2}\nY: {:.2}\nZ: {:.2}",
                        vid, vpos.x, vpos.y, vpos.z
                    ));
                }
            } else {
                graph_data.hovered_vertex = None;
                graph_data.hovered_edge = Some(eid);
                let p0 = *graph_data.vertex_positions.get(&verts[0]).unwrap();
                let p1 = *graph_data.vertex_positions.get(&verts[1]).unwrap();
                let direction = p1 - p0;
                let length = direction.length();
                let direction_norm = if length > 0.001 {
                    direction.normalize()
                } else {
                    Vec3::Y
                };
                let rotation = Quat::from_rotation_arc(Vec3::Y, direction_norm);
                commands.spawn((
                    Mesh3d(meshes.add(Cylinder::new(0.04, length * 1.0))),
                    MeshMaterial3d(materials.add(StandardMaterial {
                        base_color: COLOR_HIGHLIGHT,
                        emissive: COLOR_HIGHLIGHT.into(),
                        unlit: true,
                        ..default()
                    })),
                    Transform::from_translation(epad).with_rotation(rotation),
                    Highlighted,
                ));
                if let Ok(mut text) = ui_query.single_mut() {
                    *text = Text::new(format!(
                        "EDGE\n\nID: {}\n\nVertices: {:?}\n\nError: {:.4}",
                        eid, verts, eerror
                    ));
                }
            }
        }
        (Some((vid, vpos, _ventity)), None) => {
            graph_data.hovered_vertex = Some(vid);
            graph_data.hovered_edge = None;
            commands.spawn((
                Mesh3d(meshes.add(Torus::new(0.35, 0.02))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: COLOR_HIGHLIGHT,
                    emissive: COLOR_HIGHLIGHT.into(),
                    unlit: true,
                    ..default()
                })),
                Transform::from_translation(vpos),
                Highlighted,
            ));
            if let Ok(mut text) = ui_query.single_mut() {
                *text = Text::new(format!(
                    "VERTEX\n\nID: {}\n\nPosition:\nX: {:.2}\nY: {:.2}\nZ: {:.2}",
                    vid, vpos.x, vpos.y, vpos.z
                ));
            }
        }
        (None, Some((eid, error, vertices, edge_pos))) => {
            graph_data.hovered_vertex = None;
            graph_data.hovered_edge = Some(eid);
            let p0 = *graph_data.vertex_positions.get(&vertices[0]).unwrap();
            let p1 = *graph_data.vertex_positions.get(&vertices[1]).unwrap();
            let direction = p1 - p0;
            let length = direction.length();
            let direction_norm = if length > 0.001 {
                direction.normalize()
            } else {
                Vec3::Y
            };
            let rotation = Quat::from_rotation_arc(Vec3::Y, direction_norm);
            commands.spawn((
                Mesh3d(meshes.add(Cylinder::new(0.04, length * 1.0))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: COLOR_HIGHLIGHT,
                    emissive: COLOR_HIGHLIGHT.into(),
                    unlit: true,
                    ..default()
                })),
                Transform::from_translation(edge_pos).with_rotation(rotation),
                Highlighted,
            ));
            if let Ok(mut text) = ui_query.single_mut() {
                *text = Text::new(format!(
                    "EDGE\n\nID: {}\n\nVertices: {:?}\n\nError: {:.4}",
                    eid, vertices, error
                ));
            }
        }
        (None, None) => {
            graph_data.hovered_vertex = None;
            graph_data.hovered_edge = None;
        }
    }
}

fn handle_optimize(
    keys: Res<ButtonInput<KeyCode>>,
    mut graph_data: ResMut<GraphData>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut query: Query<&mut Text, With<InfoText>>,
) {
    let use_bayes = keys.just_pressed(KeyCode::Enter);
    let use_lm = keys.just_pressed(KeyCode::Space);
    let use_lm_bayes = keys.just_pressed(KeyCode::KeyL);

    if use_lm || use_bayes || use_lm_bayes {
        graph_data.original_solver = Some(graph_data.solver.clone());

        let result = if use_bayes {
            let rc = std::rc::Rc::new(std::cell::RefCell::new(graph_data.solver.clone()));
            let mut bayes_solver = BayesSolver::new(rc.clone());
            let res = bayes_solver.solve(100, 1e-4);
            graph_data.solver = match std::rc::Rc::try_unwrap(rc) {
                Ok(c) => c.into_inner(),
                Err(_) => panic!("unexpected multiple Rc owners of solver graph"),
            };
            res
        } else if use_lm_bayes {
            let rc = std::rc::Rc::new(std::cell::RefCell::new(graph_data.solver.clone()));
            let mut bayes_solver = BayesSolver::new(rc.clone());
            let opts = LMOpts {
                max_iter: 100,
                chi2_tol: 1e-2,
                step_tol: 1e-2,
                ..Default::default()
            };
            let res = SolverTraits::<LM>::solve(&mut bayes_solver, opts);
            graph_data.solver = match std::rc::Rc::try_unwrap(rc) {
                Ok(c) => c.into_inner(),
                Err(_) => panic!("unexpected multiple Rc owners of solver graph"),
            };
            res
        } else {
            let mut solver = SparseSolver::new(&mut graph_data.solver);
            SolverTraits::<LM>::solve_default(&mut solver)
        };

        // Clear current visualization
        for entity in graph_data
            .vertex_entities
            .values()
            .chain(graph_data.edge_entities.values())
        {
            commands.entity(*entity).despawn();
        }
        graph_data.vertex_entities.clear();
        graph_data.edge_entities.clear();
        graph_data.vertex_positions.clear();

        // Respawn the current graph
        spawn_graph(
            &mut commands,
            &mut meshes,
            &mut materials,
            &mut graph_data,
            false,
        );

        // Spawn original edges in gray color for comparison
        spawn_original_edges(&mut commands, &mut meshes, &mut materials, &mut graph_data);

        let solver_name = if use_bayes {
            "Bayes"
        } else if use_lm_bayes {
            "LMBayes"
        } else {
            "LM"
        };
        if let Ok(mut text) = query.single_mut() {
            *text = Text::new(format!(
                "{} optimization done!\n\nChi²: {:.4}\nError: {:.4}\n\nVertices: {}\nEdges: {}",
                solver_name,
                result.chi,
                result.err,
                graph_data.vertex_entities.len(),
                graph_data.edge_entities.len()
            ));
        }
    }
}
