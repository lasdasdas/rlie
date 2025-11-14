#[cfg(feature = "viz")]
use bevy::{input::mouse::MouseWheel, prelude::*};
use nalgebra::{self as na, SMatrix};

const DARK_GREY: Color = Color::srgb_from_array([0.62, 0.62, 0.62]);
fn main() {
    App::new()
        .add_plugins((DefaultPlugins, MeshPickingPlugin))
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                orbit_camera_drag,
                pan_camera_drag,
                zoom_camera_scroll,
                set_orbit_center_on_click,
            ),
        )
        .run();
}

#[derive(Debug)]
struct Axis3d {
    origin: na::geometry::Isometry3<f64>,
    lenght: f64,
    width: f64,
}
#[derive(Component)]
struct OrbitCamera {
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
}

#[derive(Component)]
struct BasePickable;

#[derive(Component)]
struct PickAxis;

#[derive(Component)]
pub struct Hoverable {
    pub original_material: Handle<StandardMaterial>,
    pub highlight_material: Handle<StandardMaterial>,
}

#[derive(Component)]
struct Texter;

const RED: Color = Color::srgb_from_array([1.0, 0.0, 0.0]);
const GREEN: Color = Color::srgb_from_array([0.0, 1.0, 0.0]);
const BLUE: Color = Color::srgb_from_array([0.0, 0.0, 1.0]);
const WHITE: Color = Color::srgb_from_array([1.0, 1.0, 1.0]);
impl Axis3d {
    fn spawn(
        &self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
    ) {
        let parent_transform = Transform {
            translation: Vec3::new(
                self.origin.translation.x as f32,
                self.origin.translation.y as f32,
                self.origin.translation.z as f32,
            ),
            rotation: Quat::from_xyzw(
                self.origin.rotation.i as f32,
                self.origin.rotation.j as f32,
                self.origin.rotation.k as f32,
                self.origin.rotation.w as f32,
            ),
            scale: Vec3::ONE,
        };

        let parent = commands
            .spawn((parent_transform, GlobalTransform::default()))
            .insert((PickAxis,))
            .observe(on_drag_rotate)
            .observe(on_hover_in)
            .observe(on_hover_out)
            .id();

        // Helper to spawn a single axis line
        let spawn_axis = |commands: &mut Commands,
                          meshes: &mut Assets<Mesh>,
                          materials: &mut Assets<StandardMaterial>,
                          length: f64,
                          width: f64,
                          color: Color,
                          rotation: Quat,
                          parent: Entity| {
            // Half-length translation to center the base of the cylinder at the origin
            let translation = Vec3::new(0.0, length as f32 / 2.0, 0.0);
            let mut bc1 = color;
            bc1.set_alpha(0.8);

            let original_material = materials.add(StandardMaterial {
                base_color: bc1,
                ..Default::default()
            });

            let highlight_material = materials.add(StandardMaterial {
                base_color: WHITE,
                ..Default::default()
            });

            let child = commands
                .spawn((
                    Mesh3d(meshes.add(Cylinder::new(width as f32, length as f32))),
                    MeshMaterial3d(original_material.clone()),
                    // Apply the rotation and translation relative to the parent entity's origin
                    Transform::from_rotation(rotation)
                        .with_translation(rotation.mul_vec3(translation)),
                ))
                .insert((Hoverable {
                    original_material: original_material.clone(),
                    highlight_material: highlight_material.clone(),
                },))
                .observe(|over: On<Pointer<Over>>| {
                    dbg!("adfads");
                })
                .id();
            commands.entity(parent).add_child(child);
        };

        let x_rotation = Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
        spawn_axis(
            commands,
            meshes,
            materials,
            self.lenght,
            self.width,
            RED,
            x_rotation,
            parent,
        );

        let y_rotation = Quat::IDENTITY;
        spawn_axis(
            commands,
            meshes,
            materials,
            self.lenght,
            self.width,
            GREEN,
            y_rotation,
            parent,
        );

        let z_rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        spawn_axis(
            commands,
            meshes,
            materials,
            self.lenght,
            self.width,
            BLUE,
            z_rotation,
            parent,
        );
    }
}

// Add this new component definition near your other component definitions
#[derive(Component)]
struct GridMesh(pub Handle<Mesh>);

fn create_grid_mesh(size: f32, subdivisions: u32, meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
    let half_size = size / 2.0;
    let step = size / subdivisions as f32;
    let mut vertices: Vec<[f32; 3]> = Vec::new();

    // Generate lines along the X axis
    for i in 0..=subdivisions {
        let z = -half_size + i as f32 * step;
        vertices.push([-half_size, 0.0, z]);
        vertices.push([half_size, 0.0, z]);
    }

    for i in 0..=subdivisions {
        let x = -half_size + i as f32 * step;
        vertices.push([x, 0.0, -half_size]);
        vertices.push([x, 0.0, half_size]);
    }

    let mut mesh = Mesh::new(
        bevy::render::render_resource::PrimitiveTopology::LineList,
        Default::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vertices);

    meshes.add(mesh)
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let axis = Axis3d {
        origin: na::geometry::Isometry3::identity(),
        lenght: 1.0,
        width: 0.02,
    };
    dbg!(&axis);
    axis.spawn(&mut commands, &mut meshes, &mut materials);

    // -------------------------
    // circular base
    commands.spawn((
        Mesh3d(meshes.add(Circle::new(4.0))),
        MeshMaterial3d(materials.add(Color::WHITE)),
        Transform::from_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
        BasePickable,
    ));

    commands.spawn((
        PointLight {
            shadows_enabled: true,
            ..default()
        },
        GlobalTransform::default(),
        Transform::from_xyz(4.0, 8.0, 4.0),
    ));

    commands.spawn((
        Camera3d::default(),
        GlobalTransform::default(),
        Transform::from_xyz(-2.5, 4.5, 9.0).looking_at(Vec3::ZERO, Vec3::Y),
        OrbitCamera {
            yaw: 0.0,
            pitch: -0.4,
            distance: 20.0,
            focus: Vec3::ZERO,
        },
        // RaycastPickCamera::default(),
    ));

    let grid_mesh = create_grid_mesh(100.0, 100, &mut meshes); // 100x100 size, 100 subdivisions
    commands
        .spawn((
            Mesh3d(grid_mesh),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::WHITE,
                unlit: true,
                ..Default::default()
            })),
            Transform::default(),
            BasePickable,
        ))
        .observe(on_drag_rotate_camera);
    // Solid panel Node
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(0.0),
                top: Val::Px(0.0),
                width: Val::Percent(30.0),
                height: Val::Percent(100.0),
                display: Display::Flex,
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::FlexStart,
                align_items: AlignItems::FlexStart,
                padding: UiRect::all(Val::Px(20.0)),
                // background_color: Color::GRAY.into(),
                ..default()
            },
            BackgroundColor(DARK_GREY),
        ))
        .with_children(|parent| {
            parent.spawn((
                Text::new("This is the right-hand panel.\nNo 3D behind."),
                TextFont {
                    font_size: 28.0,
                    ..default()
                },
                TextColor(Color::BLACK.into()),
                Texter,
            ));
        });
}

fn on_drag_rotate_camera(drag: On<Pointer<Drag>>, mut transforms: Query<&mut Transform>) {
    if let Ok(mut transform) = transforms.get_mut(drag.entity) {
        transform.rotate_y(drag.delta.x * 0.02);
        transform.rotate_x(drag.delta.y * 0.02);
    }
}

fn on_drag_rotate(drag: On<Pointer<Drag>>, mut transforms: Query<&mut Transform>) {
    if let Ok(mut transform) = transforms.get_mut(drag.entity) {
        transform.rotate_y(drag.delta.x * 0.02);
        transform.rotate_x(drag.delta.y * 0.02);
    }
}

fn on_hover_in(
    event: On<Pointer<Over>>,
    q_children: Query<&Children>,
    mut q_hoverable_child: Query<(&Hoverable, &mut MeshMaterial3d<StandardMaterial>)>,
    mut q_text: Query<&mut Text, With<Texter>>,
) {
    if let Ok(children) = q_children.get(event.entity) {
        for child_entity_ref in children {
            if let Ok((hoverable, mut material_wrapper)) =
                q_hoverable_child.get_mut(*child_entity_ref)
            {
                material_wrapper.0 = hoverable.highlight_material.clone();
            }
        }
    }

    for mut text in &mut q_text {
        *text = Text::new("pepeee");
    }
}

fn on_hover_out(
    event: On<Pointer<Out>>,
    q_children: Query<&Children>,
    mut q_hoverable_child: Query<(&Hoverable, &mut MeshMaterial3d<StandardMaterial>)>,
) {
    if let Ok(children) = q_children.get(event.entity) {
        for child_entity_ref in children {
            if let Ok((hoverable, mut material_wrapper)) =
                q_hoverable_child.get_mut(*child_entity_ref)
            {
                material_wrapper.0 = hoverable.original_material.clone();
            }
        }
    }
}

fn orbit_camera_drag(
    mut drag_events: EventReader<Pointer<Drag>>,
    mut query: Query<(&mut OrbitCamera, &mut Transform)>,
) {
    for drag in drag_events.read() {
        if drag.button != PointerButton::Primary {
            continue;
        }

        for (mut orbit, mut transform) in &mut query {
            orbit.yaw -= drag.delta.x * 0.01;
            orbit.pitch += drag.delta.y * 0.01;
            orbit.pitch = orbit.pitch.clamp(-1.5, 1.5);

            let rot = Quat::from_axis_angle(Vec3::Y, orbit.yaw)
                * Quat::from_axis_angle(Vec3::X, orbit.pitch);

            transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
            transform.look_at(orbit.focus, Vec3::Y);
        }
    }
}

fn pan_camera_drag(
    mut drag_events: EventReader<Pointer<Drag>>,
    mut query: Query<(&mut OrbitCamera, &mut Transform)>,
) {
    for drag in drag_events.read() {
        dbg!("112");
        if drag.button != PointerButton::Secondary {
            continue;
        }

        for (mut orbit, mut transform) in &mut query {
            let right = transform.rotation * Vec3::X;
            let up = transform.rotation * Vec3::Y;
            let pan_speed = orbit.distance * 0.002;

            orbit.focus -= right * drag.delta.x * pan_speed;
            orbit.focus += up * drag.delta.y * pan_speed;

            let rot = Quat::from_axis_angle(Vec3::Y, orbit.yaw)
                * Quat::from_axis_angle(Vec3::X, orbit.pitch);
            transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
            transform.look_at(orbit.focus, Vec3::Y);
        }
    }
}

fn zoom_camera_scroll(
    mut scroll_events: EventReader<MouseWheel>,
    mut query: Query<(&mut OrbitCamera, &mut Transform)>,
) {
    for ev in scroll_events.read() {
        dbg!("1111111");
        for (mut orbit, mut transform) in &mut query {
            dbg!("111");
            orbit.distance *= (1.0 - ev.y * 0.1).max(0.1);
            orbit.distance = orbit.distance.clamp(0.5, 500.0);

            let rot = Quat::from_axis_angle(Vec3::Y, orbit.yaw)
                * Quat::from_axis_angle(Vec3::X, orbit.pitch);
            transform.translation = orbit.focus + rot * Vec3::new(0.0, 0.0, orbit.distance);
            transform.look_at(orbit.focus, Vec3::Y);
        }
    }
}

fn set_orbit_center_on_click(
    mut click_events: EventReader<Pointer<Click>>,
    mut query: Query<&mut OrbitCamera>,
) {
    for click in click_events.read() {
        dbg!("adf");
        // Only handle left-click hits with a world position
        if click.button == PointerButton::Primary {
            if let Some(world_pos) = click.hit.position {
                for mut orbit in &mut query {
                    orbit.focus = world_pos;
                }
            }
        }
    }
}
