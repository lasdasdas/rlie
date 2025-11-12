// USING bevy 0.17
use bevy::prelude::*;
use nalgebra::{self as na, SMatrix}; // Keeping nalgebra for the Axis3d struct definition

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_systems(Startup, setup)
        .run();
}

// ---------------------------------------------------
// Renders a 3d axes according to parameters
// x red , y green z blue
#[derive(Debug)]
struct Axis3d {
    // Note: nalgebra is imported but not strictly necessary for this implementation
    // as Bevy uses its own Transform/Vec3 for ECS components.
    // However, keeping the original struct definition as requested.
    origin: na::geometry::Isometry3<f64>,
    lenght: f64,
    width: f64,
}

const RED: Color = Color::srgb_from_array([1.0, 0.0, 0.0]);
const GREEN: Color = Color::srgb_from_array([0.0, 1.0, 0.0]);
const BLUE: Color = Color::srgb_from_array([0.0, 0.0, 1.0]);
impl Axis3d {
    /// Spawns the three axis lines (X, Y, Z) as individual entities.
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
            .spawn((
                parent_transform,
                GlobalTransform::default(), // <-- This is the fix for the parent entity
            ))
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

            commands.spawn((
                Mesh3d(meshes.add(Cylinder::new(width as f32, length as f32))),
                MeshMaterial3d(materials.add(color)),
                // Apply the rotation and translation relative to the parent entity's origin
                Transform::from_rotation(rotation).with_translation(rotation.mul_vec3(translation)),
                // Transform::from_translation(translation).with_rotation(rotation),
                ChildOf(parent),
            ));
        };

        // 1. X-Axis (Red)
        // Starts along Y-axis, so rotate around Z by -90 degrees to align with X-axis.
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

        // 2. Y-Axis (Green)
        // Already aligned with the default Y-axis of the cylinder (no rotation needed).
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

        // 3. Z-Axis (Blue)
        // Starts along Y-axis, so rotate around X by 90 degrees to align with Z-axis.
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

/// set up a simple 3D scene
fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // --- Spawn the Axis3d ---
    let axis = Axis3d {
        // Center the axis at the origin
        origin: na::geometry::Isometry3::identity(),
        lenght: 3.0,
        width: 0.05,
    };
    dbg!(&axis);
    axis.spawn(&mut commands, &mut meshes, &mut materials);
    // -------------------------

    // circular base
    commands.spawn((
        Mesh3d(meshes.add(Circle::new(4.0))),
        MeshMaterial3d(materials.add(Color::WHITE)),
        Transform::from_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
    ));

    // // // cube
    // commands.spawn((
    //     Mesh3d(meshes.add(Cuboid::new(1.0, 1.0, 1.0))),
    //     MeshMaterial3d(materials.add(Color::srgb_u8(124, 144, 255))),
    //     Transform::from_xyz(0.0, 0.5, 0.0),
    // ));

    // light (using the correct PointLightBundle components without using the bundle macro)
    commands.spawn((
        PointLight {
            shadows_enabled: true,
            ..default()
        },
        // PointLightBundle components
        GlobalTransform::default(),
        Transform::from_xyz(4.0, 8.0, 4.0),
        // RENDER_SCENE component is implicitly added for lights
    ));

    // camera (using the correct Camera3dBundle components without using the bundle macro)
    commands.spawn((
        Camera3d::default(),
        // Camera3dBundle components
        GlobalTransform::default(),
        Transform::from_xyz(-2.5, 4.5, 9.0).looking_at(Vec3::ZERO, Vec3::Y),
        // Other Camera3dBundle components (Visibility, Culling, etc) would
        // need to be manually added if required, but default() is sufficient here.
    ));
}
