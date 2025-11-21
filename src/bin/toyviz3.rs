#[cfg(feature = "viz")]
#[allow(clippy::all)]
#[allow(warnings)]
use bevy::color::palettes::css::WHITE;
use bevy::{
    camera::Viewport, light::CascadeShadowConfigBuilder, prelude::*, window::WindowResized,
};
use bevy::{prelude::*, ui::*};

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_systems(Startup, setup)
        // .add_systems(Update, resize_viewports)
        .run();
}

const RED: Color = Color::srgb_from_array([1.0, 0.0, 0.0]);
const GREEN: Color = Color::srgb_from_array([0.0, 1.0, 0.0]);
const BLUE: Color = Color::srgb_from_array([0.0, 0.0, 1.0]);
const DARK_GREY: Color = Color::srgb_from_array([0.62, 0.62, 0.62]);

#[derive(Component)]
struct PanelCamera {
    /// Physical position multiplier for viewport
    x_offset: u32,
    width_ratio: f32,
}

/// Setup two panels: left 3D cube, right text
fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // Plane or background cube for left panel
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(10.0, 0.1, 10.0))),
        MeshMaterial3d(materials.add(Color::BLACK)),
        Transform::from_xyz(-2.5, 0.0, 0.0),
    ));

    // Cube
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(1.0, 1.0, 1.0))),
        MeshMaterial3d(materials.add(Color::srgb_u8(124, 144, 255))),
        Transform::from_xyz(-2.8, 0.5, 0.0),
    ));

    // Light
    commands.spawn((
        PointLight {
            intensity: 1500.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0),
    ));

    // Left 3D camera (70% width)
    commands.spawn((
        Camera3d { ..default() },
        // Transform::from_xyz(-2.5, 4.5, 9.0).looking_at(Vec3::ZERO, Vec3::Y),
        GlobalTransform::default(),
        Transform::from_xyz(3.0, 4.5, 9.0).looking_at(Vec3::new(-2.5, 0.5, 0.0), Vec3::Y),
        Camera {
            // Renders cameras with different priorities to prevent ambiguities
            order: 2,
            ..default()
        },
        PanelCamera {
            x_offset: 0,
            width_ratio: 0.7,
        },
    ));

    // Right UI panel (30% width)
    commands.spawn((
        Camera2d::default(),
        Camera {
            // Renders cameras with different priorities to prevent ambiguities
            order: 1,
            ..default()
        },
    )); // just a full-screen UI camera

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
            ));
        });
}
