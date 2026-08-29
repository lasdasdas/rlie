use anyhow::{Context, Result};
use opencv::core::{Affine3d, Point, Point3d, Scalar, Size2d, Vec3d, Vector};
use opencv::highgui;
use opencv::imgproc;
use opencv::prelude::*;
use opencv::viz;

use rsophus::lie_types::lie::ManifoldW;
use rsophus::lie_types::se3::SE3;
use rsophus::orb::{FrameFeatures, OrbExtractor, VideoSource, create_camera_matrix};

// Visualization tuning. The translation recovered by recover_pose is in the
// (pixel-scale) units of the 2D points, so we shrink it to keep the 3D scene
// near the origin where the default camera can see it.
const TRAJ_SCALE: f64 = 0.01;
const FRUSTUM_SCALE: f64 = 4.0;
const BILLBOARD_W: f64 = 3.0;
const BILLBOARD_H: f64 = 2.0;

fn main() -> Result<()> {
    let video_source_path = "test/test.mp4";
    let mut video = VideoSource::new(video_source_path)
        .context("failed to open video; point to a real video file")?;
    let mut extractor = OrbExtractor::new()?;
    let k_matrix = create_camera_matrix(320.0, 320.0, 320.0, 240.0)?;

    let window = "ORB visual odometry";
    highgui::named_window(window, highgui::WINDOW_AUTOSIZE)?;

    let mut viz_win = viz::Viz3d::new("ORB camera trajectory")?;
    viz_win.show_widget_def("grid", &viz::WGrid::new_def()?)?;

    let mut abs: Option<ManifoldW<SE3>> = None;
    let mut path: Vector<Point3d> = Vector::new();

    let mut prev: Option<FrameFeatures> = None;

    while let Some(frame) = video.next_frame()? {
        let feats = extractor.extract(&frame)?;
        let step = match prev.as_ref() {
            Some(p) => Some(feats.step(p, &k_matrix)?),
            None => None,
        };

        let mut vis = frame.clone();

        let kps = &feats.keypoints;
        for i in 0..kps.len() {
            let kp = kps.get(i)?;
            let center = Point::new(kp.pt().x as i32, kp.pt().y as i32);
            imgproc::circle(
                &mut vis,
                center,
                3,
                Scalar::new(0.0, 0.0, 255.0, 0.0),
                1,
                imgproc::LINE_8,
                0,
            )?;
        }

        if let Some(s) = &step {
            for m in s.matches.as_slice() {
                let kp = feats.keypoints.get(m.query_idx as usize)?;
                let center = Point::new(kp.pt().x as i32, kp.pt().y as i32);
                imgproc::circle(
                    &mut vis,
                    center,
                    3,
                    Scalar::new(0.0, 255.0, 0.0, 0.0),
                    1,
                    imgproc::LINE_8,
                    0,
                )?;
            }
        }

        if let Some(rel) = step.and_then(|s| s.transform.clone()) {
            let new_abs = match abs.take() {
                Some(a) => ManifoldW::<SE3>::na_new(a.as_inner() * rel.as_inner()),
                None => rel,
            };
            let center = scaled_center(&new_abs);

            path.push(Point3d::new(center.0[0], center.0[1], center.0[2]));

            let traj_color = viz::Color::new_1(0.0, 255.0, 0.0)?;
            let traj = viz::WPolyLine::new_1(&path, &traj_color)?;
            viz_win.show_widget_def("trajectory", &traj)?;

            let pose = camera_pose(&new_abs)?;
            let cam = viz::WCameraPosition::new(FRUSTUM_SCALE)?;
            viz_win.show_widget("cam", &cam, pose)?;

            let video_widget = viz::WImage3D::new_1(
                &frame,
                Size2d::new(BILLBOARD_W, BILLBOARD_H),
                Vec3d::from([0.0, 3.0, -0.5]),
                Vec3d::from([0.0, 0.0, 1.0]),
                Vec3d::from([0.0, 1.0, 0.0]),
            )?;
            viz_win.show_widget_def("video", &video_widget)?;

            abs = Some(new_abs);
        }

        highgui::imshow(window, &vis)?;
        let key = highgui::wait_key(1)?;
        if key == 113 || key == 27 {
            break;
        }

        viz_win.show_widget_def("grid", &viz::WGrid::new_def()?)?;
        viz_win.spin_once(1, true)?;
        if viz_win.was_stopped()? {
            break;
        }

        prev = Some(feats);
    }

    Ok(())
}

fn scaled_center(p: &ManifoldW<SE3>) -> Vec3d {
    let m = p.as_inner();
    Vec3d::from([
        m[(0, 3)] * TRAJ_SCALE,
        m[(1, 3)] * TRAJ_SCALE,
        m[(2, 3)] * TRAJ_SCALE,
    ])
}

fn rot_col(p: &ManifoldW<SE3>, c: usize) -> Vec3d {
    let m = p.as_inner();
    Vec3d::from([m[(0, c)], m[(1, c)], m[(2, c)]])
}

fn add3(a: &Vec3d, b: &Vec3d) -> Vec3d {
    Vec3d::from([a.0[0] + b.0[0], a.0[1] + b.0[1], a.0[2] + b.0[2]])
}

fn camera_pose(p: &ManifoldW<SE3>) -> Result<Affine3d> {
    let center = scaled_center(p);
    let fwd = rot_col(p, 2);
    let c1 = rot_col(p, 1);
    let up = Vec3d::from([-c1.0[0], -c1.0[1], -c1.0[2]]);
    let focal = add3(&center, &fwd);
    Ok(viz::make_camera_pose(center, focal, up)?)
}
