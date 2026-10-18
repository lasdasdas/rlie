use anyhow::{Context, Result};
use clap::Parser;
use opencv::core::{Affine3d, Point, Point3d, Scalar, Size2d, Vec3d, Vector};
use opencv::highgui;
use opencv::imgproc;
use opencv::prelude::*;
use opencv::viz;

use rsophus::lie_types::lie::ManifoldW;
use rsophus::lie_types::se3::SE3;
use rsophus::orb::{
    FrameFeatures, MatchConfig, OrbExtractor, VideoSource, calibrated_camera_matrix,
};
use rsophus::orb_traj::TrajectoryEstimator;

#[derive(Parser)]
#[command(name = "orbview", about = "ORB visual odometry")]
struct Cli {
    #[arg(default_value = "datasets/V1_01_easy.mp4")]
    video: String,

    #[arg(long, default_value_t = 4000)]
    nfeatures: i32,

    #[arg(long, default_value_t = 0.9)]
    ratio: f32,

    /// FAST corner threshold (lower = more features)
    #[arg(long, default_value_t = 7)]
    fast: i32,

    #[arg(long, default_value_t = 15)]
    min_inliers: usize,

    #[arg(long, default_value_t = 0.5)]
    max_rot: f64,

    #[arg(long, default_value_t = 1.5)]
    ransac_thresh: f64,

    #[arg(long, default_value_t = 2.0)]
    min_px_disp: f64,
}

const TRAJ_SCALE: f64 = 0.01;
const FRUSTUM_SCALE: f64 = 4.0;
const BILLBOARD_W: f64 = 3.0;
const BILLBOARD_H: f64 = 2.0;

fn main() -> Result<()> {
    let cli = Cli::parse();

    let video_source_path = cli.video;
    let mut video = VideoSource::new(&video_source_path)
        .context("failed to open video; point to a real video file")?;
    let mut extractor = OrbExtractor::with_params(cli.nfeatures, 1.2, 8, cli.fast)?;
    let mut k_opt: Option<Mat> = None;

    let window = "ORB visual odometry";
    highgui::named_window(window, highgui::WINDOW_AUTOSIZE)?;

    let mut viz_win = viz::Viz3d::new("ORB camera trajectory")?;
    viz_win.show_widget_def("grid", &viz::WGrid::new_def()?)?;

    let match_config = MatchConfig {
        ratio_threshold: cli.ratio,
        min_inliers: cli.min_inliers,
        max_rot_angle: cli.max_rot,
        ransac_threshold: cli.ransac_thresh,
    };
    let mut traj = TrajectoryEstimator::new();
    traj.set_scale(1.0);
    let mut prev: Option<FrameFeatures> = None;

    let mut path: Vector<Point3d> = Vector::new();

    while let Some(frame) = video.next_frame()? {
        if k_opt.is_none() {
            let w = frame.cols() as f64;
            let h = frame.rows() as f64;
            k_opt = Some(calibrated_camera_matrix(w, h, 752.0, 480.0)?);
        }
        let k_matrix = k_opt.as_ref().unwrap();
        let feats = extractor.extract(&frame)?;

        let step = prev
            .as_ref()
            .and_then(|p| feats.step_with_config(p, k_matrix, &match_config).ok());

        let has_enough_parallax = step.as_ref().is_some_and(|s| {
            s.matches.iter().take(20).any(|m| {
                let kp_curr = feats.keypoints.get(m.query_idx as usize).ok();
                let kp_prev = prev
                    .as_ref()
                    .and_then(|p| p.keypoints.get(m.train_idx as usize).ok());
                match (kp_curr, kp_prev) {
                    (Some(c), Some(p)) => {
                        let dc = c.pt().x - p.pt().x;
                        let dy = c.pt().y - p.pt().y;
                        ((dc * dc + dy * dy) as f64).sqrt() >= cli.min_px_disp
                    }
                    _ => false,
                }
            })
        });

        let step = if has_enough_parallax { step } else { None };

        let (_status, _rot_deg, _rel_tx, _rel_ty, _rel_tz) = traj.process(step.as_ref());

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

        if let Some(abs) = traj.abs.as_ref() {
            let center = scaled_center(abs);
            path.push(Point3d::new(center.0[0], center.0[1], center.0[2]));

            let traj_color = viz::Color::new_1(0.0, 255.0, 0.0)?;
            let traj = viz::WPolyLine::new_1(&path, &traj_color)?;
            viz_win.show_widget_def("trajectory", &traj)?;

            let pose = camera_pose(abs)?;
            let cam = viz::WCameraPosition::new(FRUSTUM_SCALE)?;
            viz_win.show_widget("cam", &cam, pose)?;
        }

        let video_widget = viz::WImage3D::new_1(
            &frame,
            Size2d::new(BILLBOARD_W, BILLBOARD_H),
            Vec3d::from([0.0, 3.0, -0.5]),
            Vec3d::from([0.0, 0.0, 1.0]),
            Vec3d::from([0.0, 1.0, 0.0]),
        )?;
        viz_win.show_widget_def("video", &video_widget)?;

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
