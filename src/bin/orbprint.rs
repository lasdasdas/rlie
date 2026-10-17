use anyhow::{Context, Result};
use clap::Parser;
use opencv::prelude::*;

use rsophus::orb::{
    FrameFeatures, MatchConfig, OrbExtractor, VideoSource, calibrated_camera_matrix,
};

#[derive(Parser)]
#[command(
    name = "orbprint",
    about = "Print-only visual odometry using ORB features"
)]
struct Cli {
    /// Path to the input video file
    #[arg(default_value = "datasets/V1_01_easy.mp4")]
    video: String,

    /// Number of ORB features to extract per frame
    #[arg(long, default_value_t = 4000)]
    nfeatures: i32,

    /// Lowe's ratio test threshold (0.0 - 1.0)
    #[arg(long, default_value_t = 0.7)]
    ratio: f32,

    /// Minimum inliers required to accept a pose
    #[arg(long, default_value_t = 15)]
    min_inliers: usize,

    /// Maximum per-frame rotation in radians
    #[arg(long, default_value_t = 0.5)]
    max_rot: f64,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let mut video = VideoSource::new(&cli.video)
        .with_context(|| format!("failed to open video: {}", cli.video))?;
    let mut extractor = OrbExtractor::with_params(cli.nfeatures, 1.2, 8, 20)?;

    let match_config = MatchConfig {
        ratio_threshold: cli.ratio,
        min_inliers: cli.min_inliers,
        max_rot_angle: cli.max_rot,
        ransac_threshold: 1.5,
    };

    let mut traj = rsophus::orb_traj::TrajectoryEstimator::new();
    traj.set_scale(1.0);
    let mut prev: Option<FrameFeatures> = None;
    let mut k_opt: Option<opencv::core::Mat> = None;
    let mut total_matches: u64 = 0;

    println!(
        "{:<6} {:<8} {:<8} {:<8} {:<10} {:<8} {:<10} {:<10} {:>8}/{:>7}/{:>7} {:>8}",
        "frame",
        "kps",
        "matches",
        "inliers",
        "rot(deg)",
        "status",
        "rel_tx",
        "rel_ty",
        "roll",
        "pitch",
        "yaw",
        "abs_t"
    );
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
        if let Some(ref s) = step {
            total_matches += s.matches.len() as u64;
        }

        let (status, rot_deg, rel_tx, rel_ty, _rel_tz) = traj.process(step.as_ref());

        let (euler_roll, euler_pitch, euler_yaw) = if let Some(ref s) = step {
            if let Some(ref rel) = s.transform {
                rsophus::orb_traj::euler_angles(rel)
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0)
        };

        println!(
            "{:<6} {:<8} {:<8} {:<8} {:<10.2} {:<8} {:<10.4} {:<10.4} {:>8.2}/{:>7.2}/{:>7.2} {:>8.4}",
            traj.frame_id,
            feats.keypoint_count(),
            step.as_ref().map(|s| s.matches.len()).unwrap_or(0),
            step.as_ref().map(|s| s.matches.len()).unwrap_or(0),
            rot_deg,
            status,
            rel_tx,
            rel_ty,
            euler_roll,
            euler_pitch,
            euler_yaw,
            traj.abs_t()
        );

        prev = Some(feats);
    }

    println!();
    println!("=== summary ===");
    println!("frames           : {}", traj.frame_id);
    println!("pairs compared   : {}", traj.total_pairs);
    println!("total matches    : {}", total_matches);
    println!(
        "avg matches/frame: {:.2}",
        if traj.total_pairs > 0 {
            total_matches as f64 / traj.total_pairs as f64
        } else {
            0.0
        }
    );
    println!("lost frames      : {}", traj.lost_frames);
    println!("carried frames   : {}", traj.carried_frames);
    println!(
        "match rate       : {:.2}%",
        if traj.total_pairs > 0 {
            (traj.total_pairs - traj.lost_frames) as f64 / traj.total_pairs as f64 * 100.0
        } else {
            0.0
        }
    );

    Ok(())
}
