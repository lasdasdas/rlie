use anyhow::{Context, Result};
use clap::Parser;
use opencv::prelude::*;

use rsophus::lie_types::lie::ManifoldW;
use rsophus::lie_types::se3::SE3;
use rsophus::orb::{FrameFeatures, MatchConfig, OrbExtractor, VideoSource, create_camera_matrix};

#[derive(Parser)]
#[command(
    name = "orbprint",
    about = "Print-only visual odometry using ORB features"
)]
struct Cli {
    /// Path to the input video file
    #[arg(default_value = "test/test.mp4")]
    video: String,

    /// Number of ORB features to extract per frame
    #[arg(long, default_value_t = 1500)]
    nfeatures: i32,

    /// Lowe's ratio test threshold (0.0 - 1.0)
    #[arg(long, default_value_t = 0.75)]
    ratio: f32,

    /// Minimum inliers required to accept a pose
    #[arg(long, default_value_t = 6)]
    min_inliers: usize,

    /// Maximum per-frame rotation in radians
    #[arg(long, default_value_t = 1.0)]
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
    };

    let mut abs: Option<ManifoldW<SE3>> = None;
    let mut prev: Option<FrameFeatures> = None;
    let mut last_rel: Option<ManifoldW<SE3>> = None;
    let mut k_opt: Option<opencv::core::Mat> = None;
    let mut frame_id: u64 = 0;

    let mut total_matches: u64 = 0;
    let mut total_pairs: u64 = 0;
    let mut lost_frames: u64 = 0;
    let mut carried_frames: u64 = 0;

    println!(
        "{:<6} {:<8} {:<8} {:<8} {:<10} {:<10} {:<8}",
        "frame", "kps", "matches", "inliers", "rot(deg)", "status", "abs_t"
    );
    while let Some(frame) = video.next_frame()? {
        if k_opt.is_none() {
            let w = frame.cols() as f64;
            let h = frame.rows() as f64;
            k_opt = Some(create_camera_matrix(w, w, w / 2.0, h / 2.0)?);
        }
        let k_matrix = k_opt.as_ref().unwrap();
        let feats = extractor.extract(&frame)?;

        let mut matches_len = 0usize;
        let mut rot_angle = 0.0f64;
        let mut status = "n/a".to_string();

        if let Some(p) = &prev {
            let step = feats.step_with_config(p, k_matrix, &match_config)?;
            matches_len = step.matches.len();
            total_pairs += 1;

            if let Some(rel) = &step.transform {
                let new_abs = match abs.take() {
                    Some(a) => ManifoldW::<SE3>::na_new(a.as_inner() * rel.as_inner()),
                    None => *rel,
                };
                rot_angle = rotation_angle(rel) * 180.0 / std::f64::consts::PI;
                status = "ok".to_string();
                abs = Some(new_abs);
                last_rel = Some(*rel);
            } else if let Some(lr) = last_rel {
                // Carry forward: re-apply the last successful relative pose
                let new_abs = match abs.take() {
                    Some(a) => ManifoldW::<SE3>::na_new(a.as_inner() * lr.as_inner()),
                    None => lr,
                };
                rot_angle = rotation_angle(&lr) * 180.0 / std::f64::consts::PI;
                status = "CARRY".to_string();
                abs = Some(new_abs);
                carried_frames += 1;
            } else {
                status = "LOST".to_string();
                lost_frames += 1;
            }
        }

        total_matches += matches_len as u64;

        let abs_t = abs.as_ref().map(|a| a.as_inner()[(0, 3)]).unwrap_or(0.0);
        println!(
            "{:<6} {:<8} {:<8} {:<8} {:<10.2} {:<8} {:<8.4}",
            frame_id,
            feats.keypoint_count(),
            matches_len,
            matches_len,
            rot_angle,
            status,
            abs_t
        );

        frame_id += 1;
        prev = Some(feats);
    }

    println!();
    println!("=== summary ===");
    println!("frames           : {}", frame_id);
    println!("pairs compared   : {}", total_pairs);
    println!("total matches    : {}", total_matches);
    println!(
        "avg matches/frame: {:.2}",
        if total_pairs > 0 {
            total_matches as f64 / total_pairs as f64
        } else {
            0.0
        }
    );
    println!("lost frames      : {}", lost_frames);
    println!("carried frames   : {}", carried_frames);
    println!(
        "match rate       : {:.2}%",
        if total_pairs > 0 {
            (total_pairs - lost_frames) as f64 / total_pairs as f64 * 100.0
        } else {
            0.0
        }
    );

    Ok(())
}

fn rotation_angle(se3: &ManifoldW<SE3>) -> f64 {
    let m = se3.as_inner();
    let r = m.fixed_view::<3, 3>(0, 0);
    let trace = r[(0, 0)] + r[(1, 1)] + r[(2, 2)];
    let c = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0);
    c.acos()
}
