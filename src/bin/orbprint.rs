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
    #[arg(long, default_value_t = 0.9)]
    ratio: f32,

    /// FAST corner threshold (lower = more features)
    #[arg(long, default_value_t = 7)]
    fast: i32,

    /// Pyramid levels for the ORB extractor
    #[arg(long, default_value_t = 8)]
    levels: i32,

    /// Matching health summary instead of a per-frame table
    #[arg(long)]
    diag: bool,

    /// Minimum inliers required to accept a pose
    #[arg(long, default_value_t = 15)]
    min_inliers: usize,

    /// Maximum per-frame rotation in radians
    #[arg(long, default_value_t = 0.5)]
    max_rot: f64,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.diag {
        return diag_main(&cli);
    }

    let mut video = VideoSource::new(&cli.video)
        .with_context(|| format!("failed to open video: {}", cli.video))?;
    let mut extractor = OrbExtractor::with_params(cli.nfeatures, 1.2, cli.levels, cli.fast)?;

    let match_config = MatchConfig {
        ratio_threshold: cli.ratio,
        min_inliers: cli.min_inliers,
        max_rot_angle: cli.max_rot,
        ..MatchConfig::default()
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

fn diag_main(cli: &Cli) -> Result<()> {
    use rsophus::orb::calibrated_camera_matrix;
    let fast = cli.fast;
    let levels = cli.levels;
    let thr = cli.ratio;
    let default_cfg = MatchConfig {
        ratio_threshold: thr,
        min_inliers: cli.min_inliers,
        max_rot_angle: cli.max_rot,
        ..MatchConfig::default()
    };
    println!(
        "params: nfeatures={} fast={fast} levels={levels} ratio={thr}",
        cli.nfeatures
    );
    let mut video = VideoSource::new(&cli.video)?;
    let mut extractor = OrbExtractor::with_params(cli.nfeatures, 1.2, levels, fast)?;
    let k = calibrated_camera_matrix(752.0, 480.0, 752.0, 480.0)?;

    let mut prev: Option<FrameFeatures> = None;
    let (mut pairs, mut none_pose, mut fallback, mut ok) = (0u32, 0u32, 0u32, 0u32);
    let mut inliers: Vec<usize> = Vec::new();
    let mut raw_counts: Vec<usize> = Vec::new();
    while let Some(frame) = video.next_frame()? {
        let f = extractor.extract(&frame)?;
        if let Some(p) = &prev {
            let step = f.step_with_config(p, &k, &default_cfg)?;
            pairs += 1;
            raw_counts.push(step.inlier_mask.len());
            inliers.push(step.matches.len());
            match &step.transform {
                None => none_pose += 1,
                Some(t) => {
                    ok += 1;
                    let m = t.as_inner();
                    let tn = (m[(0, 3)].powi(2) + m[(1, 3)].powi(2) + m[(2, 3)].powi(2)).sqrt();
                    if tn < 1e-9 {
                        fallback += 1;
                    }
                }
            }
        }
        prev = Some(f);
    }
    let pct = |v: &mut Vec<usize>, q: f64| -> usize {
        v.sort_unstable();
        let i = ((v.len() as f64 - 1.0) * q) as usize;
        v[i]
    };
    let mut raw_sorted = raw_counts.clone();
    let mut inl_sorted = inliers.clone();
    let med = pct(&mut inl_sorted, 0.5);
    let p10 = pct(&mut inl_sorted, 0.1);
    let raw_med = pct(&mut raw_sorted, 0.5);
    println!("pairs                       : {pairs}");
    println!("pose returned               : {ok}  (none: {none_pose})");
    println!(
        "fabricated (t == 0) poses   : {fallback}  ({:.1}%)",
        100.0 * fallback as f64 / pairs as f64
    );
    println!(
        "raw ratio-passed  p10/med    : {} / {}",
        pct(&mut raw_sorted, 0.1),
        raw_med
    );
    println!("inliers            p10/med  : {} / {}", p10, med);
    println!(
        "inliers >= 50                : {} ({:.1}%)",
        inliers.iter().filter(|v| **v >= 50).count(),
        100.0 * inliers.iter().filter(|v| **v >= 50).count() as f64 / pairs as f64
    );
    println!(
        "inliers < 15                : {}",
        inliers.iter().filter(|v| **v < 15).count()
    );
    println!(
        "inliers == 0                : {}",
        inliers.iter().filter(|v| **v == 0).count()
    );
    Ok(())
}
