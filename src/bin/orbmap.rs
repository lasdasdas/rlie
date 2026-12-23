use anyhow::{Context, Result};
use clap::Parser;
use opencv::prelude::*;

use rsophus::orb::{
    MapOptimizationOptions, MapTracker, OrbExtractor, TrackerConfig, VideoSource,
    calibrated_camera_matrix, optimize_map,
};

#[derive(Parser)]
#[command(
    name = "orbmap",
    about = "Map-based visual odometry: landmarks + PnP tracking"
)]
struct Cli {
    /// Video file or directory of extracted frames
    #[arg(default_value = "datasets/V1_01_easy.mp4")]
    video: String,

    /// Number of ORB features to extract per frame
    #[arg(long, default_value_t = 4000)]
    nfeatures: i32,

    /// FAST corner threshold (lower = more features)
    #[arg(long, default_value_t = 7)]
    fast: i32,

    /// Pyramid levels for the ORB extractor
    #[arg(long, default_value_t = 8)]
    levels: i32,

    /// Lowe's ratio test threshold for descriptor matching
    #[arg(long, default_value_t = 0.9)]
    ratio: f32,

    /// Descriptor search window when matching landmarks by projection
    #[arg(long, default_value_t = 12.0)]
    search_radius: f64,

    /// Ratio between the best and second-best descriptor match when
    /// associating landmarks by projection
    #[arg(long, default_value_t = 0.8)]
    assoc_ratio: f32,

    /// Minimum 3D-2D correspondences for PnP
    #[arg(long, default_value_t = 30)]
    min_pnp_points: usize,

    /// PnP RANSAC reprojection threshold in pixels
    #[arg(long, default_value_t = 2.0)]
    pnp_thresh: f64,

    /// Minimum parallax between views before a triangulation is trusted
    #[arg(long, default_value_t = 1.0)]
    min_parallax: f64,

    /// Insert a keyframe at least this often, in frames
    #[arg(long, default_value_t = 10)]
    kf_gap: usize,

    /// Insert a keyframe once the camera has moved this fraction of the median
    /// landmark depth away from the reference keyframe
    #[arg(long, default_value_t = 0.05)]
    kf_baseline: f64,

    /// Upper bound on the scale the map assigns to a bootstrap translation
    #[arg(long, default_value_t = 1.0)]
    max_bootstrap_scale: f64,

    /// Keyframes kept in the local map
    #[arg(long, default_value_t = 8)]
    kf_keep: usize,

    /// Optimize the local map every this many frames (0 disables it)
    #[arg(long, default_value_t = 10)]
    opt_every: usize,

    /// Iterations per map optimization
    #[arg(long, default_value_t = 10)]
    opt_iters: usize,

    /// Refine landmark positions during tracking (local BA's job otherwise)
    #[arg(long)]
    refine_landmarks: bool,

    /// Metres per bootstrap unit: the only way to make the map metric
    #[arg(long)]
    scale: Option<f64>,

    /// Tracking health summary instead of a per-frame table
    #[arg(long)]
    diag: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let config = TrackerConfig {
        search_radius: cli.search_radius,
        association_ratio: cli.assoc_ratio,
        min_pnp_points: cli.min_pnp_points,
        pnp_reproj_threshold: cli.pnp_thresh,
        min_parallax_deg: cli.min_parallax,
        kf_max_frame_gap: cli.kf_gap,
        refine_landmarks: cli.refine_landmarks,
        max_bootstrap_scale: cli.max_bootstrap_scale,
        keyframes_to_keep: cli.kf_keep,
        kf_max_baseline_ratio: cli.kf_baseline,
        motion_scale_hint: cli.scale,
        match_config: rsophus::orb::MatchConfig {
            ratio_threshold: cli.ratio,
            ..rsophus::orb::MatchConfig::default()
        },
        ..TrackerConfig::default()
    };

    let mut video = VideoSource::new(&cli.video)
        .with_context(|| format!("failed to open video: {}", cli.video))?;
    let mut extractor = OrbExtractor::with_params(cli.nfeatures, 1.2, cli.levels, cli.fast)?;
    let mut k_opt: Option<opencv::core::Mat> = None;
    let mut tracker: Option<MapTracker> = None;
    let mut previous = [0.0, 0.0, 0.0];
    let mut optimizations = 0_u64;
    let mut chi_before = 0.0;
    let mut chi_after = 0.0;

    if !cli.diag {
        println!(
            "{:<6} {:<8} {:<8} {:<8} {:<8} {:<7} {:<8} {:>9} {:>9} {:>9} {:>9} {:>7}",
            "frame", "kps", "visible", "corr", "tracked", "new", "kf", "x", "y", "z", "step", "map"
        );
    }

    while let Some(frame) = video.next_frame()? {
        let cols = frame.cols();
        let rows = frame.rows();
        if k_opt.is_none() {
            k_opt = Some(calibrated_camera_matrix(
                f64::from(cols),
                f64::from(rows),
                752.0,
                480.0,
            )?);
        }
        let k_matrix = k_opt.as_ref().context("camera matrix")?;

        let feats = extractor.extract(&frame)?;
        if tracker.is_none() {
            tracker = Some(MapTracker::new(k_matrix.clone(), config.clone())?);
        }
        let tracker = tracker.as_mut().expect("tracker");
        let result = tracker.process(&feats)?;

        if cli.opt_every > 0 && result.frame_id % cli.opt_every as u64 == 0 {
            let options = MapOptimizationOptions {
                max_iter: cli.opt_iters,
                ..MapOptimizationOptions::default()
            };
            match optimize_map(tracker, &options) {
                Ok(Some(report)) => {
                    optimizations += 1;
                    chi_before += report.chi_before;
                    chi_after += report.chi_after;
                    if !cli.diag {
                        println!(
                            "  map optimization: {} keyframes, {} landmarks, {} observations, chi2 {:.6} -> {:.6}",
                            report.keyframes,
                            report.landmarks,
                            report.observations,
                            report.chi_before,
                            report.chi_after
                        );
                    }
                }
                Ok(None) => {}
                Err(e) => eprintln!("map optimization failed: {e:#}"),
            }
        }

        let (x, y, z, step) = match result.pose {
            Some(pose) => {
                let m = pose.as_inner();
                let position = [m[(0, 3)], m[(1, 3)], m[(2, 3)]];
                let step = (position[0] - previous[0])
                    .hypot(position[1] - previous[1])
                    .hypot(position[2] - previous[2]);
                previous = position;
                (position[0], position[1], position[2], step)
            }
            None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        };

        if !cli.diag {
            println!(
                "{:<6} {:<8} {:<8} {:<8} {:<8} {:<7} {:<8} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {:>7}",
                result.frame_id,
                feats.keypoint_count(),
                result.visible,
                result.matched_points,
                result.tracked,
                result.new_points,
                result
                    .keyframe
                    .map_or_else(|| "-".to_string(), |kf| kf.to_string()),
                x,
                y,
                z,
                step,
                tracker.map_size()
            );
        }
    }

    let tracker = tracker.context("no frames")?;
    let stats = tracker.stats();
    println!("=== summary ===");
    println!("frames                : {}", stats.frames);
    println!("tracked (PnP)         : {}", stats.tracked_frames);
    println!("relocalised (2-view)  : {}", stats.relocalised_frames);
    println!("lost                  : {}", stats.lost_frames);
    println!(
        "track rate            : {:.2}%",
        100.0 * stats.tracked_frames as f64 / stats.frames.max(1) as f64
    );
    println!("keyframes             : {}", stats.keyframes);
    let tri = tracker.triangulation;
    println!(
        "triangulation         : {} candidates / {} created / {} duplicates / ratio {} / mapped {} / solve {} / cheirality {} / depth {} / parallax {}",
        tri.candidates,
        tri.created,
        tri.duplicates,
        tri.ratio_rejected,
        tri.already_mapped,
        tri.linear_triangulation_failed,
        tri.behind_camera,
        tri.depth_rejected,
        tri.parallax_rejected
    );
    println!("landmarks live        : {}", tracker.map_size());
    println!("landmarks created     : {}", stats.triangulated_points);
    println!("poses rejected        : {}", stats.rejected_poses);
    println!("map optimizations     : {optimizations}");
    let (observations, rms, worst) = tracker.map_reprojection_error();
    println!(
        "map consistency       : {observations} observations, rms {rms:.2} px, worst {worst:.1} px"
    );
    if optimizations > 0 {
        println!(
            "chi2 over runs        : {:.6} -> {:.6}",
            chi_before, chi_after
        );
    }
    println!("path length           : {:.4} units", stats.path_length);
    println!("mean speed / frame    : {:.5} units", stats.mean_speed);
    println!(
        "scale hint            : {}",
        config.motion_scale_hint.map_or_else(
            || "none (arbitrary units)".to_string(),
            |s| format!("{s} m/unit")
        )
    );
    Ok(())
}
