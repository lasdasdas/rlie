//! Run slamkit-rs's monocular SLAM on a frame directory and save its map.
//!
//! The map JSON is the input of the rsophus-vs-slamkit bundle adjustment
//! comparison: the library is used unpatched, and the optimizer test happens
//! on the reconstruction it produced.

use clap::Parser;
use std::error::Error;
use slamkit_rs::{CameraIntrinsics, FastBriefDetector, GrayImage, MonocularSlam};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    /// Frame directory (jpg/png).
    #[arg(default_value = "datasets/v1_frames")]
    input: PathBuf,
    /// Process at most this many frames.
    #[arg(long, default_value_t = 400)]
    max_frames: usize,
    /// Print the tracked pose every N frames.
    #[arg(long, default_value_t = 25)]
    print_every: usize,
    /// Where the map is written at the end.
    #[arg(long, default_value = "/tmp/opencode/slamkit_map.json")]
    map_out: PathBuf,
    /// Camera intrinsics (defaults are EuRoC cam0).
    #[arg(long, default_value_t = 458.654)]
    fx: f64,
    #[arg(long, default_value_t = 457.296)]
    fy: f64,
    #[arg(long, default_value_t = 367.215)]
    cx: f64,
    #[arg(long, default_value_t = 248.375)]
    cy: f64,
}

fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();

    let mut files: Vec<PathBuf> = std::fs::read_dir(&cli.input)?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|ext| ext == "jpg" || ext == "png")
        })
        .collect();
    files.sort();

    let intrinsics = CameraIntrinsics::new(cli.fx, cli.fy, cli.cx, cli.cy);
    let mut slam = MonocularSlam::new(intrinsics);
    let detector = FastBriefDetector::new(2000);

    for (idx, path) in files.iter().enumerate().take(cli.max_frames) {
        let luma = image::open(path)?.to_luma8();
        let (width, height) = luma.dimensions();
        let image = GrayImage::new(width as usize, height as usize, luma.into_raw())?;
        let (keypoints, descriptors) = detector.detect_and_compute(&image)?;
        let result = slam.process(idx, &keypoints, &descriptors)?;
        if idx % cli.print_every == 0 {
            let centre = result.camera_centre();
            eprintln!(
                "[slamkit] frame={idx} status={:?} kps={} inliers={} map={} t=({:.3}, {:.3}, {:.3})",
                result.status,
                keypoints.len(),
                result.inliers,
                result.map_size,
                centre.x,
                centre.y,
                centre.z
            );
        }
    }

    slam.save_map(&cli.map_out)?;
    eprintln!(
        "[slamkit] saved map to {} ({} points, {} keyframes)",
        cli.map_out.display(),
        slam.map_size(),
        slam.keyframe_count()
    );
    Ok(())
}
