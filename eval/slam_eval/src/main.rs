//! Run kornia-slam on a frame directory and report the tracker output.
//!
//! The vendored kornia-slam is patched so that every bundle-adjustment call
//! also solves the same problem with rsophus's optimizer and prints a
//! `[rsophus_ba]` comparison line.

use anyhow::Result;
use clap::Parser;
use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_image::{Image, ImageSize};
use kornia_imgproc::features::OrbDetector;
use kornia_slam::frame::Frame;
use kornia_slam::system::{SlamConfig, SlamSystem};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    /// Frame directory (jpg/png) or a single image.
    #[arg(default_value = "datasets/v1_frames")]
    input: PathBuf,
    /// Skip this many frames.
    #[arg(long, default_value_t = 0)]
    start: usize,
    /// Process at most this many frames.
    #[arg(long, default_value_t = 400)]
    max_frames: usize,
    /// Print the tracked pose every N frames.
    #[arg(long, default_value_t = 25)]
    print_every: usize,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let files: Vec<PathBuf> = if cli.input.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&cli.input)?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| {
                path.extension()
                    .is_some_and(|ext| ext == "jpg" || ext == "png")
            })
            .collect();
        files.sort();
        files
    } else {
        vec![cli.input.clone()]
    };

    let camera = PinholeCamera {
        fx: 458.654,
        fy: 457.296,
        cx: 367.215,
        cy: 248.375,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let mut config = SlamConfig::default();
    config.debug = true;
    let mut system = SlamSystem::new(camera, config);
    let detector = OrbDetector::new();

    let mut previous_image: Option<Image<u8, 1>> = None;
    for (idx, path) in files
        .iter()
        .enumerate()
        .skip(cli.start)
        .take(cli.max_frames)
    {
        let luma = image::open(path)?.to_luma8();
        let (width, height) = luma.dimensions();
        let image = Image::new(
            ImageSize {
                width: width as usize,
                height: height as usize,
            },
            luma.into_raw(),
        )?;
        let features = detector.detect_and_extract_u8(&image)?;
        let keypoint_count = features.keypoints_xy.len();
        let frame = Frame {
            idx,
            features,
            pose_world_to_cam: Pose3d::IDENTITY,
            image_size: ImageSize {
                width: width as usize,
                height: height as usize,
            },
            keypoint_colors: vec![[128u8; 3]; keypoint_count],
            u_right: Vec::new(),
            depth: Vec::new(),
            keypoints_undist: Vec::new(),
        };
        // EuRoC cameras run at 20 Hz.
        let timestamp_sec = idx as f64 / 20.0;
        let result = system.process_frame(
            frame,
            previous_image.as_ref(),
            &image,
            timestamp_sec,
            Vec::new(),
        );
        if idx % cli.print_every == 0 {
            let p = result.pose_world_to_cam;
            eprintln!(
                "[slam_eval] frame={idx} status={:?} kps={keypoint_count} t=({:.3}, {:.3}, {:.3})",
                result.status, p.translation.x, p.translation.y, p.translation.z
            );
        }
        previous_image = Some(image);
    }
    Ok(())
}
