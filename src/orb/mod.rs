pub mod extractor;
pub mod frame;
pub mod map_optimizer;
pub mod tracker;
pub mod video_source;

use opencv::core::Mat;

pub use extractor::OrbExtractor;
pub use frame::{FrameFeatures, MatchConfig, StepResult};
pub use map_optimizer::{MapOptimizationOptions, MapOptimizationResult, optimize_map};
pub use tracker::{
    Keyframe, MapPoint, MapTracker, TrackResult, TrackStatus, TrackerConfig, TrackerStats,
    TriangulationStats,
};
pub use video_source::VideoSource;

pub fn create_camera_matrix(fx: f64, fy: f64, cx: f64, cy: f64) -> anyhow::Result<Mat> {
    let values = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0];
    let rows = [&values[0..3], &values[3..6], &values[6..9]];
    Ok(Mat::from_slice_2d(&rows)?)
}

/// Calibrated intrinsics for the downloaded EuRoC sequence (EuRoC.yaml):
///
/// ```yaml
/// Camera.fx: 458.654
/// Camera.fy: 457.296
/// Camera.cx: 367.215
/// Camera.cy: 248.375
/// Camera.width: 752      # native
/// Camera.height: 480     # native
/// ```
///
/// K is recomputed for whatever `w×h` the video actually is, so the focal
/// lengths / principal point stay in physical (pixel) units even when the
/// stored clip has been downscaled to 640×480.
pub fn calibrated_camera_matrix(
    w: f64,
    h: f64,
    native_w: f64,
    native_h: f64,
) -> anyhow::Result<Mat> {
    let fx = 458.654 * w / native_w;
    let fy = 457.296 * h / native_h;
    let cx = 367.215 * w / native_w;
    let cy = 248.375 * h / native_h;
    create_camera_matrix(fx, fy, cx, cy)
}
