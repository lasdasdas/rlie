pub mod extractor;
pub mod frame;
pub mod video_source;

use opencv::core::Mat;

pub use extractor::OrbExtractor;
pub use frame::{FrameFeatures, StepResult};
pub use video_source::VideoSource;

pub fn create_camera_matrix(fx: f64, fy: f64, cx: f64, cy: f64) -> anyhow::Result<Mat> {
    let values = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0];
    let rows = [&values[0..3], &values[3..6], &values[6..9]];
    Ok(Mat::from_slice_2d(&rows)?)
}
