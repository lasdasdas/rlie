use anyhow::{Context, Result};
use opencv::core::Mat;
use opencv::prelude::*;
use opencv::videoio::{self, VideoCapture};

pub struct VideoSource {
    cam: VideoCapture,
}

impl VideoSource {
    pub fn new(path: &str) -> Result<Self> {
        let cam = VideoCapture::from_file(path, videoio::CAP_ANY)
            .context("failed to open video source")?;
        Ok(Self { cam })
    }

    pub fn next_frame(&mut self) -> Result<Option<Mat>> {
        let mut frame = Mat::default();
        let ok = self.cam.read(&mut frame)?;
        if ok && !frame.empty() {
            Ok(Some(frame))
        } else {
            Ok(None)
        }
    }
}
