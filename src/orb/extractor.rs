use anyhow::Result;
use opencv::core::Ptr;
use opencv::features2d;
use opencv::prelude::*;

use crate::orb::frame::FrameFeatures;

pub struct OrbExtractor {
    orb: Ptr<features2d::ORB>,
}

impl OrbExtractor {
    pub fn new() -> Result<Self> {
        let orb = features2d::ORB::create(
            2000,
            1.2f32,
            8,
            31,
            0,
            2,
            features2d::ORB_ScoreType::HARRIS_SCORE,
            31,
            20,
        )?;
        Ok(Self { orb })
    }

    pub fn extract(&mut self, frame: &Mat) -> Result<FrameFeatures> {
        let mut gray = Mat::default();
        opencv::imgproc::cvt_color_def(frame, &mut gray, opencv::imgproc::COLOR_BGR2GRAY)?;
        let mask = Mat::default();
        let mut keypoints = opencv::core::Vector::<opencv::core::KeyPoint>::new();
        let mut descriptors = Mat::default();
        self.orb
            .detect_and_compute(&gray, &mask, &mut keypoints, &mut descriptors, false)?;
        Ok(FrameFeatures::new(keypoints, descriptors))
    }
}
