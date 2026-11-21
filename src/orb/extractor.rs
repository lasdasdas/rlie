use anyhow::Result;
use opencv::core::Ptr;
use opencv::features2d;
use opencv::prelude::*;

use crate::orb::frame::FrameFeatures;

pub struct OrbExtractor {
    orb: Ptr<features2d::ORB>,
}

impl OrbExtractor {
    /// Defaults measured on EuRoC V1_01_easy: a sensitive FAST corner keeps
    /// feature count up through the blurred / textureless stretches, where the
    /// default 20 dropped to ~1200 features and tracking failed.
    pub fn new() -> Result<Self> {
        Self::with_params(4000, 1.2, 8, 7)
    }

    pub fn with_params(
        nfeatures: i32,
        scale_factor: f32,
        nlevels: i32,
        fast_threshold: i32,
    ) -> Result<Self> {
        let orb = features2d::ORB::create(
            nfeatures,
            scale_factor,
            nlevels,
            31, // edgeThreshold
            0,  // firstLevel
            2,  // WTA_K
            features2d::ORB_ScoreType::FAST_SCORE,
            31, // patchSize
            fast_threshold,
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
        Ok(FrameFeatures::new(
            keypoints,
            descriptors,
            frame.cols() as usize,
            frame.rows() as usize,
        ))
    }
}
