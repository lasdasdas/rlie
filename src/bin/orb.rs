use anyhow::{Context, Result};
use opencv::core::{Point, Scalar};
use opencv::highgui;
use opencv::imgproc;
use opencv::prelude::*;

use rsophus::orb::{FrameFeatures, OrbExtractor, VideoSource, create_camera_matrix};

fn main() -> Result<()> {
    let video_source_path = "test/test.mp4";
    let mut video = VideoSource::new(video_source_path)
        .context("failed to open video; point to a real video file")?;
    let mut extractor = OrbExtractor::new()?;
    let k_matrix = create_camera_matrix(320.0, 320.0, 320.0, 240.0)?;

    let window = "ORB visual odometry";
    highgui::named_window(window, highgui::WINDOW_AUTOSIZE)?;

    let mut prev: Option<FrameFeatures> = None;

    while let Some(frame) = video.next_frame()? {
        let feats = extractor.extract(&frame)?;
        let step = match prev.as_ref() {
            Some(p) => Some(feats.step(p, &k_matrix)?),
            None => None,
        };

        let mut vis = frame.clone();

        let kps = &feats.keypoints;
        for i in 0..kps.len() {
            let kp = kps.get(i)?;
            let center = Point::new(kp.pt().x as i32, kp.pt().y as i32);
            imgproc::circle(
                &mut vis,
                center,
                3,
                Scalar::new(0.0, 0.0, 255.0, 0.0),
                1,
                imgproc::LINE_8,
                0,
            )?;
        }

        if let Some(s) = &step {
            for m in s.matches.as_slice() {
                let kp = feats.keypoints.get(m.query_idx as usize)?;
                let center = Point::new(kp.pt().x as i32, kp.pt().y as i32);
                imgproc::circle(
                    &mut vis,
                    center,
                    3,
                    Scalar::new(0.0, 255.0, 0.0, 0.0),
                    1,
                    imgproc::LINE_8,
                    0,
                )?;
            }
        }

        highgui::imshow(window, &vis)?;
        let key = highgui::wait_key(1)?;
        if key == 113 || key == 27 {
            break;
        }

        prev = Some(feats);
    }

    Ok(())
}
