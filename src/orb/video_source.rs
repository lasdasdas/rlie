use anyhow::{Context, Result};
use opencv::core::Mat;
use opencv::prelude::*;
use opencv::videoio::{self, VideoCapture};
use std::path::PathBuf;

/// Frame source: either a video file, or a directory of numbered images.
///
/// The image-sequence mode exists because the OpenCV build we link against
/// expects a newer ffmpeg than the one on the box; decoding a folder of frames
/// avoids the videoio dependency entirely.
pub struct VideoSource {
    cam: Option<VideoCapture>,
    frames: Vec<PathBuf>,
    next: usize,
}

impl VideoSource {
    pub fn new(path: &str) -> Result<Self> {
        let p = PathBuf::from(path);
        if p.is_dir() {
            let mut frames: Vec<PathBuf> = std::fs::read_dir(&p)
                .with_context(|| format!("failed to list frames in {path}"))?
                .filter_map(std::result::Result::ok)
                .map(|e| e.path())
                .filter(|f| {
                    f.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                        matches!(
                            e.to_ascii_lowercase().as_str(),
                            "png" | "jpg" | "jpeg" | "bmp"
                        )
                    })
                })
                .collect();
            frames.sort();
            anyhow::ensure!(!frames.is_empty(), "no images found in {path}");
            return Ok(Self {
                cam: None,
                frames,
                next: 0,
            });
        }
        let cam = VideoCapture::from_file(path, videoio::CAP_ANY)
            .with_context(|| format!("failed to open video source: {path}"))?;
        Ok(Self {
            cam: Some(cam),
            frames: Vec::new(),
            next: 0,
        })
    }

    pub fn next_frame(&mut self) -> Result<Option<Mat>> {
        if let Some(cam) = &mut self.cam {
            let mut frame = Mat::default();
            let ok = cam.read(&mut frame)?;
            if ok && !frame.empty() {
                return Ok(Some(frame));
            }
            return Ok(None);
        }

        let Some(path) = self.frames.get(self.next).cloned() else {
            return Ok(None);
        };
        self.next += 1;
        let frame = opencv::imgcodecs::imread(&path, opencv::imgcodecs::IMREAD_COLOR)
            .with_context(|| format!("failed to read {}", path.display()))?;
        if frame.empty() {
            return Ok(None);
        }
        Ok(Some(frame))
    }

    pub fn frame_count(&self) -> Option<usize> {
        if self.cam.is_some() {
            None
        } else {
            Some(self.frames.len())
        }
    }
}
