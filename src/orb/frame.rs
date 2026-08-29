use anyhow::Result;
use nalgebra as na;
use opencv::core::{DMatch, KeyPoint, Mat, NORM_HAMMING, Point2f, Vector};
use opencv::features2d;
use opencv::prelude::*;

#[cfg(all(ocvrs_has_module_calib3d, not(ocvrs_has_module_geometry)))]
use opencv::calib3d as epipolar;
#[cfg(ocvrs_has_module_geometry)]
use opencv::geometry as epipolar;

use crate::lie_types::lie::ManifoldW;
use crate::lie_types::se3::SE3;

pub struct FrameFeatures {
    pub keypoints: Vector<KeyPoint>,
    pub descriptors: Mat,
}

impl FrameFeatures {
    pub fn new(keypoints: Vector<KeyPoint>, descriptors: Mat) -> Self {
        Self {
            keypoints,
            descriptors,
        }
    }

    pub fn step(&self, prev: &FrameFeatures, k_matrix: &Mat) -> Result<StepResult> {
        // Skip matching when either frame produced no descriptors (e.g. a blank
        // frame). An empty `Mat` has type 0 / 0 columns, which makes
        // BFMatcher::match_ fail the `batchDistance` type/cols assertion.
        if self.descriptors.rows() == 0 || prev.descriptors.rows() == 0 {
            return Ok(StepResult {
                transform: None,
                matches: Vector::new(),
            });
        }

        let mut matcher = features2d::BFMatcher::create(NORM_HAMMING, true)?;
        matcher.add(&prev.descriptors)?;
        matcher.train()?;

        let mut matches = Vector::<DMatch>::new();
        matcher.match_(&self.descriptors, &mut matches, &Mat::default())?;

        let transform = find_se3_transform(k_matrix, &matches, &self.keypoints, &prev.keypoints)?;
        Ok(StepResult { transform, matches })
    }

    pub fn keypoint_count(&self) -> usize {
        self.keypoints.len()
    }

    pub fn clone_keypoints(&self) -> Vector<KeyPoint> {
        let mut out = Vector::<KeyPoint>::new();
        for i in 0..self.keypoints.len() {
            out.push(self.keypoints.get(i).expect("keypoint index"));
        }
        out
    }
}

pub struct StepResult {
    pub transform: Option<ManifoldW<SE3>>,
    pub matches: Vector<DMatch>,
}

fn points_to_mat(pts: &Vector<Point2f>) -> Result<Mat> {
    let mut data: Vec<f32> = Vec::with_capacity(pts.len() * 2);
    for i in 0..pts.len() {
        let p = pts.get(i)?;
        data.push(p.x);
        data.push(p.y);
    }
    let rows: Vec<&[f32]> = data.chunks(2).collect();
    Ok(Mat::from_slice_2d(&rows)?)
}

fn find_se3_transform(
    k_matrix: &Mat,
    matches: &Vector<DMatch>,
    kp_curr: &Vector<KeyPoint>,
    kp_prev: &Vector<KeyPoint>,
) -> Result<Option<ManifoldW<SE3>>> {
    if matches.len() < 8 {
        return Ok(None);
    }

    let mut pts_curr = Vector::<Point2f>::new();
    let mut pts_prev = Vector::<Point2f>::new();
    for i in 0..matches.len() {
        let m = matches.get(i)?;
        pts_curr.push(kp_curr.get(m.query_idx as usize)?.pt());
        pts_prev.push(kp_prev.get(m.train_idx as usize)?.pt());
    }

    let pts_curr = points_to_mat(&pts_curr)?;
    let pts_prev = points_to_mat(&pts_prev)?;

    let essential = {
        #[cfg(ocvrs_has_module_geometry)]
        {
            epipolar::find_essential_mat(
                &pts_curr,
                &pts_prev,
                k_matrix,
                8,
                0.999,
                1.0,
                1000,
                &mut Mat::default(),
            )?
        }
        #[cfg(all(ocvrs_has_module_calib3d, not(ocvrs_has_module_geometry)))]
        {
            epipolar::find_essential_mat(
                &pts_curr,
                &pts_prev,
                k_matrix,
                8,
                0.999,
                1.0,
                1000,
                &mut Mat::default(),
            )?
        }
    };

    let mut rmat = Mat::default();
    let mut tvec = Mat::default();
    let mut pose_mask = Mat::default();
    #[cfg(ocvrs_has_module_geometry)]
    epipolar::recover_pose_1(
        &essential,
        &pts_curr,
        &pts_prev,
        k_matrix,
        &mut rmat,
        &mut tvec,
        &mut pose_mask,
    )?;
    #[cfg(all(ocvrs_has_module_calib3d, not(ocvrs_has_module_geometry)))]
    epipolar::recover_pose_estimated(
        &essential,
        &pts_curr,
        &pts_prev,
        k_matrix,
        &mut rmat,
        &mut tvec,
        &mut pose_mask,
    )?;

    Ok(Some(se3_from_rmat_tvec(&rmat, &tvec)?))
}

fn se3_from_rmat_tvec(rmat: &Mat, tvec: &Mat) -> Result<ManifoldW<SE3>> {
    let mut m = na::OMatrix::<f64, na::U4, na::U4>::identity();
    for i in 0..3 {
        for j in 0..3 {
            m[(i, j)] = *rmat.at_2d::<f64>(i as i32, j as i32)?;
        }
        m[(i, 3)] = *tvec.at_2d::<f64>(i as i32, 0)?;
    }
    Ok(ManifoldW::<SE3>::na_new(m))
}
