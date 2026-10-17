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
        self.step_with_config(prev, k_matrix, &MatchConfig::default())
    }

    pub fn step_with_config(
        &self,
        prev: &FrameFeatures,
        k_matrix: &Mat,
        config: &MatchConfig,
    ) -> Result<StepResult> {
        if self.descriptors.rows() == 0 || prev.descriptors.rows() == 0 {
            return Ok(StepResult {
                transform: None,
                matches: Vector::new(),
                inlier_mask: Vec::new(),
            });
        }

        let mut matcher = features2d::BFMatcher::create(NORM_HAMMING, false)?;
        matcher.add(&prev.descriptors)?;
        matcher.train()?;

        let mut knn = Vector::<Vector<DMatch>>::new();
        matcher.knn_match_def(&self.descriptors, &mut knn, 2)?;
        let mut matches = Vector::<DMatch>::new();
        for i in 0..knn.len() {
            let pair = knn.get(i)?;
            if pair.len() < 2 {
                continue;
            }
            let m1 = pair.get(0)?;
            let m2 = pair.get(1)?;
            if m1.distance < config.ratio_threshold * m2.distance {
                matches.push(m1);
            }
        }

        let (transform, inlier_mask) =
            find_se3_transform(k_matrix, &matches, &self.keypoints, &prev.keypoints, config)?;

        let inlier_matches: Vector<DMatch> = matches
            .iter()
            .enumerate()
            .filter(|(i, _)| inlier_mask.get(*i).copied().unwrap_or(0) == 1)
            .map(|(_, m)| m.clone())
            .collect();

        Ok(StepResult {
            transform,
            matches: inlier_matches,
            inlier_mask,
        })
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
    pub inlier_mask: Vec<u8>,
}

pub struct MatchConfig {
    pub ratio_threshold: f32,
    pub min_inliers: usize,
    pub max_rot_angle: f64,
    pub ransac_threshold: f64,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            ratio_threshold: 0.75,
            min_inliers: 6,
            max_rot_angle: 1.0,
            ransac_threshold: 1.5,
        }
    }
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
    config: &MatchConfig,
) -> Result<(Option<ManifoldW<SE3>>, Vec<u8>)> {
    if matches.len() < 8 {
        return Ok((None, vec![]));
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
                config.ransac_threshold,
                2000,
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
                config.ransac_threshold,
                2000,
                &mut Mat::default(),
            )?
        }
    };

    let mut rmat = Mat::default();
    let mut tvec = Mat::default();
    let mut pose_mask = Mat::default();
    let inliers = {
        #[cfg(ocvrs_has_module_geometry)]
        {
            epipolar::recover_pose_1(
                &essential,
                &pts_curr,
                &pts_prev,
                k_matrix,
                &mut rmat,
                &mut tvec,
                &mut pose_mask,
            )?
        }
        #[cfg(all(ocvrs_has_module_calib3d, not(ocvrs_has_module_geometry)))]
        {
            epipolar::recover_pose_estimated(
                &essential,
                &pts_curr,
                &pts_prev,
                k_matrix,
                &mut rmat,
                &mut tvec,
                &mut pose_mask,
            )?
        }
    };

    let mut r64 = Mat::default();
    let mut t64 = Mat::default();
    rmat.convert_to_def(&mut r64, opencv::core::CV_64FC1)?;
    tvec.convert_to_def(&mut t64, opencv::core::CV_64FC1)?;

    let mask_bytes: &[u8] = pose_mask.data_bytes().unwrap_or(&[]);
    let mask_1d: Vec<u8> = if mask_bytes.len() == matches.len() {
        mask_bytes
            .iter()
            .map(|&v| if v > 0 { 1 } else { 0 })
            .collect()
    } else {
        vec![0u8; matches.len()]
    };

    if (inliers as usize) >= config.min_inliers {
        if rotation_angle(&r64)? > config.max_rot_angle {
            return Ok((None, mask_1d));
        }
        return Ok((Some(se3_from_rmat_tvec(&r64, &t64)?), mask_1d));
    }

    if let Some(rel) = rotation_only_fallback(&pts_curr, &pts_prev, k_matrix, config.max_rot_angle)?
    {
        return Ok((Some(rel), mask_1d));
    }
    Ok((None, mask_1d))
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

fn mat_at(m: &Mat, i: i32, j: i32) -> Result<f64> {
    Ok(*m.at_2d::<f64>(i, j)?)
}

fn rotation_angle(rmat: &Mat) -> Result<f64> {
    let trace = mat_at(rmat, 0, 0)? + mat_at(rmat, 1, 1)? + mat_at(rmat, 2, 2)?;
    let c = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0);
    Ok(c.acos())
}

fn rotation_only_fallback(
    pts_curr: &Mat,
    pts_prev: &Mat,
    k_matrix: &Mat,
    max_rot_angle: f64,
) -> Result<Option<ManifoldW<SE3>>> {
    let mut hmask = Mat::default();
    let h = epipolar::find_homography(pts_curr, pts_prev, &mut hmask, epipolar::RANSAC, 3.0)?;
    if h.rows() == 0 {
        return Ok(None);
    }
    let mut hk = Mat::default();
    opencv::core::gemm(&h, k_matrix, 1.0, &Mat::default(), 0.0, &mut hk, 0)?;
    let mut r_est = Mat::default();
    if !opencv::core::solve(k_matrix, &hk, &mut r_est, opencv::core::DECOMP_SVD)? {
        return Ok(None);
    }
    if rotation_angle(&r_est)? > max_rot_angle {
        return Ok(None);
    }
    let t_zero = Mat::from_slice_2d(&[&[0.0f64], &[0.0f64], &[0.0f64]])?;
    Ok(Some(se3_from_rmat_tvec(&r_est, &t_zero)?))
}
