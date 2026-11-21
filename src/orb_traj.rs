use crate::lie_types::lie::{ManifoldW, SqMatrixTrait};
use crate::lie_types::se3::SE3;
use crate::orb::StepResult;
use nalgebra as na;

/// Scaling factor for display: recover_pose returns unit-norm translation,
/// so we shrink to keep the trajectory near the origin for visualization.
pub const TRAJ_SCALE: f64 = 0.01;

/// Accumulates the absolute SE(3) trajectory from frame-to-frame relative poses.
#[derive(Default)]
pub struct TrajectoryEstimator {
    pub abs: Option<ManifoldW<SE3>>,
    pub last_rel: Option<ManifoldW<SE3>>,
    pub frame_id: u64,
    pub total_pairs: u64,
    pub lost_frames: u64,
    /// Multiplies the unit-norm translation from recover_pose to
    /// approximate the true metric scale. Two-view essential-matrix recovery
    /// only gives a unit direction, so this is a display aid, not a metric.
    pub scale: f64,
}

impl TrajectoryEstimator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the metric scale from external calibration (e.g. EuRoC ground truth).
    pub fn set_scale(&mut self, scale: f64) {
        self.scale = scale;
    }

    /// Process one frame's step result. Returns (status, rot_deg, rel_tx, rel_ty, rel_tz).
    pub fn process(&mut self, step: Option<&StepResult>) -> (String, f64, f64, f64, f64) {
        let mut status = "n/a".to_string();
        let mut rot_deg = 0.0f64;
        let mut rel_tx = 0.0f64;
        let mut rel_ty = 0.0f64;
        let mut rel_tz = 0.0f64;

        if let Some(step) = step {
            self.total_pairs += 1;

            if let Some(rel) = &step.transform {
                let rel_inv = rel.inverse();
                let abs_t = rel_inv.as_inner()[(0, 3)] * TRAJ_SCALE * self.scale;
                let abs_ty = rel_inv.as_inner()[(1, 3)] * TRAJ_SCALE * self.scale;
                let abs_tz = rel_inv.as_inner()[(2, 3)] * TRAJ_SCALE * self.scale;

                let new_abs = match self.abs.take() {
                    Some(a) => ManifoldW::<SE3>::na_new(a.as_inner() * rel_inv.as_inner()),
                    None => {
                        let mut id = na::OMatrix::<f64, na::U4, na::U4>::identity();
                        id[(0, 3)] = abs_t;
                        id[(1, 3)] = abs_ty;
                        id[(2, 3)] = abs_tz;
                        ManifoldW::<SE3>::na_new(id)
                    }
                };
                rot_deg = rotation_angle(rel) * 180.0 / std::f64::consts::PI;
                status = "ok".to_string();
                self.abs = Some(new_abs);
                self.last_rel = Some(*rel);
                rel_tx = abs_t;
                rel_ty = abs_ty;
                rel_tz = abs_tz;
            } else {
                // No pose for this pair: hold the last position. Re-applying the
                // previous motion would fabricate trajectory.
                status = "HOLD".to_string();
                self.lost_frames += 1;
            }
        }

        self.frame_id += 1;
        (status, rot_deg, rel_tx, rel_ty, rel_tz)
    }

    pub fn abs_t(&self) -> f64 {
        self.abs
            .as_ref()
            .map(|a| a.as_inner()[(0, 3)] * TRAJ_SCALE * self.scale)
            .unwrap_or(0.0)
    }

    pub fn abs_matrix(&self) -> [f64; 16] {
        if let Some(a) = &self.abs {
            let m = a.as_inner();
            let mut arr = [0.0f64; 16];
            for j in 0..4 {
                for i in 0..4 {
                    arr[j * 4 + i] = if j == 3 && i < 3 {
                        m[(i, j)] * TRAJ_SCALE * self.scale
                    } else {
                        m[(i, j)]
                    };
                }
            }
            arr
        } else {
            let mut id = [0.0f64; 16];
            id[0] = 1.0;
            id[5] = 1.0;
            id[10] = 1.0;
            id[15] = 1.0;
            id
        }
    }
}

pub fn rotation_angle(se3: &ManifoldW<SE3>) -> f64 {
    let m = se3.as_inner();
    let r = m.fixed_view::<3, 3>(0, 0);
    let trace = r[(0, 0)] + r[(1, 1)] + r[(2, 2)];
    let c = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0);
    c.acos()
}

pub fn euler_angles(se3: &ManifoldW<SE3>) -> (f64, f64, f64) {
    let m = se3.as_inner();
    let r = m.fixed_view::<3, 3>(0, 0);
    let pitch = (-r[(2, 0)]).asin();
    let yaw = r[(1, 0)].atan2(r[(0, 0)]);
    let roll = r[(2, 1)].atan2(r[(2, 2)]);
    (
        roll * 180.0 / std::f64::consts::PI,
        pitch * 180.0 / std::f64::consts::PI,
        yaw * 180.0 / std::f64::consts::PI,
    )
}
