#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{BaseEdge, EdgeTrait};
use crate::lie_types::lie::{JacobianW, ManifoldW, SqMatrixTrait, ToDMatrix};
use crate::lie_types::se3::SE3;
use crate::utils::{VertexCastError, try_downcast_vertex};
use crate::vertices::vertex::{CamVertex, VertexTrait};

#[derive(Clone, Copy)]
pub struct CamRelativeScaleFreeEdgeMarker;

/// Weight of the log-magnitude term relative to the direction error. Small
/// enough not to fight the map's scale, large enough to keep the pose chain
/// from collapsing.
const MAGNITUDE_WEIGHT: f64 = 0.1;

/// Relative pose constraint between two camera vertices that keeps the full
/// rotation and the translation *direction*, but not its magnitude.
///
/// Camera vertices store `T_cw`, so the relative pose from keyframe `i` into
/// keyframe `j` is `T_j_i = xj * xi^-1` and the error transform is
/// `m = z^-1 * xj * xi^-1`. The residual is
///
/// ```text
/// r = [ P(d_z) * t_m / |t_m| ; Log(R_m) ]
/// ```
///
/// with `d_z = t_z / |t_z|` the measured translation direction and
/// `P(d) = I - d d^T`. The translation block is zero exactly when the
/// estimated direction is parallel to the measured one; its two effective
/// degrees of freedom are the direction, not the distance.
///
/// This is the right constraint for a monocular pose graph: a two-view
/// estimate only knows the translation up to an arbitrary scale, and insisting
/// on its magnitude makes the optimizer satisfy the pose chain by sliding
/// landmarks along their viewing rays. The scale gauge then has to come from a
/// measurement that carries the map's own scale (a map-derived relative edge).
///
/// A strictly direction-only constraint is not enough, though: with nothing
/// tying the keyframe spacing to the map, the whole pose chain can collapse
/// onto itself. So the residual carries a weak log-magnitude term along `d_z`:
/// it is invariant to a uniform rescaling of the measurement and the poses
/// (the gauge), but it anchors the *relative* scale between them.
///
/// The translation block is rank two on purpose. Passing an isotropic
/// information matrix is equivalent to the projected one, because the
/// translation Jacobian rows already lie in the `P(d_z)` plane.
pub type CamRelativeScaleFreeEdge = BaseEdge<
    ManifoldW<SE3>,
    JacobianW<SE3>,
    2,
    (JacobianW<SE3>, JacobianW<SE3>),
    CamRelativeScaleFreeEdgeMarker,
>;

impl CamRelativeScaleFreeEdge {
    fn cameras<'a>(
        v: &'a [&'a dyn VertexTrait],
    ) -> Result<(&'a CamVertex, &'a CamVertex), VertexCastError> {
        Ok((
            try_downcast_vertex::<CamVertex>(v[0].as_any())?,
            try_downcast_vertex::<CamVertex>(v[1].as_any())?,
        ))
    }

    fn error_transform(&self, xi: &CamVertex, xj: &CamVertex) -> ManifoldW<SE3> {
        self.data.inverse() * (xj.data * xi.data.inverse())
    }

    fn translation(pose: &ManifoldW<SE3>) -> na::Vector3<f64> {
        pose.as_inner().fixed_view::<3, 1>(0, 3).into_owned()
    }

    fn degenerate(m: &ManifoldW<SE3>, z: &ManifoldW<SE3>) -> bool {
        Self::translation(m).norm() < 1.0e-9 || Self::translation(z).norm() < 1.0e-9
    }
}

impl EdgeTrait for CamRelativeScaleFreeEdge {
    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        (idx < 2).then(|| std::any::TypeId::of::<CamVertex>())
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.try_get_residual(v).unwrap_or_else(|e| panic!("{}", e))
    }

    fn try_get_residual(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<na::DVector<f64>, VertexCastError> {
        let (xi, xj) = Self::cameras(v)?;
        let m = self.error_transform(xi, xj);
        let error = m.llog();

        // No usable direction (a measurement or estimate without baseline):
        // fall back to the full relative error rather than divide by zero.
        if Self::degenerate(&m, &self.data) {
            return Ok(error.to_dv());
        }

        let t_m = Self::translation(&m);
        let t_z = Self::translation(&self.data);
        let n = t_m / t_m.norm();
        let d_z = t_z / t_z.norm();
        let p_z = na::Matrix3::identity() - d_z * d_z.transpose();

        let magnitude = MAGNITUDE_WEIGHT * (t_m.norm() / t_z.norm()).ln();
        let mut residual = na::Vector6::<f64>::zeros();
        residual
            .fixed_rows_mut::<3>(0)
            .copy_from(&(p_z * n + d_z * magnitude));
        residual
            .fixed_rows_mut::<3>(3)
            .copy_from(&error.as_inner().fixed_rows::<3>(3));
        Ok(residual.to_dv())
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        self.try_compute_jacobians(v)
            .unwrap_or_else(|e| panic!("{}", e));
    }

    fn try_compute_jacobians(&mut self, v: &[&dyn VertexTrait]) -> Result<(), VertexCastError> {
        let (xi, xj) = Self::cameras(v)?;
        let z = self.data;
        let m = self.error_transform(xi, xj);
        let error = m.llog();

        // Right perturbation (x <- x * exp(dx)) of m = z^-1 * xj * xi^-1:
        // both perturbations act on the right of m through exp(+-Ad_xi dx).
        let ad_xi = xi.data.adjoint();
        let ad_xi = ad_xi.as_inner();

        if Self::degenerate(&m, &z) {
            let jac = error.right_jacobian_inv().as_inner() * ad_xi;
            self.jacobians.0 = JacobianW::<SE3>::na_new(-jac);
            self.jacobians.1 = JacobianW::<SE3>::na_new(jac);
            return Ok(());
        }

        let r_m = m.get_rotation().into_inner();
        let t_m = Self::translation(&m);
        let t_z = Self::translation(&z);

        let mut jac = na::SMatrix::<f64, 6, 6>::zeros();

        // Rotation rows: d Log(R_m exp(w)) / dw = Jr^-1(phi), which is the
        // rotation block of the full SE3 right-Jacobian inverse.
        let jr_inv = error.left_jacobian_inv() * m.adjoint();
        jac.fixed_view_mut::<3, 6>(3, 0)
            .copy_from(&jr_inv.as_inner().fixed_view::<3, 6>(3, 0));

        // Translation-direction rows. m <- m * exp([v; w]) gives
        // t_m <- R_m * V(w) * v + t_m, so at the linearization point
        // dt_m/d[v; w] = [R_m, 0]; the direction derivative is
        // P(n) / |t_m| times that, projected perpendicular to d_z.
        let norm = t_m.norm();
        let n = t_m / norm;
        let d_z = t_z / t_z.norm();
        let p_z = na::Matrix3::identity() - d_z * d_z.transpose();
        let p_n = na::Matrix3::identity() - n * n.transpose();
        let mut dn_du = na::SMatrix::<f64, 3, 6>::zeros();
        dn_du
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(p_n * r_m / norm));
        jac.fixed_view_mut::<3, 6>(0, 0).copy_from(&(p_z * dn_du));

        // Weak log-magnitude term: d(alpha * log|t_m|)/du
        //   = alpha * d_z * n^T/|t_m| * dt_m/du, with dt_m/d[v; w] = [R_m, 0].
        let magnitude_block = MAGNITUDE_WEIGHT * d_z * (n.transpose() / norm) * r_m;
        let mut magnitude_view = jac.fixed_view_mut::<3, 3>(0, 0);
        magnitude_view += magnitude_block;

        let jac = jac * ad_xi;
        self.jacobians.0 = JacobianW::<SE3>::na_new(-jac);
        self.jacobians.1 = JacobianW::<SE3>::na_new(jac);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lie_types::lie::TangentW;
    use crate::vertices::vertex::CameraIntrinsics;

    fn camera(pose: ManifoldW<SE3>) -> CamVertex {
        CamVertex::new_with_storage(pose, true, CameraIntrinsics::default())
    }

    fn edge(z: ManifoldW<SE3>) -> CamRelativeScaleFreeEdge {
        CamRelativeScaleFreeEdge::new(
            z,
            [0, 1],
            JacobianW::<SE3>::na_new(na::SMatrix::<f64, 6, 6>::identity()),
        )
    }

    fn with_scaled_translation(pose: ManifoldW<SE3>, scale: f64) -> ManifoldW<SE3> {
        let mut m = *pose.as_inner();
        for i in 0..3 {
            m[(i, 3)] *= scale;
        }
        ManifoldW::<SE3>::na_new(m)
    }

    /// The residual is zero at the true relative pose and does not change
    /// when the whole scene (measurement and poses) is rescaled.
    #[test]
    fn residual_is_scale_invariant() {
        let xi = SE3::from_xyzrpy(0.3, -0.2, 0.1, 0.02, -0.01, 0.03);
        let xj = SE3::from_xyzrpy(1.1, 0.4, -0.3, 0.05, 0.02, -0.04);
        let xi_inv = xi.as_inner().try_inverse().expect("inverse");
        let z = xj * ManifoldW::<SE3>::na_new(xi_inv);

        let (v0, v1) = (camera(xi), camera(xj));
        let e = edge(z);
        let residual = e.try_get_residual(&[&v0, &v1]).expect("residual");
        assert!(residual.norm() < 1.0e-9, "not zero at truth: {residual:?}");

        // Scale the translation of the measurement and both poses.
        let (v0, v1) = (
            camera(with_scaled_translation(xi, 7.0)),
            camera(with_scaled_translation(xj, 7.0)),
        );
        let e = edge(with_scaled_translation(z, 7.0));
        let residual = e.try_get_residual(&[&v0, &v1]).expect("residual");
        assert!(
            residual.norm() < 1.0e-9,
            "not scale invariant: {residual:?}"
        );
    }

    /// Analytic jacobians must match finite differences of the residual under
    /// right perturbations of each camera.
    #[test]
    fn jacobians_match_finite_difference() {
        let xi = SE3::from_xyzrpy(0.3, -0.2, 0.1, 0.02, -0.01, 0.03);
        let xj = SE3::from_xyzrpy(1.1, 0.4, -0.3, 0.05, 0.02, -0.04);
        // A measurement that is close to, but not exactly, the relative pose:
        // the residual is non-zero, which is where the jacobians matter.
        let xi_inv = xi.as_inner().try_inverse().expect("inverse");
        let truth = xj * ManifoldW::<SE3>::na_new(xi_inv);
        let z = truth * SE3::from_xyzrpy(0.2, -0.1, 0.05, 0.01, 0.02, -0.01);

        let (v0, v1) = (camera(xi), camera(xj));
        let mut e = edge(z);
        e.try_compute_jacobians(&[&v0, &v1]).expect("jacobians");
        let analytic = [
            e.jacobians.0.as_inner().clone_owned(),
            e.jacobians.1.as_inner().clone_owned(),
        ];

        let eps = 1.0e-6;
        for (slot, base) in [(0usize, xi), (1usize, xj)] {
            let mut numeric = na::SMatrix::<f64, 6, 6>::zeros();
            for k in 0..6 {
                let mut delta = na::SVector::<f64, 6>::zeros();
                delta[k] = eps;
                let plus = base * TangentW::<SE3>::na_new(delta).eexp();
                let minus = base * TangentW::<SE3>::na_new(-delta).eexp();
                let (vp, vm) = (camera(plus), camera(minus));
                let rp = if slot == 0 {
                    edge(z).try_get_residual(&[&vp, &v1])
                } else {
                    edge(z).try_get_residual(&[&v0, &vp])
                }
                .expect("residual +");
                let rm = if slot == 0 {
                    edge(z).try_get_residual(&[&vm, &v1])
                } else {
                    edge(z).try_get_residual(&[&v0, &vm])
                }
                .expect("residual -");
                numeric.set_column(k, &((rp - rm) / (2.0 * eps)));
            }
            let error = (numeric - analytic[slot]).norm();
            assert!(
                error < 1.0e-4,
                "vertex {slot}: numeric\n{numeric}\nvs analytic\n{}",
                analytic[slot]
            );
        }
    }
}
