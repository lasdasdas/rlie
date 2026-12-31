#![allow(clippy::many_single_char_names)]
use nalgebra as na;

use crate::edges::edge::{
    Analytic, AnalyticJacobian, Autodiff, EdgeOf, JacobianMode, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{JacobianW, LieScalar, ManifoldW, RealLift, RealPart};
use crate::lie_types::matrix::ToDVector;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::CamVertex;

#[derive(Clone, Copy, Debug, Default)]
pub struct CamRelativeScaleFreeKind;

/// Tangent-residual info matrix (`OSIZE x OSIZE`).
pub type InfoMat = <SE3 as crate::lie_types::lie::LieTrait>::JacobianT;
pub type JacobianTypes = (JacobianW<SE3>, JacobianW<SE3>);
pub type VertexTypes = (CamVertex, CamVertex);

/// Weight of the log-magnitude term relative to the direction error. Small
/// enough not to fight the map's scale, large enough to keep the pose chain
/// from collapsing.
const MAGNITUDE_WEIGHT: f64 = 0.1;

/// Translation norm below which the direction is not defined; both the
/// measurement and the current relative pose fall back to the full
/// log-relative error. This is a deliberate non-differentiable fallback.
const MIN_TRANSLATION_NORM: f64 = 1.0e-9;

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
/// The translation Jacobian has a direction component in `P(d_z)` and a weak
/// magnitude component along `d_z`; isotropic information is not equivalent to a
/// projected one.
///
/// If either translation norm falls below `MIN_TRANSLATION_NORM`, the
/// direction is undefined: the residual falls back to the full relative
/// `Log(m)` error and the Jacobian to its derivative. That switch is explicit
/// and intentionally non-differentiable at the threshold.
pub type CamRelativeScaleFreeSE3Edge<Mode> =
    EdgeOf<ManifoldW<SE3>, InfoMat, 2, JacobianTypes, VertexTypes, Mode, CamRelativeScaleFreeKind>;

/// Analytic variant of [`CamRelativeScaleFreeSE3Edge`].
pub type CamRelativeScaleFreeSE3EdgeAnalytic = CamRelativeScaleFreeSE3Edge<Analytic>;

/// Dual-autodiff variant of [`CamRelativeScaleFreeSE3Edge`].
pub type CamRelativeScaleFreeSE3EdgeAutodiff = CamRelativeScaleFreeSE3Edge<Autodiff>;

fn translation_s<S: LieScalar + RealLift + 'static + RealPart + 'static>(
    pose: &ManifoldW<SE3<S>>,
) -> na::SVector<S, 3> {
    pose.as_inner().fixed_view::<3, 1>(0, 3).into_owned()
}

fn norm_s<S: LieScalar + RealLift + 'static + RealPart + 'static>(v: &na::SVector<S, 3>) -> S {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn project_perp<S: LieScalar + RealLift + 'static + RealPart + 'static>(
    d: &na::SVector<S, 3>,
    v: &na::SVector<S, 3>,
) -> na::SVector<S, 3> {
    let dot = d[0] * v[0] + d[1] * v[1] + d[2] * v[2];
    na::SVector::<S, 3>::new(v[0] - d[0] * dot, v[1] - d[1] * dot, v[2] - d[2] * dot)
}

impl<Mode> TypedEdge<VertexTypes> for CamRelativeScaleFreeSE3Edge<Mode>
where
    Mode: JacobianMode,
{
    fn eval<S: LieScalar + RealLift + 'static + RealPart + 'static>(
        &self,
        (xi, xj): &(ManifoldW<SE3<S>>, ManifoldW<SE3<S>>),
        _refs: &<VertexTypes as VertexTuple>::RefTuple<'_>,
    ) -> na::DVector<S> {
        let z = (*self.data()).map_scalar(S::from_f64);
        let m = z.inverse() * (*xj * xi.inverse());
        let error = m.llog();

        let t_m = translation_s(&m);
        let t_z = translation_s(&z);
        let nm = norm_s(&t_m);
        let nz = norm_s(&t_z);

        // No usable direction (a measurement or estimate without baseline):
        // fall back to the full relative error rather than divide by zero.
        let min_norm = S::from_f64(MIN_TRANSLATION_NORM);
        if nm < min_norm || nz < min_norm {
            return error.as_inner().to_dvector_s();
        }

        let n = t_m / nm;
        let d_z = t_z / nz;
        let magnitude = S::from_f64(MAGNITUDE_WEIGHT) * (nm / nz).ln();
        let dir = project_perp(&d_z, &n) + d_z * magnitude;

        let mut residual = na::DVector::<S>::zeros(6);
        residual.fixed_rows_mut::<3>(0).copy_from(&dir);
        residual
            .fixed_rows_mut::<3>(3)
            .copy_from(&error.as_inner().fixed_rows::<3>(3));
        residual
    }
}

impl AnalyticJacobian<VertexTypes> for CamRelativeScaleFreeSE3EdgeAnalytic {
    fn compute_jacobians_typed(
        &mut self,
        (xi, xj): &(ManifoldW<SE3>, ManifoldW<SE3>),
        _refs: &<VertexTypes as VertexTuple>::RefTuple<'_>,
    ) {
        let z = *self.data();
        let m = z.inverse() * (*xj * xi.inverse());
        let error = m.llog();
        let translation = |pose: &ManifoldW<SE3>| translation_s(pose);
        let degenerate = norm_s(&translation(&m)) < MIN_TRANSLATION_NORM
            || norm_s(&translation(&z)) < MIN_TRANSLATION_NORM;

        // Right perturbation (x <- x * exp(dx)) of m = z^-1 * xj * xi^-1:
        // both perturbations act on the right of m through exp(+-Ad_xi dx).
        let ad_xi = xi.adjoint();
        let ad_xi = ad_xi.as_inner();

        if degenerate {
            let jac = error.right_jacobian_inv().as_inner() * ad_xi;
            let jacobians = self.jacobians_mut();
            jacobians.0 = JacobianW::<SE3>::na_new(-jac);
            jacobians.1 = JacobianW::<SE3>::na_new(jac);
            return;
        }

        let r_m = m.get_rotation().into_inner();
        let t_m = translation(&m);
        let t_z = translation(&z);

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
        let jacobians = self.jacobians_mut();
        jacobians.0 = JacobianW::<SE3>::na_new(-jac);
        jacobians.1 = JacobianW::<SE3>::na_new(jac);
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    use super::*;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
    use crate::lie_types::lie::TangentW;
    use crate::lie_types::matrix::SqMatrixTrait;

    use crate::vertices::vertex::CameraIntrinsics;

    fn camera(pose: ManifoldW<SE3>) -> CamVertex {
        CamVertex::new_with_storage(pose, true, CameraIntrinsics::default())
    }

    fn edge(z: ManifoldW<SE3>) -> CamRelativeScaleFreeSE3EdgeAnalytic {
        CamRelativeScaleFreeSE3EdgeAnalytic::try_new_raw(
            z,
            [0, 1],
            na::SMatrix::<f64, 6, 6>::identity(),
        )
        .unwrap()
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
        let xi_inv = xi
            .as_inner()
            .try_inverse()
            .unwrap_or_else(|| panic!("cam relative scale-free: inverse failed"));
        let z = xj * ManifoldW::<SE3>::na_new(xi_inv);

        let (v0, v1) = (camera(xi), camera(xj));
        let e = edge(z);
        let residual = e.get_residual(&[&v0, &v1]);
        assert!(residual.norm() < 1.0e-9, "not zero at truth: {residual:?}");

        // Scale the translation of the measurement and both poses.
        let (v0, v1) = (
            camera(with_scaled_translation(xi, 7.0)),
            camera(with_scaled_translation(xj, 7.0)),
        );
        let e = edge(with_scaled_translation(z, 7.0));
        let residual = e.get_residual(&[&v0, &v1]);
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
        let xi_inv = xi
            .as_inner()
            .try_inverse()
            .unwrap_or_else(|| panic!("cam relative scale-free: inverse failed"));
        let truth = xj * ManifoldW::<SE3>::na_new(xi_inv);
        let z = truth * SE3::from_xyzrpy(0.2, -0.1, 0.05, 0.01, 0.02, -0.01);

        let (v0, v1) = (camera(xi), camera(xj));
        let mut e = edge(z);
        e.compute_jacobians(&[&v0, &v1]);
        let analytic = [
            e.jacobians().0.as_inner().clone_owned(),
            e.jacobians().1.as_inner().clone_owned(),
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
                    edge(z).get_residual(&[&vp, &v1])
                } else {
                    edge(z).get_residual(&[&v0, &vp])
                };
                let rm = if slot == 0 {
                    edge(z).get_residual(&[&vm, &v1])
                } else {
                    edge(z).get_residual(&[&v0, &vm])
                };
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

    fn truth_pair() -> (ManifoldW<SE3>, ManifoldW<SE3>, ManifoldW<SE3>) {
        let xi = SE3::from_xyzrpy(0.3, -0.2, 0.1, 0.02, -0.01, 0.03);
        let xj = SE3::from_xyzrpy(1.1, 0.4, -0.3, 0.05, 0.02, -0.04);
        let xi_inv = xi
            .as_inner()
            .try_inverse()
            .unwrap_or_else(|| panic!("cam relative scale-free: inverse failed"));
        (xi, xj, xj * ManifoldW::<SE3>::na_new(xi_inv))
    }

    /// When either translation norm is below the threshold the residual is
    /// the full log error and its Jacobian must match finite differences.
    #[test]
    fn degenerate_branch_jacobian_matches_finite_difference() {
        let (xi, xj, _truth) = truth_pair();
        let z = ManifoldW::<SE3>::identity();
        let (v0, v1) = (camera(xi), camera(xj));
        let mut e = edge(z);
        e.compute_jacobians(&[&v0, &v1]);
        let analytic = [
            e.jacobians().0.as_inner().clone_owned(),
            e.jacobians().1.as_inner().clone_owned(),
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
                    edge(z).get_residual(&[&vp, &v1])
                } else {
                    edge(z).get_residual(&[&v0, &vp])
                };
                let rm = if slot == 0 {
                    edge(z).get_residual(&[&vm, &v1])
                } else {
                    edge(z).get_residual(&[&v0, &vm])
                };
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

    /// The dual autodiff twin must agree with the hand-written Jacobians.
    #[test]
    fn autodiff_matches_analytic_jacobians() {
        let (xi, xj, truth) = truth_pair();
        let z = truth * SE3::from_xyzrpy(0.2, -0.1, 0.05, 0.01, 0.02, -0.01);
        let (v0, v1) = (camera(xi), camera(xj));
        let vs: [&dyn crate::vertices::vertex::VertexTrait; 2] = [&v0, &v1];

        let mut analytic = edge(z);
        analytic.compute_jacobians(&vs);
        let mut autodiff = CamRelativeScaleFreeSE3EdgeAutodiff::try_new_raw(
            z,
            [0, 1],
            na::SMatrix::<f64, 6, 6>::identity(),
        )
        .unwrap();
        autodiff.compute_jacobians(&vs);
        assert!((analytic.get_residual(&vs) - autodiff.get_residual(&vs)).norm() < 1e-7);
        for idx in 0..2 {
            let a = analytic.get_jacobian(idx);
            let b = autodiff.get_jacobian(idx);
            assert!(
                (a - b).abs().max() < 1e-4,
                "block {idx}: analytic\n{a}\nvs dual\n{b}"
            );
        }

        // Also exercise the degenerate-branch dual path.
        let z_zero = ManifoldW::<SE3>::identity();
        let mut analytic = edge(z_zero);
        let mut autodiff = CamRelativeScaleFreeSE3EdgeAutodiff::try_new_raw(
            z_zero,
            [0, 1],
            na::SMatrix::<f64, 6, 6>::identity(),
        )
        .unwrap();
        analytic.compute_jacobians(&vs);
        autodiff.compute_jacobians(&vs);
        assert!((analytic.get_residual(&vs) - autodiff.get_residual(&vs)).norm() < 1e-7);
        for idx in 0..2 {
            let a = analytic.get_jacobian(idx);
            let b = autodiff.get_jacobian(idx);
            assert!(
                (a - b).abs().max() < 1e-4,
                "degenerate block {idx}: analytic\n{a}\nvs dual\n{b}"
            );
        }
    }

    /// Just below the degenerate threshold the fallback is selected; just
    /// above it the direction formula is used. Both must stay finite.
    #[test]
    fn translation_norm_boundary_is_finite() {
        let (xi, xj, _truth) = truth_pair();
        let (v0, v1) = (camera(xi), camera(xj));
        let below = MIN_TRANSLATION_NORM * 0.5;
        let z_below = with_translation_norm(below);
        let mut e_below = edge(z_below);
        e_below.compute_jacobians(&[&v0, &v1]);
        assert!(
            e_below
                .get_residual(&[&v0, &v1])
                .iter()
                .all(|x| x.is_finite())
        );
        assert!(
            e_below
                .jacobians()
                .0
                .as_inner()
                .iter()
                .all(|x| x.is_finite())
        );
        assert!(
            e_below
                .jacobians()
                .1
                .as_inner()
                .iter()
                .all(|x| x.is_finite())
        );

        // Construct measurements at and just above the threshold, with a unit
        // estimate, so d_z and n are well-defined. The comparison is strict
        // `<`, so the exact threshold already takes the direction formula.
        for z_above in [
            with_translation_norm(MIN_TRANSLATION_NORM),
            with_translation_norm(MIN_TRANSLATION_NORM * 1.5),
        ] {
            let mut e_above = edge(z_above);
            e_above.compute_jacobians(&[&v0, &v1]);
            let r = e_above.get_residual(&[&v0, &v1]);
            assert!(r.iter().all(|x| x.is_finite()), "residual: {r:?}");
            assert!(
                e_above
                    .jacobians()
                    .0
                    .as_inner()
                    .iter()
                    .all(|x| x.is_finite())
            );
            assert!(
                e_above
                    .jacobians()
                    .1
                    .as_inner()
                    .iter()
                    .all(|x| x.is_finite())
            );
        }
    }

    fn with_translation_norm(norm: f64) -> ManifoldW<SE3> {
        let mut m = ManifoldW::<SE3>::identity().into_inner();
        m[(0, 3)] = norm;
        ManifoldW::<SE3>::na_new(m)
    }
}
