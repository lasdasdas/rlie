use nalgebra as na;

use crate::edges::edge::{
    Analytic, AnalyticJacobian, Autodiff, EdgeOf, JacobianMode, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{
    JacobianW, LieScalar, LieTrait, ManifoldOf, ManifoldW, RealLift, RealPart,
};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::LieVertex;

#[derive(Clone, Copy, Debug, Default)]
pub struct BetweenKind;

/// Tangent-residual info matrix (`OSIZE x OSIZE`).
pub type InfoMat<T> = <T as LieTrait>::JacobianT;
pub type JacobianTypes<T> = (JacobianW<T>, JacobianW<T>);
pub type VertexTypes<T> = (LieVertex<T>, LieVertex<T>);

/// Represents Manifold-Manifold binary constraints.
pub type BetweenEdge<T, Mode> =
    EdgeOf<ManifoldW<T>, InfoMat<T>, 2, JacobianTypes<T>, VertexTypes<T>, Mode, BetweenKind>;

/// Analytic variant of [`BetweenEdge`].
pub type BetweenEdgeAnalytic<T> = BetweenEdge<T, Analytic>;

/// Autodiff variant of [`BetweenEdge`].
pub type BetweenEdgeAutodiff<T> = BetweenEdge<T, Autodiff>;

/// SE3-SE3 between edge constraint
pub type BetweenSE3EdgeAnalytic = BetweenEdge<SE3, Analytic>;

/// SE3-SE3 between edge constraint (autodiff Jacobians).
pub type BetweenSE3EdgeAutodiff = BetweenEdge<SE3, Autodiff>;

/// SE2-SE2 between edge constraint
pub type BetweenSE2EdgeAnalytic = BetweenEdge<SE2, Analytic>;

/// SE2-SE2 between edge constraint (autodiff Jacobians).
pub type BetweenSE2EdgeAutodiff = BetweenEdge<SE2, Autodiff>;

impl<T, Mode> TypedEdge<VertexTypes<T>> for BetweenEdge<T, Mode>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
    T::ActJacobianManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianPointT: crate::lie_types::matrix::ToDMatrix,
    T::AlgebraT: crate::lie_types::matrix::ToDMatrix,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix,
    T::ManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::PointT: crate::lie_types::matrix::ToDMatrix,
    T::TangentT: crate::lie_types::matrix::ToDMatrix,
    Mode: JacobianMode,
{
    fn eval<S: LieScalar + RealLift + RealPart>(
        &self,
        (xi, xj): &(ManifoldOf<T, S>, ManifoldOf<T, S>),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) -> na::DVector<S> {
        let z_inv = self
            .measurement_cache_get_or_init(|| self.data().inverse())
            .map_scalar(S::from_f64);
        (z_inv * (xi.inverse() * *xj)).llog().to_opt_dvector()
    }

    fn eval_into<S: LieScalar + RealLift + RealPart>(
        &self,
        out: &mut na::DVector<S>,
        (xi, xj): &(ManifoldOf<T, S>, ManifoldOf<T, S>),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) {
        let z_inv = self
            .measurement_cache_get_or_init(|| self.data().inverse())
            .map_scalar(S::from_f64);
        let r = (z_inv * (xi.inverse() * *xj)).llog().to_opt_dvector();
        if out.len() == r.len() {
            out.copy_from(&r);
        } else {
            *out = r;
        }
    }
}

impl<T> AnalyticJacobian<VertexTypes<T>> for BetweenEdgeAnalytic<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
    T::ActJacobianManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianPointT: crate::lie_types::matrix::ToDMatrix,
    T::AlgebraT: crate::lie_types::matrix::ToDMatrix,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix,
    T::ManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::PointT: crate::lie_types::matrix::ToDMatrix,
    T::TangentT: crate::lie_types::matrix::ToDMatrix,
{
    fn compute_jacobians_typed(
        &mut self,
        (xi, xj): &(ManifoldW<T>, ManifoldW<T>),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) {
        let z_inv = *self.measurement_cache_get_or_init(|| self.data().inverse());

        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xi^-1 * xj).
        let m = z_inv * (xi.inverse() * *xj);
        let err = m.llog();
        let jl_inv = err.left_jacobian_inv();
        let jacobians = self.jacobians_mut();
        jacobians.0 = -(jl_inv * z_inv.adjoint());
        jacobians.1 = jl_inv * m.adjoint();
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
    use crate::edges::edge::ComputeJacobianTrait;
    use crate::vertices::vertex::LieVertex;
    use nalgebra as na;

    fn check(z: ManifoldW<SE3>, xi: ManifoldW<SE3>, xj: ManifoldW<SE3>) {
        let information = na::Matrix6::<f64>::identity();
        let v0 = LieVertex::<SE3>::new(xi, true);
        let v1 = LieVertex::<SE3>::new(xj, true);

        let mut analytic = BetweenSE3EdgeAnalytic::try_new_raw(z, [0, 1], information).unwrap();
        analytic.compute_jacobians(&[&v0, &v1]);

        let mut autodiff = BetweenSE3EdgeAutodiff::try_new_raw(z, [0, 1], information).unwrap();
        autodiff.compute_jacobians(&[&v0, &v1]);

        for i in 0..6 {
            for j in 0..6 {
                let a = analytic.jacobians().0.as_inner()[(i, j)];
                let b = autodiff.jacobians().0.as_inner()[(i, j)];
                assert!((a - b).abs() < 1.0e-6, "vertex 0 [{i},{j}]: {a} vs {b}");

                let a = analytic.jacobians().1.as_inner()[(i, j)];
                let b = autodiff.jacobians().1.as_inner()[(i, j)];
                assert!((a - b).abs() < 1.0e-6, "vertex 1 [{i},{j}]: {a} vs {b}");
            }
        }
    }

    #[test]
    fn autodiff_matches_analytic_jacobians() {
        check(
            SE3::from_xyzrpy(0.1, -0.2, 0.3, 0.02, 0.01, -0.03),
            SE3::from_xyzrpy(0.5, 0.1, -0.2, 0.03, -0.02, 0.05),
            SE3::from_xyzrpy(0.2, -0.1, 0.4, -0.01, 0.04, 0.02),
        );
    }

    #[test]
    fn autodiff_matches_analytic_jacobians_at_identity() {
        let identity = SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        check(identity, identity, identity);
    }

    #[test]
    fn autodiff_matches_analytic_jacobians_with_rotation_only() {
        check(
            SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.1, -0.2, 0.3),
            SE3::from_xyzrpy(0.3, -0.1, 0.2, 0.05, 0.02, -0.01),
            SE3::from_xyzrpy(-0.2, 0.4, 0.1, -0.03, 0.01, 0.06),
        );
    }
}
