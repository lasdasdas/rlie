use nalgebra as na;

use crate::edges::edge::{
    Analytic, AnalyticJacobian, Autodiff, BaseEdge, JacobianMode, TypedEdge, VertexTuple,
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
pub type BetweenEdgeAnalytic<T> = BaseEdge<
    ManifoldW<T>,
    InfoMat<T>,
    2,
    JacobianTypes<T>,
    VertexTypes<T>,
    (Analytic, BetweenKind),
>;

/// SE3-SE3 between edge constraint
pub type BetweenSE3EdgeAnalytic = BetweenEdgeAnalytic<SE3>;

/// SE2-SE2 between edge constraint
pub type BetweenSE2EdgeAnalytic = BetweenEdgeAnalytic<SE2>;

/// SE3-SE3 between edge constraint (autodiff Jacobians).
pub type BetweenSE3EdgeAutodiff = BaseEdge<
    ManifoldW<SE3>,
    InfoMat<SE3>,
    2,
    JacobianTypes<SE3>,
    VertexTypes<SE3>,
    (Autodiff, BetweenKind),
>;

/// SE2-SE2 between edge constraint (autodiff Jacobians).
pub type BetweenSE2EdgeAutodiff = BaseEdge<
    ManifoldW<SE2>,
    InfoMat<SE2>,
    2,
    JacobianTypes<SE2>,
    VertexTypes<SE2>,
    (Autodiff, BetweenKind),
>;

impl<T, Mode> TypedEdge<VertexTypes<T>>
    for BaseEdge<ManifoldW<T>, InfoMat<T>, 2, JacobianTypes<T>, VertexTypes<T>, (Mode, BetweenKind)>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
    T::ActJacobianManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianPointT: crate::lie_types::matrix::ToDMatrix,
    T::AlgebraT: crate::lie_types::matrix::ToDMatrix,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix,
    T::ManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::PointT: crate::lie_types::matrix::ToDMatrix,
    T::TangentT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianPointT: crate::lie_types::matrix::ToDMatrix,
    T::AlgebraT: crate::lie_types::matrix::ToDMatrix,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix,
    T::ManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::PointT: crate::lie_types::matrix::ToDMatrix,
    T::TangentT: crate::lie_types::matrix::ToDMatrix,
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
        let z = (*self.data()).map_scalar(S::from_f64);
        (z.inverse() * (xi.inverse() * *xj)).llog().to_opt_dvector()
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
        let z = *self.data();
        let z_inv = z.inverse();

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
