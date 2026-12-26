#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use nalgebra as na;

use crate::edges::edge::{
    Analytic, AnalyticJacobian, BaseEdge, JacobianMode, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{JacobianW, LieScalar, LieTrait, ManifoldOf, ManifoldW};
use crate::lie_types::matrix::SqMatrixTrait;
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
pub type BetweenEdgeAnalytic<T> =
    BaseEdge<ManifoldW<T>, InfoMat<T>, 2, JacobianTypes<T>, VertexTypes<T>, Analytic, BetweenKind>;

/// SE3-SE3 between edge constraint
pub type BetweenSE3EdgeAnalytic = BetweenEdgeAnalytic<SE3>;

/// SE2-SE2 between edge constraint
pub type BetweenSE2EdgeAnalytic = BetweenEdgeAnalytic<SE2>;

impl<T, Mode> TypedEdge<VertexTypes<T>>
    for BaseEdge<ManifoldW<T>, InfoMat<T>, 2, JacobianTypes<T>, VertexTypes<T>, Mode, BetweenKind>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
    Mode: JacobianMode,
{
    fn eval<S: LieScalar>(
        &self,
        (xi, xj): &(ManifoldOf<T, S>, ManifoldOf<T, S>),
        _storage: &<VertexTypes<T> as VertexTuple>::StorageTuple<'_>,
    ) -> na::DVector<S> {
        let z = (*self.data()).map_scalar(S::from_f64);
        (z.inverse() * (xi.inverse() * *xj)).llog().to_opt_dvector()
    }
}

impl<T> AnalyticJacobian<VertexTypes<T>> for BetweenEdgeAnalytic<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    fn compute_jacobians_typed(
        &mut self,
        (xi, xj): &(ManifoldW<T>, ManifoldW<T>),
        _storage: &<VertexTypes<T> as VertexTuple>::StorageTuple<'_>,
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
