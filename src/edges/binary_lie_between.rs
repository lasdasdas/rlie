#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{Analytic, AnalyticJacobian, BaseEdge, TypedEdge, VertexTuple};
use crate::lie_types::lie::{JacobianW, LieScalar, LieTrait, ManifoldOf, ManifoldW, SqMatrixTrait};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::LieVertex;

#[derive(Clone, Copy, Debug, Default)]
pub struct BetweenKind;
pub type BinaryEdgeMarker = Analytic<BetweenKind>;

pub type JTypes<T> = (JacobianW<T>, JacobianW<T>);
pub type VTypes<T> = (LieVertex<T>, LieVertex<T>);

/// Represents Manifold-Manifold binary constraints.
pub type BinaryLieEdgeBetween<T> =
    BaseEdge<ManifoldW<T>, JacobianW<T>, 2, JTypes<T>, VTypes<T>, BinaryEdgeMarker>;

/// SE3-SE3 between edge constraint
pub type BetweenSE3Edge = BinaryLieEdgeBetween<SE3>;

/// SE2-SE2 between edge constraint
pub type BetweenSE2Edge = BinaryLieEdgeBetween<SE2>;

impl<T, M> TypedEdge<VTypes<T>> for BaseEdge<ManifoldW<T>, JacobianW<T>, 2, JTypes<T>, VTypes<T>, M>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
    M: crate::edges::edge::JacobianMode<Kind = BetweenKind>,
{
    fn eval<S: LieScalar>(
        &self,
        (xi, xj): &(ManifoldOf<T, S>, ManifoldOf<T, S>),
        _storage: &<VTypes<T> as VertexTuple>::StorageTuple<'_>,
    ) -> na::DVector<S> {
        let z = self.data.map_scalar(S::from_f64);
        (z.inverse() * (xi.inverse() * *xj)).llog().to_opt_dvector()
    }
}

impl<T> AnalyticJacobian<VTypes<T>> for BinaryLieEdgeBetween<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    fn compute_jacobians_typed(
        &mut self,
        (xi, xj): &(ManifoldW<T>, ManifoldW<T>),
        _storage: &<VTypes<T> as VertexTuple>::StorageTuple<'_>,
    ) {
        let z = self.data;
        let z_inv = z.inverse();

        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xi^-1 * xj).
        let m = z_inv * (xi.inverse() * *xj);
        let err = m.llog();
        let jl_inv = err.left_jacobian_inv();
        self.jacobians.0 = -(jl_inv * z_inv.adjoint());
        self.jacobians.1 = jl_inv * m.adjoint();
    }
}
