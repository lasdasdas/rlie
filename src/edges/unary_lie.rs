#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use nalgebra as na;

use crate::edges::edge::{Analytic, AnalyticJacobian, BaseEdge, TypedEdge, VertexTuple};
use crate::lie_types::lie::{JacobianW, LieScalar, LieTrait, ManifoldOf, ManifoldW, SqMatrixTrait};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::LieVertex;

#[derive(Clone, Copy, Debug, Default)]
pub struct UnaryKind;

/// Tangent-residual info matrix (`OSIZE x OSIZE`).
pub type InfoMat<T> = <T as LieTrait>::JacobianT;
pub type JTypes<T> = (JacobianW<T>,);
pub type VTypes<T> = (LieVertex<T>,);

/// Represents the constraint a pose in N-space against its global position
pub type UnaryEdgeAnalytic<T> =
    BaseEdge<ManifoldW<T>, JacobianW<T>, 1, JTypes<T>, VTypes<T>, Analytic, UnaryKind>;

/// SE3 unary edge constraint
pub type UnarySE3EdgeAnalytic = UnaryEdgeAnalytic<SE3>;

/// SE2 unary edge constraint
pub type UnarySE2EdgeAnalytic = UnaryEdgeAnalytic<SE2>;

impl<T> TypedEdge<VTypes<T>> for UnaryEdgeAnalytic<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    fn eval<S: LieScalar>(
        &self,
        (xi,): &(ManifoldOf<T, S>,),
        _storage: &<VTypes<T> as VertexTuple>::StorageTuple<'_>,
    ) -> na::DVector<S> {
        let z = self.data.map_scalar(S::from_f64);
        (z.inverse() * *xi).llog().to_opt_dvector()
    }
}

impl<T> AnalyticJacobian<VTypes<T>> for UnaryEdgeAnalytic<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    fn compute_jacobians_typed(
        &mut self,
        (xi,): &(ManifoldW<T>,),
        _storage: &<VTypes<T> as VertexTuple>::StorageTuple<'_>,
    ) {
        let e = (self.data.inverse() * *xi).llog();
        self.jacobians.0 = e.right_jacobian_inv();
    }
}
