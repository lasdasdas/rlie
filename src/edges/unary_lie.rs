#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{Analytic, AnalyticJacobian, BaseEdge, TypedEdge, VertexTuple};
use crate::lie_types::lie::{JacobianW, LieScalar, LieTrait, ManifoldOf, ManifoldW, SqMatrixTrait};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::LieVertex;

#[derive(Clone, Copy, Debug, Default)]
pub struct UnaryKind;
pub type UnaryEdgeMarker = Analytic<UnaryKind>;

pub type JTypes<T> = (JacobianW<T>,);
pub type VTypes<T> = (LieVertex<T>,);

/// Represents the constraint a pose in N-space against its global position
pub type UnaryLieEdge<T> =
    BaseEdge<ManifoldW<T>, JacobianW<T>, 1, JTypes<T>, VTypes<T>, UnaryEdgeMarker>;

/// SE3 unary edge constraint
pub type UnarySE3Edge = UnaryLieEdge<SE3>;

/// SE2 unary edge constraint
pub type UnarySE2Edge = UnaryLieEdge<SE2>;

impl<T> TypedEdge<VTypes<T>> for UnaryLieEdge<T>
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

impl<T> AnalyticJacobian<VTypes<T>> for UnaryLieEdge<T>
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
