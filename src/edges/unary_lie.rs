#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{
    AnalyticJacobian, AnalyticMarker, BaseEdge, BoxCopyEdge, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{JacobianW, LieFamily, LieScalar, LieTrait, ManifoldW, SqMatrixTrait};
use crate::lie_types::ops_na::ToDVector;
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::LieVertex;

pub type UnaryEdgeMarker = AnalyticMarker;

pub type JTypes<T> = (JacobianW<T>,);
pub type VTypes<T> = (LieVertex<T>,);

/// Represents the constraint a pose in N-space against its global position
pub type UnaryLieEdge<T> =
    BaseEdge<ManifoldW<T>, JacobianW<T>, 1, JTypes<T>, VTypes<T>, UnaryEdgeMarker>;

/// SE3 unary edge constraint
pub type UnarySE3Edge = UnaryLieEdge<SE3>;

/// SE2 unary edge constraint
pub type UnarySE2Edge = UnaryLieEdge<SE2>;

macro_rules! impl_unary_edge {
    ($group:ty) => {
        impl TypedEdge<VTypes<$group>> for UnaryLieEdge<$group> {
            fn eval<S: LieScalar>(
                &self,
                (xi,): &(ManifoldW<<$group as LieFamily>::Of<S>>,),
                _storage: &<VTypes<$group> as VertexTuple>::StorageTuple<'_>,
            ) -> na::DVector<S> {
                let z = ManifoldW::<<$group as LieFamily>::Of<S>>::new(
                    self.data.as_inner().map(S::from_f64),
                );
                (z.inverse() * *xi).llog().as_inner().to_dvector_s()
            }
        }

        impl AnalyticJacobian<VTypes<$group>> for UnaryLieEdge<$group> {
            fn compute_jacobians_typed(
                &mut self,
                (xi,): &(ManifoldW<$group>,),
                _storage: &<VTypes<$group> as VertexTuple>::StorageTuple<'_>,
            ) {
                let e = (self.data.inverse() * *xi).llog();
                self.jacobians.0 = e.right_jacobian_inv();
            }
        }

        impl BoxCopyEdge for UnaryLieEdge<$group> {
            fn clone_as_box_edge(&self) -> Box<dyn crate::edges::edge::EdgeTrait> {
                Box::new(self.clone())
            }
        }
    };
}

impl_unary_edge!(SE3);
impl_unary_edge!(SE2);
