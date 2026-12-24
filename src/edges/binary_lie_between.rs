#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{
    AnalyticJacobian, AnalyticMarker, BaseEdge, ResidualKind, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{JacobianW, LieFamily, LieScalar, LieTrait, ManifoldW, SqMatrixTrait};
use crate::lie_types::ops_na::ToDVector;
use crate::lie_types::scalar::Dual;
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::LieVertex;

pub type BinaryEdgeMarker = AnalyticMarker;

pub type JTypes<T> = (JacobianW<T>, JacobianW<T>);
pub type VTypes<T> = (LieVertex<T>, LieVertex<T>);

/// Represents Manifold-Manifold binary constraints.
pub type BinaryLieEdgeBetween<T> =
    BaseEdge<ManifoldW<T>, JacobianW<T>, 2, JTypes<T>, VTypes<T>, BinaryEdgeMarker>;

/// SE3-SE3 between edge constraint
pub type BetweenSE3Edge = BinaryLieEdgeBetween<SE3>;

/// SE2-SE2 between edge constraint
pub type BetweenSE2Edge = BinaryLieEdgeBetween<SE2>;

macro_rules! impl_binary_edge {
    ($group:ty) => {
        impl ResidualKind<VTypes<$group>> for AnalyticMarker {}

        impl<M> TypedEdge<VTypes<$group>>
            for BaseEdge<ManifoldW<$group>, JacobianW<$group>, 2, JTypes<$group>, VTypes<$group>, M>
        where
            M: ResidualKind<(LieVertex<$group>, LieVertex<$group>)>,
        {
            fn eval<S: LieScalar>(
                &self,
                (xi, xj): &(
                    ManifoldW<<$group as LieFamily>::Of<S>>,
                    ManifoldW<<$group as LieFamily>::Of<S>>,
                ),
                _storage: &<(LieVertex<$group>, LieVertex<$group>) as VertexTuple>::StorageTuple<
                    '_,
                >,
            ) -> na::DVector<S> {
                let z = ManifoldW::<<$group as LieFamily>::Of<S>>::new(
                    self.data.as_inner().map(S::from_f64),
                );
                (z.inverse() * (xi.inverse() * *xj))
                    .llog()
                    .as_inner()
                    .to_dvector_s()
            }
        }

        impl AnalyticJacobian<VTypes<$group>> for BinaryLieEdgeBetween<$group> {
            fn compute_jacobians_typed(
                &mut self,
                (xi, xj): &(ManifoldW<$group>, ManifoldW<$group>),
                _storage: &<(LieVertex<$group>, LieVertex<$group>) as VertexTuple>::StorageTuple<
                    '_,
                >,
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

        crate::impl_box_copy_edge!(BinaryLieEdgeBetween<$group>);
    };
}

impl_binary_edge!(SE3);
impl_binary_edge!(SE2);

// SE3<Dual> selects the standard Between residual.
impl ResidualKind<VTypes<SE3>> for SE3<Dual> {}
