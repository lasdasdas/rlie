#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
use std::any::type_name;

extern crate nalgebra;
use nalgebra as na;

use crate::lie_types::lie::{JacobianW, LieTrait, ManifoldW, SqMatrixTrait, ToDMatrix};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;

use crate::edges::edge::{BaseEdge, EdgeTrait};
use crate::vertices::vertex::{LieVertex, VertexTrait};

#[derive(Clone, Copy)]
pub struct UnaryEdgeMarker;

/// Represents the constraint a pose in N-space against its global position
pub type UnaryLieEdge<T> =
    BaseEdge<ManifoldW<T>, JacobianW<T>, 1, (JacobianW<T>,), UnaryEdgeMarker>;

/// SE3 edge constraint
pub type EdgeSE3Unary = UnaryLieEdge<SE3>;

/// SE2 edge constraint
pub type EdgeSE2Unary = UnaryLieEdge<SE2>;

impl<LieType: LieTrait> EdgeTrait for UnaryLieEdge<LieType> {
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let e = (self.data.inverse() * v1.data).llog();

        e.to_dv()
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let z = self.data;
        let xi = v1.data;

        let e = (z.inverse() * xi).llog();
        let jr_inv = e.right_jacobian_inv();

        self.jacobians.0 = jr_inv;
    }
}
