#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
use std::any::type_name;

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{BaseEdge, EdgeTrait};
use crate::vertices::vertex::{LieVertex, VertexTrait};

use crate::lie_types::lie::{JacobianW, LieTrait, ManifoldW, SqMatrixTrait, ToDMatrix};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;

#[derive(Clone, Copy)]
pub struct BinaryEdgeMarker;

/// Represents Manifold-Manifold binary constraints.
pub type BinaryLieEdgeBetween<T> =
    BaseEdge<ManifoldW<T>, JacobianW<T>, 2, (JacobianW<T>, JacobianW<T>), BinaryEdgeMarker>;

/// SE3-SE3 edge constraint
pub type EdgeSE3SE3 = BinaryLieEdgeBetween<SE3>;

/// SE2-SE2 edge constraint
pub type EdgeSE2SE2 = BinaryLieEdgeBetween<SE2>;

// Blanket implementation for all Edges 'alla' BetweenJacobian on using manifolds as their internal
// representation
impl<LieType: LieTrait> EdgeTrait for BinaryLieEdgeBetween<LieType> {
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

        let v2 = v[1]
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let e = (self.data.inverse() * (v1.data.inverse() * v2.data)).llog();
        e.to_dv()
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        // println!("compute jacobians called");
        let v1 = v[0]
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let v2 = v[1]
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let z = self.data;
        let z_inv = z.inverse();
        let xi = v1.data;
        let xj = v2.data;

        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xi^-1 * xj).
        let err = (z_inv * (xi.inverse() * xj)).llog();
        self.jacobians.0 = -(err.left_jacobian_inv() * z_inv.adjoint());
        self.jacobians.1 = err.right_jacobian_inv();
    }
}
