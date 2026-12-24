#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::lie_types::lie::{JacobianW, LieTrait, ManifoldW, SqMatrixTrait, ToDMatrix};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;

use crate::edges::edge::{BaseEdge, ComputeJacobianTrait, EdgeEvaluateTrait};
use crate::utils::try_downcast_vertex;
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

impl<LieType> EdgeEvaluateTrait for UnaryLieEdge<LieType>
where
    LieType: LieTrait + 'static,
    LieType: LieTrait + 'static,
{
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = try_downcast_vertex::<LieVertex<LieType>>(v[0].as_any())
            .unwrap_or_else(|e| panic!("{}", e));
        let e = (self.data.inverse() * v1.data).llog();
        e.to_dv()
    }
}

impl<LieType> ComputeJacobianTrait for UnaryLieEdge<LieType>
where
    LieType: LieTrait + 'static,
    LieType: LieTrait + 'static,
{
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let v1 = try_downcast_vertex::<LieVertex<LieType>>(v[0].as_any())
            .unwrap_or_else(|e| panic!("{}", e));

        let z = self.data;
        let xi = v1.data;

        let e = (z.inverse() * xi).llog();
        let jr_inv = e.right_jacobian_inv();

        self.jacobians.0 = jr_inv;
    }
}

impl<LieType> crate::edges::edge::BoxCopyEdge for UnaryLieEdge<LieType>
where
    LieType: LieTrait + 'static,
{
    fn clone_as_box_edge(&self) -> Box<dyn crate::edges::edge::EdgeTrait> {
        Box::new(self.clone())
    }
}
