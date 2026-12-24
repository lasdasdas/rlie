#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{BaseEdge, ComputeJacobianTrait, EdgeEvaluateTrait};
use crate::utils::{VertexCastError, try_downcast_vertex};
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
impl<LieType> EdgeEvaluateTrait for BinaryLieEdgeBetween<LieType>
where
    LieType: LieTrait + 'static,
    LieType: LieTrait + 'static,
{
    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        (idx < 2).then(|| std::any::TypeId::of::<LieVertex<LieType>>())
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let (v1, v2) = Self::vertices(v).unwrap_or_else(|e| panic!("{}", e));
        let e = (self.data.inverse() * (v1.data.inverse() * v2.data)).llog();
        e.to_dv()
    }
}

impl<LieType> ComputeJacobianTrait for BinaryLieEdgeBetween<LieType>
where
    LieType: LieTrait + 'static,
    LieType: LieTrait + 'static,
{
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let (v1, v2) = Self::vertices(v).unwrap_or_else(|e| panic!("{}", e));

        let z = self.data;
        let z_inv = z.inverse();
        let xi = v1.data;
        let xj = v2.data;

        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xi^-1 * xj).
        let m = z_inv * (xi.inverse() * xj);
        let err = m.llog();
        let jl_inv = err.left_jacobian_inv();
        self.jacobians.0 = -(jl_inv * z_inv.adjoint());
        self.jacobians.1 = jl_inv * m.adjoint();
    }
}

impl<LieType: LieTrait> BinaryLieEdgeBetween<LieType> {
    fn vertices<'a>(
        v: &'a [&'a dyn VertexTrait],
    ) -> Result<(&'a LieVertex<LieType>, &'a LieVertex<LieType>), VertexCastError> {
        Ok((
            try_downcast_vertex::<LieVertex<LieType>>(v[0].as_any())?,
            try_downcast_vertex::<LieVertex<LieType>>(v[1].as_any())?,
        ))
    }
}

impl<LieType> crate::edges::edge::BoxCopyEdge for BinaryLieEdgeBetween<LieType>
where
    LieType: LieTrait + 'static,
{
    fn clone_as_box_edge(&self) -> Box<dyn crate::edges::edge::EdgeTrait> {
        Box::new(self.clone())
    }
}
