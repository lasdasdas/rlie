#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{BaseEdge, ComputeJacobianTrait, EdgeEvaluateTrait};
use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, LieTrait, PointW, SqMatrixTrait, ToDMatrix,
};
use crate::utils::try_downcast_vertex;
use crate::vertices::vertex::{LieVertex, PointLieVertex, VertexTrait};

#[derive(Clone, Copy)]
pub struct PointLieEdgeMarker;

/// Represents the constraint of a pose in N-space and
/// and a point in N-space
pub type PointLieEdge<T> = BaseEdge<
    PointW<T>,
    ActJacobianPointW<T>,
    2,
    (ActJacobianManifoldW<T>, ActJacobianPointW<T>),
    PointLieEdgeMarker,
>;

impl<LieType> EdgeEvaluateTrait for PointLieEdge<LieType>
where
    LieType: LieTrait + 'static,
    LieType: LieTrait + 'static,
{
    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        match idx {
            0 => Some(std::any::TypeId::of::<LieVertex<LieType>>()),
            1 => Some(std::any::TypeId::of::<PointLieVertex<LieType>>()),
            _ => None,
        }
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = try_downcast_vertex::<LieVertex<LieType>>(v[0].as_any())
            .unwrap_or_else(|e| panic!("{}", e));
        let v2 = try_downcast_vertex::<PointLieVertex<LieType>>(v[1].as_any())
            .unwrap_or_else(|e| panic!("{}", e));

        let prediction = v1.data * self.data;
        let error = (v2.data - prediction).to_dv();
        assert_eq!(error.len(), LieType::PTOSIZE);
        error
    }
}

impl<LieType> ComputeJacobianTrait for PointLieEdge<LieType>
where
    LieType: LieTrait + 'static,
    LieType: LieTrait + 'static,
{
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let v1 = try_downcast_vertex::<LieVertex<LieType>>(v[0].as_any())
            .unwrap_or_else(|e| panic!("{}", e));

        let j1 = -v1.data.point_jacobian_wrt_manifold(&self.data);
        let j2 = LieType::ActJacobianPointT::identity();

        self.jacobians.0 = j1;
        self.jacobians.1 = j2.into();
    }
}

impl<LieType> crate::edges::edge::BoxCopyEdge for PointLieEdge<LieType>
where
    LieType: LieTrait + 'static,
{
    fn clone_as_box_edge(&self) -> Box<dyn crate::edges::edge::EdgeTrait> {
        Box::new(self.clone())
    }
}
