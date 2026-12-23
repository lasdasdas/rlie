#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{BaseEdge, EdgeTrait};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::{ActJacobianCamPointW, ActJacobianCamW, CamInfo, SE3};
use crate::utils::{VertexCastError, try_downcast_vertex};
use crate::vertices::vertex::{PointLieVertex, VertexTrait};

use crate::lie_types::lie::{PointW, ToDMatrix};
use crate::vertices::vertex::CamVertex;

#[derive(Clone, Copy)]
pub struct PointCamEdgeMarker;

/// Represents the constraint between point projected in a camera
/// and a point in space.
///
/// The factor is inert while the point has no usable depth in the camera frame:
/// residual and jacobian are both zero, so the observation is skipped instead
/// of distorting the solution or the chi2. Use
/// [`PointCam3dEdge::projects_point`] to reject such measurements up front.
pub type PointCam3dEdge = BaseEdge<
    PointW<SE2>,
    CamInfo<SE3>,
    2,
    (ActJacobianCamPointW<SE3>, ActJacobianCamW<SE3>),
    PointCamEdgeMarker,
>;

/// Depth under which the projection is singular.
const MIN_DEPTH: f64 = 1e-6;

impl PointCam3dEdge {
    fn downcast_pair<'a>(
        v: &'a [&'a dyn VertexTrait],
    ) -> Result<(&'a PointLieVertex<SE3>, &'a CamVertex), VertexCastError> {
        Ok((
            try_downcast_vertex::<PointLieVertex<SE3>>(v[0].as_any())?,
            try_downcast_vertex::<CamVertex>(v[1].as_any())?,
        ))
    }

    /// True when the point has a usable depth.
    fn is_projectable(v_point: &PointLieVertex<SE3>, v_cam: &CamVertex) -> bool {
        let p_cam = (v_cam.data * v_point.data).into_inner();
        p_cam.z > MIN_DEPTH
    }

    /// True when this edge currently constrains anything.
    pub fn projects_point(&self, v: &[&dyn VertexTrait]) -> bool {
        Self::downcast_pair(v).is_ok_and(|(v_point, v_cam)| Self::is_projectable(v_point, v_cam))
    }
}

impl EdgeTrait for PointCam3dEdge {
    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        match idx {
            0 => Some(std::any::TypeId::of::<PointLieVertex<SE3>>()),
            1 => Some(std::any::TypeId::of::<CamVertex>()),
            _ => None,
        }
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.try_get_residual(v).unwrap_or_else(|e| panic!("{}", e))
    }

    fn try_get_residual(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<na::DVector<f64>, VertexCastError> {
        let (v_point, v_cam) = Self::downcast_pair(v)?;

        if !Self::is_projectable(v_point, v_cam) {
            return Ok(na::DVector::zeros(2));
        }

        let p_cam = (v_cam.data * v_point.data).into_inner();
        let inv_z = 1.0 / p_cam.z;
        let u = (v_cam.storage.fx * p_cam.x).mul_add(inv_z, v_cam.storage.cx);
        let v_img = (v_cam.storage.fy * p_cam.y).mul_add(inv_z, v_cam.storage.cy);

        let prediction = na::Vector2::new(u, v_img);
        Ok((self.data.as_inner() - prediction).to_dv())
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        self.try_compute_jacobians(v)
            .unwrap_or_else(|e| panic!("{}", e));
    }

    fn try_compute_jacobians(&mut self, v: &[&dyn VertexTrait]) -> Result<(), VertexCastError> {
        let (v_point, v_cam) = Self::downcast_pair(v)?;

        if !Self::is_projectable(v_point, v_cam) {
            // Nothing to constrain: a zero residual has a zero derivative.
            self.jacobians.0.inner = na::Matrix2x3::zeros();
            self.jacobians.1.inner = na::Matrix2x6::zeros();
            self.inert = true;
            return Ok(());
        }
        self.inert = false;

        let p_cam = (v_cam.data * v_point.data).into_inner();
        let x = p_cam.x;
        let y = p_cam.y;
        let z = p_cam.z;
        let z2 = z * z;

        let fx = v_cam.storage.fx;
        let fy = v_cam.storage.fy;

        let mut j_proj_pcam = na::Matrix2x3::zeros();
        j_proj_pcam[(0, 0)] = fx / z;
        j_proj_pcam[(0, 2)] = -fx * x / z2;
        j_proj_pcam[(1, 1)] = fy / z;
        j_proj_pcam[(1, 2)] = -fy * y / z2;

        let j_pcam_wrt_se3 = v_cam
            .data
            .point_jacobian_wrt_manifold(&v_point.data)
            .into_inner();

        self.jacobians.1.inner = -(j_proj_pcam * j_pcam_wrt_se3);

        let r = v_cam.data.get_rotation();
        self.jacobians.0.inner = -(j_proj_pcam * r.into_inner());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::Iter;
    use crate::solvers::graph::Graph;
    use crate::solvers::solver_traits::FactorGraph;
    use crate::vertices::vertex::CameraIntrinsics;

    fn setup() -> (Graph, usize, usize) {
        let mut graph = Graph::default();
        let cam = graph.add_vertex(CamVertex::new_with_storage(
            SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            true,
            CameraIntrinsics::default(),
        ));
        let point = graph.add_vertex(PointLieVertex::<SE3>::new(
            PointW::<SE3>::from_iterator(&[1.0, 2.0, 3.0]),
            true,
        ));
        (graph, cam, point)
    }

    fn edge(point: usize, cam: usize) -> PointCam3dEdge {
        PointCam3dEdge::new(
            PointW::<SE2>::from_iterator(&[100.0, 200.0]),
            [point, cam],
            CamInfo::<SE3>::na_new(na::Matrix2::identity()),
        )
    }

    #[test]
    fn correct_vertex_order_is_accepted() {
        let (mut graph, cam, point) = setup();
        graph.add_edge(edge(point, cam));
    }

    #[test]
    #[should_panic(expected = "is not the expected type")]
    fn swapped_vertex_order_is_rejected() {
        let (mut graph, cam, point) = setup();
        graph.add_edge(edge(cam, point));
    }
}
