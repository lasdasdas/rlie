#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{BaseEdge, EdgeTrait};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::{ActJacobianCamPointW, ActJacobianCamW, CamInfo, SE3};
use crate::vertices::vertex::{PointLieVertex, VertexTrait};

use crate::lie_types::lie::{PointW, ToDMatrix};
use crate::vertices::vertex::CamVertex;

#[derive(Clone, Copy)]
pub struct PointCamEdgeMarker;

/// Represents the constraint between point projected in a camera
/// and a point in space
pub type PointCam3dEdge = BaseEdge<
    PointW<SE2>,
    CamInfo<SE3>,
    2,
    (ActJacobianCamPointW<SE3>, ActJacobianCamW<SE3>),
    PointCamEdgeMarker,
>;

impl EdgeTrait for PointCam3dEdge {
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v_point = v[0].as_any().downcast_ref::<PointLieVertex<SE3>>().unwrap();
        let v_cam = v[1].as_any().downcast_ref::<CamVertex>().unwrap();

        let p_cam = (v_cam.data * v_point.data).into_inner();

        // point behind camera
        if p_cam.z <= 0.0 {
            return na::DVector::from_element(2, 1e9);
        }

        let inv_z = 1.0 / p_cam.z;
        if p_cam.z < 1e-6 {
            return na::DVector::from_element(2, 1e9);
        }
        let u = (v_cam.intrinsics.fx * p_cam.x).mul_add(inv_z, v_cam.intrinsics.cx);
        let v_img = (v_cam.intrinsics.fy * p_cam.y).mul_add(inv_z, v_cam.intrinsics.cy);

        let prediction = na::Vector2::new(u, v_img);
        (self.data.as_inner() - prediction).to_dv()
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let v_point = v[0].as_any().downcast_ref::<PointLieVertex<SE3>>().unwrap();
        let v_cam = v[1].as_any().downcast_ref::<CamVertex>().unwrap();

        let p_cam = (v_cam.data * v_point.data).into_inner();
        let x = p_cam.x;
        let y = p_cam.y;
        let z = p_cam.z;
        let z2 = z * z;

        let fx = v_cam.intrinsics.fx;
        let fy = v_cam.intrinsics.fy;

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
    }
}
