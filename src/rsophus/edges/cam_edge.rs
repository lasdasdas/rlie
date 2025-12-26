#![allow(dead_code)]
#![allow(non_snake_case)]

use std::any::type_name;
extern crate nalgebra;
use nalgebra as na;

use crate::lie_types::se3::SE3;
use crate::rsophus::edges::edge::{BaseEdge, EdgeTrait};
use crate::rsophus::vertices::vertex::{LieVertex, PointLieVertex, VertexTrait};

use crate::rsophus::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, LieTrait, PointW, SqMatrixTrait, ToDMatrix,
};
use crate::vertices::vertex::CamVertex;

#[derive(Clone, Copy)]
pub struct PointCamEdgeMarker;

pub type PointCam3d = BaseEdge<
    PointW<SE3>,
    ActJacobianPointW<SE3>,
    2,
    (ActJacobianManifoldW<SE3>, ActJacobianPointW<SE3>),
    PointCamEdgeMarker,
>;

impl EdgeTrait for PointCam3d {
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v_cam = v[0].as_any().downcast_ref::<CamVertex>().unwrap();
        let v_point = v[1].as_any().downcast_ref::<PointLieVertex<SE3>>().unwrap();

        let p_cam = (v_cam.data * v_point.data).into_inner();

        // point behind camera
        if p_cam.z <= 0.0 {
            return na::DVector::from_element(2, f64::MAX);
        }

        let inv_z = 1.0 / p_cam.z;
        let u = v_cam.intrinsics.fx * p_cam.x * inv_z + v_cam.intrinsics.cx;
        let v_img = v_cam.intrinsics.fy * p_cam.y * inv_z + v_cam.intrinsics.cy;

        let prediction = na::Vector2::new(u, v_img);
        unimplemented!();
        // (self.data - prediction).into()
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let v_cam = v[0].as_any().downcast_ref::<CamVertex>().unwrap();
        let v_point = v[1].as_any().downcast_ref::<PointLieVertex<SE3>>().unwrap();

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

        let j_pcam_wrt_se3 = v_cam.data.point_jacobian_wrt_manifold(&v_point.data);
        unimplemented!();

        // self.jacobians.0 = -(j_proj_pcam * j_pcam_wrt_se3.0);
        //
        // // p_cam = R * p_world + t -> d_pcam / d_pworld = R
        // let r = v_cam.data.0.rotation().to_rotation_matrix();
        // self.jacobians.1 = -(j_proj_pcam * r.matrix());
    }
}
