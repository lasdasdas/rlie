#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
use nalgebra as na;

use crate::edges::edge::{
    Analytic, AnalyticJacobian, Autodiff, BaseEdge, JacobianMode, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{LieScalar, PointW};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::na::types::OMatrixf;
use crate::vertices::vertex::{CamVertex, PointLieVertex};

pub type ActJacobianCamW = OMatrixf<f64, 2, 6>;
pub type ActJacobianCamPointW = OMatrixf<f64, 2, 3>;
pub type CamInfo = OMatrixf<f64, 2, 2>;

#[derive(Clone, Copy, Debug, Default)]
pub struct PointCamKind;

pub type JacobianTypes = (ActJacobianCamPointW, ActJacobianCamW);
pub type VertexTypes = (PointLieVertex<SE3>, CamVertex);

/// Represents the constraint between point projected in a camera
/// and a point in space.
///
/// The factor is skipped while the point has no usable depth in the camera frame:
/// residual and jacobian are set to zero, so the observation does not move the solve. Use
/// [`PointCam3dEdgeAnalytic::projects_point`] to reject such measurements up front.
pub type PointCam3dEdgeAnalytic =
    BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, Analytic, PointCamKind>;

/// Depth under which the projection is singular.
const MIN_DEPTH: f64 = 1e-6;

fn depth_is_valid(z: f64) -> bool {
    z > MIN_DEPTH
}

fn point_in_camera<S: LieScalar>(
    cam: &crate::lie_types::lie::ManifoldW<SE3<S>>,
    point: &PointW<SE3<S>>,
) -> na::Vector3<S> {
    (*cam * *point).into_inner()
}

impl PointCam3dEdgeAnalytic {
    /// True when this edge currently constrains anything.
    pub fn projects_point(cam: &CamVertex, point: &PointLieVertex<SE3>) -> bool {
        depth_is_valid(point_in_camera(&cam.data, &point.data).z)
    }
}

impl<Mode> TypedEdge<VertexTypes>
    for BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, Mode, PointCamKind>
where
    Mode: JacobianMode,
{
    fn eval<S: LieScalar>(
        &self,
        (point, cam): &(PointW<SE3<S>>, crate::lie_types::lie::ManifoldW<SE3<S>>),
        storage: &<VertexTypes as VertexTuple>::StorageTuple<'_>,
    ) -> na::DVector<S> {
        let p_cam = point_in_camera(cam, point);
        if !depth_is_valid(p_cam.z.to_f64()) {
            return na::DVector::zeros(2);
        }

        // Storage stays f64: intrinsics are constants lifted at the point of use.
        let (_point_storage, intrinsics) = *storage;
        let inv_z = S::one() / p_cam.z;
        let u = S::from_f64(intrinsics.fx) * p_cam.x * inv_z + S::from_f64(intrinsics.cx);
        let v_img = S::from_f64(intrinsics.fy) * p_cam.y * inv_z + S::from_f64(intrinsics.cy);

        let meas = self.data.map_scalar(S::from_f64).into_inner();
        na::DVector::from_vec(vec![meas[0] - u, meas[1] - v_img])
    }
}

impl AnalyticJacobian<VertexTypes> for PointCam3dEdgeAnalytic {
    fn compute_jacobians_typed(
        &mut self,
        (point, cam): &(PointW<SE3>, crate::lie_types::lie::ManifoldW<SE3>),
        storage: &<VertexTypes as VertexTuple>::StorageTuple<'_>,
    ) {
        let p_cam = point_in_camera(cam, point);
        if !depth_is_valid(p_cam.z) {
            // Nothing to constrain: zero residual and zero jacobians.
            self.jacobians.0 = na::Matrix2x3::zeros();
            self.jacobians.1 = na::Matrix2x6::zeros();
            return;
        }

        let x = p_cam.x;
        let y = p_cam.y;
        let z = p_cam.z;
        let z2 = z * z;

        let (_point_storage, intrinsics) = *storage;
        let fx = intrinsics.fx;
        let fy = intrinsics.fy;

        let mut j_proj_pcam = na::Matrix2x3::zeros();
        j_proj_pcam[(0, 0)] = fx / z;
        j_proj_pcam[(0, 2)] = -fx * x / z2;
        j_proj_pcam[(1, 1)] = fy / z;
        j_proj_pcam[(1, 2)] = -fy * y / z2;

        let j_pcam_wrt_se3 = cam.point_jacobian_wrt_manifold(point).into_inner();

        self.jacobians.1 = -(j_proj_pcam * j_pcam_wrt_se3);

        let r = cam.get_rotation();
        self.jacobians.0 = -(j_proj_pcam * r.into_inner());
    }
}

/// Dual counterpart of [`PointCam3dEdgeAnalytic`]: the point and camera pose are
/// lifted to `Dual`, while the camera intrinsics in `storage` stay f64 and are
/// lifted to `S` as constants at the point of use.
pub type PointCam3dEdgeAutodiff =
    BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, Autodiff, PointCamKind>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait};
    use crate::io::Iter;
    use crate::solvers::graph::Graph;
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

    fn edge(point: usize, cam: usize) -> PointCam3dEdgeAnalytic {
        PointCam3dEdgeAnalytic::new(
            PointW::<SE2>::from_iterator(&[100.0, 200.0]),
            [point, cam],
            na::Matrix2::identity(),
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
    /// The dual camera edge borrows f64 intrinsics from storage and must match
    /// the analytic 2x3 and 2x6 blocks.
    #[test]
    fn dual_camera_edge_matches_analytic() {
        use crate::edges::edge::EdgeTraitBase;
        use crate::lie_types::lie::TangentW;
        type DualEdge = BaseEdge<
            PointW<SE2>,
            CamInfo,
            2,
            (ActJacobianCamPointW, ActJacobianCamW),
            VertexTypes,
            Autodiff,
            PointCamKind,
        >;
        let _ = std::any::TypeId::of::<DualEdge>();

        let mut graph = Graph::default();
        let cam = graph.add_vertex(CamVertex::new_with_storage(
            SE3::from_xyzrpy(0.2, -0.1, 0.3, 0.05, -0.02, 0.03),
            true,
            CameraIntrinsics {
                fx: 500.0,
                fy: 520.0,
                cx: 320.0,
                cy: 240.0,
                baseline: 0.1,
            },
        ));
        let point = graph.add_vertex(PointLieVertex::<SE3>::new(
            PointW::<SE3>::from_iterator(&[1.0, 2.0, 6.0]),
            true,
        ));
        let eps = TangentW::<SE3>::na_new([0.01, -0.01, 0.02, 0.005, -0.005, 0.01]).eexp();
        let v_cam = CamVertex::new_with_storage(
            SE3::from_xyzrpy(0.2, -0.1, 0.3, 0.05, -0.02, 0.03) * eps,
            true,
            CameraIntrinsics {
                fx: 500.0,
                fy: 520.0,
                cx: 320.0,
                cy: 240.0,
                baseline: 0.1,
            },
        );
        let v_point =
            PointLieVertex::<SE3>::new(PointW::<SE3>::from_iterator(&[0.95, 2.05, 6.02]), true);
        let mut analytic = edge(point, cam);
        let mut dual = PointCam3dEdgeAutodiff::new(analytic.data, [point, cam], analytic.info);
        let vs: [&dyn crate::vertices::vertex::VertexTrait; 2] = [&v_point, &v_cam];
        analytic.compute_jacobians(&vs);
        dual.compute_jacobians(&vs);
        assert!((analytic.get_residual(&vs) - dual.get_residual(&vs)).norm() < 1e-8);
        for i in 0..2 {
            let a = analytic.get_jacobian(i);
            let b = dual.get_jacobian(i);
            assert!((&a - &b).abs().max() < 1e-5, "block {i}: {a} vs {b}");
        }
    }
}
