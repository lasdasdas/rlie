#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{
    AnalyticJacobian, AnalyticMarker, BaseEdge, ResidualKind, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{LieScalar, PointW, Wrapper, lie_part};
use crate::lie_types::scalar::Dual;
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::na::types::OMatrixf;
use crate::vertices::vertex::{CamVertex, PointLieVertex, VertexTrait};

pub type ActJacobianCamW = Wrapper<OMatrixf<f64, 2, 6>, SE3<f64>, lie_part::ACTJACOBIANCAM>;
pub type ActJacobianCamPointW =
    Wrapper<OMatrixf<f64, 2, 3>, SE3<f64>, lie_part::ACTJACOBIANCAMPOINT>;
pub type CamInfo = Wrapper<OMatrixf<f64, 2, 2>, SE3<f64>, lie_part::INFO>;

pub type PointCamEdgeMarker = AnalyticMarker<3>;

pub type JTypes = (ActJacobianCamPointW, ActJacobianCamW);
pub type VTypes = (PointLieVertex<SE3>, CamVertex);

/// Represents the constraint between point projected in a camera
/// and a point in space.
///
/// The factor is inert while the point has no usable depth in the camera frame:
/// residual and jacobian are both zero, so the observation is skipped instead
/// of distorting the solution or the chi2. Use
/// [`PointCam3dEdge::projects_point`] to reject such measurements up front.
pub type PointCam3dEdge = BaseEdge<PointW<SE2>, CamInfo, 2, JTypes, VTypes, PointCamEdgeMarker>;

/// Depth under which the projection is singular.
const MIN_DEPTH: f64 = 1e-6;

impl PointCam3dEdge {
    /// True when this edge currently constrains anything.
    pub fn projects_point(&self, v: &[&dyn VertexTrait]) -> bool {
        let (point, cam) = VTypes::downcast(v);
        let p_cam = (cam.data * point.data).into_inner();
        p_cam.z > MIN_DEPTH
    }
}

impl ResidualKind<VTypes> for PointCamEdgeMarker {}
impl ResidualKind<VTypes> for SE3<Dual> {}

impl<M> TypedEdge<VTypes> for BaseEdge<PointW<SE2>, CamInfo, 2, JTypes, VTypes, M>
where
    M: ResidualKind<VTypes>,
{
    fn eval<S: LieScalar>(
        &self,
        (point, cam): &(PointW<SE3<S>>, crate::lie_types::lie::ManifoldW<SE3<S>>),
        storage: &<VTypes as VertexTuple>::StorageTuple<'_>,
    ) -> na::DVector<S> {
        let p_cam = (*cam * *point).into_inner();
        if p_cam.z.to_f64() <= MIN_DEPTH {
            return na::DVector::zeros(2);
        }

        // Storage stays f64: intrinsics are constants lifted at the point of use.
        let intr = storage.1;
        let inv_z = S::one() / p_cam.z;
        let u = S::from_f64(intr.fx) * p_cam.x * inv_z + S::from_f64(intr.cx);
        let v_img = S::from_f64(intr.fy) * p_cam.y * inv_z + S::from_f64(intr.cy);

        na::DVector::from_vec(vec![
            S::from_f64(self.data.as_inner()[0]) - u,
            S::from_f64(self.data.as_inner()[1]) - v_img,
        ])
    }
}

impl AnalyticJacobian<VTypes> for PointCam3dEdge {
    fn compute_jacobians_typed(
        &mut self,
        (point, cam): &(PointW<SE3>, crate::lie_types::lie::ManifoldW<SE3>),
        storage: &<VTypes as VertexTuple>::StorageTuple<'_>,
    ) {
        let p_cam = (*cam * *point).into_inner();
        if p_cam.z <= MIN_DEPTH {
            // Nothing to constrain: a zero residual has a zero derivative.
            self.jacobians.0.inner = na::Matrix2x3::zeros();
            self.jacobians.1.inner = na::Matrix2x6::zeros();
            self.inert = true;
            return;
        }
        self.inert = false;

        let x = p_cam.x;
        let y = p_cam.y;
        let z = p_cam.z;
        let z2 = z * z;

        let intr = storage.1;
        let fx = intr.fx;
        let fy = intr.fy;

        let mut j_proj_pcam = na::Matrix2x3::zeros();
        j_proj_pcam[(0, 0)] = fx / z;
        j_proj_pcam[(0, 2)] = -fx * x / z2;
        j_proj_pcam[(1, 1)] = fy / z;
        j_proj_pcam[(1, 2)] = -fy * y / z2;

        let j_pcam_wrt_se3 = cam.point_jacobian_wrt_manifold(point).into_inner();

        self.jacobians.1.inner = -(j_proj_pcam * j_pcam_wrt_se3);

        let r = cam.get_rotation();
        self.jacobians.0.inner = -(j_proj_pcam * r.into_inner());
    }
}

crate::impl_box_copy_edge!(PointCam3dEdge);

/// Dual counterpart of [`PointCam3dEdge`]: the point and camera pose are
/// lifted to `Dual`, while the camera intrinsics in `storage` stay f64 and are
/// lifted to `S` as constants at the point of use.
pub type PointCam3dEdgeAdiff = BaseEdge<PointW<SE2>, CamInfo, 2, JTypes, VTypes, SE3<Dual>>;

crate::impl_box_copy_edge!(PointCam3dEdgeAdiff);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait};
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
            CamInfo::na_new(na::Matrix2::identity()),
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
        use crate::lie_types::lie::{FromDMatrix, TangentW};
        type DualEdge = BaseEdge<
            PointW<SE2>,
            CamInfo,
            2,
            (ActJacobianCamPointW, ActJacobianCamW),
            VTypes,
            SE3<Dual>,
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
        let mut dual = PointCam3dEdgeAdiff::new(analytic.data, [point, cam], analytic.info);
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
