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
use crate::vertices::vertex::{CamVertex, CameraIntrinsics, PointLieVertex};

pub type ActJacobianCamW = OMatrixf<f64, 2, 6>;
pub type ActJacobianCamPointW = OMatrixf<f64, 2, 3>;
pub type CamInfo = OMatrixf<f64, 2, 2>;

/// Camera-edge kind using the default [`MIN_DEPTH`] policy.
#[derive(Clone, Copy, Debug, Default)]
pub struct PointCamKind;

/// Type-level minimum-depth policy for camera projection edges.
///
/// Define another marker implementing this trait and use it as the `Kind`
/// parameter of [`BaseEdge`] to instantiate the edge with a custom threshold.
pub trait CamDepthPolicy: Copy + Send + Sync + 'static {
    /// Depth at or below which the projection is treated as unusable.
    const MIN_DEPTH: f64;
}

impl CamDepthPolicy for PointCamKind {
    const MIN_DEPTH: f64 = crate::edges::cam_edge::MIN_DEPTH;
}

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

/// Depth under which (and at which) the projection is singular.
pub const MIN_DEPTH: f64 = 1e-6;

/// True when `z` is strictly deeper than `min_depth`.
///
/// The depth cutoff is deliberately a hard, non-differentiable switch: values
/// at or below the threshold return a zero residual and zero Jacobians, while
/// values just above it are projected with the usual `1 / z` scaling.
#[must_use]
pub fn depth_is_valid_with(z: f64, min_depth: f64) -> bool {
    z > min_depth
}

fn intrinsics_are_valid(intrinsics: &CameraIntrinsics) -> bool {
    intrinsics.fx.is_finite()
        && intrinsics.fy.is_finite()
        && intrinsics.cx.is_finite()
        && intrinsics.cy.is_finite()
        && intrinsics.fx != 0.0
        && intrinsics.fy != 0.0
}

fn point_in_camera<S: LieScalar>(
    cam: &crate::lie_types::lie::ManifoldW<SE3<S>>,
    point: &PointW<SE3<S>>,
) -> na::Vector3<S> {
    (*cam * *point).into_inner()
}

/// Project `point` through `cam` if its depth exceeds `min_depth` and the
/// intrinsics produce finite pixel coordinates.
fn project_point_with_min_depth(
    cam: &CamVertex,
    point: &PointLieVertex<SE3>,
    min_depth: f64,
) -> Option<(f64, f64)> {
    let intrinsics = &cam.storage;
    if !intrinsics_are_valid(intrinsics) {
        return None;
    }
    let p_cam = point_in_camera(&cam.data, &point.data);
    if !depth_is_valid_with(p_cam.z, min_depth) {
        return None;
    }
    let inv_z = 1.0 / p_cam.z;
    let u = (intrinsics.fx * p_cam.x).mul_add(inv_z, intrinsics.cx);
    let v = (intrinsics.fy * p_cam.y).mul_add(inv_z, intrinsics.cy);
    (u.is_finite() && v.is_finite()).then_some((u, v))
}

#[allow(clippy::cast_precision_loss)]
fn pixel_is_in_image((u, v): (f64, f64), width: usize, height: usize) -> bool {
    let width = width as f64;
    let height = height as f64;
    u >= 0.0 && u < width && v >= 0.0 && v < height
}

impl PointCam3dEdgeAnalytic {
    /// True when this edge currently constrains anything.
    ///
    /// Checks usable depth, nonzero finite intrinsics, and finite projection.
    /// Image bounds are not stored in [`CameraIntrinsics`]; use
    /// [`Self::projects_point_in_image`] when image dimensions are known.
    #[must_use]
    pub fn projects_point(cam: &CamVertex, point: &PointLieVertex<SE3>) -> bool {
        Self::projects_point_with_min_depth(cam, point, MIN_DEPTH)
    }

    /// Same as [`Self::projects_point`] with a custom minimum depth.
    #[must_use]
    pub fn projects_point_with_min_depth(
        cam: &CamVertex,
        point: &PointLieVertex<SE3>,
        min_depth: f64,
    ) -> bool {
        project_point_with_min_depth(cam, point, min_depth).is_some()
    }

    /// True when the point projects to a finite pixel inside
    /// `[0, width) × [0, height)` using the default minimum depth.
    #[must_use]
    pub fn projects_point_in_image(
        cam: &CamVertex,
        point: &PointLieVertex<SE3>,
        width: usize,
        height: usize,
    ) -> bool {
        Self::projects_point_in_image_with_min_depth(cam, point, MIN_DEPTH, width, height)
    }

    /// Same as [`Self::projects_point_in_image`] with a custom minimum depth.
    #[must_use]
    pub fn projects_point_in_image_with_min_depth(
        cam: &CamVertex,
        point: &PointLieVertex<SE3>,
        min_depth: f64,
        width: usize,
        height: usize,
    ) -> bool {
        project_point_with_min_depth(cam, point, min_depth)
            .is_some_and(|pixel| pixel_is_in_image(pixel, width, height))
    }
}

impl<Mode, Kind> TypedEdge<VertexTypes>
    for BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, Mode, Kind>
where
    Mode: JacobianMode,
    Kind: CamDepthPolicy,
{
    fn eval<S: LieScalar>(
        &self,
        (point, cam): &(PointW<SE3<S>>, crate::lie_types::lie::ManifoldW<SE3<S>>),
        refs: &<VertexTypes as VertexTuple>::RefTuple<'_>,
    ) -> na::DVector<S> {
        let p_cam = point_in_camera(cam, point);
        // Compare as the scalar itself (never narrowing through f64) so dual
        // values keep their derivative lanes through the projection branch.
        if p_cam.z <= S::from_f64(Kind::MIN_DEPTH) {
            return na::DVector::zeros(2);
        }

        // Storage stays f64: intrinsics are constants lifted at the point of use.
        let (_point, cam_v) = *refs;
        let intrinsics = &cam_v.storage;
        let inv_z = S::one() / p_cam.z;
        let u = S::from_f64(intrinsics.fx) * p_cam.x * inv_z + S::from_f64(intrinsics.cx);
        let v_img = S::from_f64(intrinsics.fy) * p_cam.y * inv_z + S::from_f64(intrinsics.cy);

        let meas = (*self.data()).map_scalar(S::from_f64).into_inner();
        na::DVector::from_vec(vec![meas[0] - u, meas[1] - v_img])
    }
}

impl<Kind> AnalyticJacobian<VertexTypes>
    for BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, Analytic, Kind>
where
    Kind: CamDepthPolicy,
{
    fn compute_jacobians_typed(
        &mut self,
        (point, cam): &(PointW<SE3>, crate::lie_types::lie::ManifoldW<SE3>),
        refs: &<VertexTypes as VertexTuple>::RefTuple<'_>,
    ) {
        let p_cam = point_in_camera(cam, point);
        if !depth_is_valid_with(p_cam.z, Kind::MIN_DEPTH) {
            // Nothing to constrain: zero residual and zero jacobians.
            let jacobians = self.jacobians_mut();
            jacobians.0 = na::Matrix2x3::zeros();
            jacobians.1 = na::Matrix2x6::zeros();
            return;
        }

        let x = p_cam.x;
        let y = p_cam.y;
        let z = p_cam.z;
        let z2 = z * z;

        let (_point_v, cam_v) = *refs;
        let intrinsics = &cam_v.storage;
        let fx = intrinsics.fx;
        let fy = intrinsics.fy;

        let mut j_proj_pcam = na::Matrix2x3::zeros();
        j_proj_pcam[(0, 0)] = fx / z;
        j_proj_pcam[(0, 2)] = -fx * x / z2;
        j_proj_pcam[(1, 1)] = fy / z;
        j_proj_pcam[(1, 2)] = -fy * y / z2;

        let j_pcam_wrt_se3 = cam.point_jacobian_wrt_manifold(point).into_inner();

        let jacobians = self.jacobians_mut();
        jacobians.1 = -(j_proj_pcam * j_pcam_wrt_se3);

        let r = cam.get_rotation();
        jacobians.0 = -(j_proj_pcam * r.into_inner());
    }
}

/// Dual counterpart of [`PointCam3dEdgeAnalytic`].
///
/// The point and camera pose are lifted to `Dual`, while the camera intrinsics
/// in `storage` stay f64 and are lifted to `S` as constants at the point of use.
pub type PointCam3dEdgeAutodiff =
    BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, Autodiff, PointCamKind>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
    use crate::io::Iter;
    use crate::solvers::graph::Graph;
    use crate::vertices::vertex::CameraIntrinsics;

    fn setup() -> (Graph, usize, usize) {
        let mut graph = Graph::default();
        let cam = graph
            .add_vertex(CamVertex::new_with_storage(
                SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                true,
                CameraIntrinsics::default(),
            ))
            .unwrap();
        let point = graph
            .add_vertex(PointLieVertex::<SE3>::new(
                PointW::<SE3>::try_from_iterator(&[1.0, 2.0, 3.0]).unwrap(),
                true,
            ))
            .unwrap();
        (graph, cam, point)
    }

    fn edge(point: usize, cam: usize) -> PointCam3dEdgeAnalytic {
        PointCam3dEdgeAnalytic::try_new(
            PointW::<SE2>::try_from_iterator(&[100.0, 200.0]).unwrap(),
            [point, cam],
            na::Matrix2::identity(),
        )
        .unwrap()
    }

    #[test]
    fn correct_vertex_order_is_accepted() {
        let (mut graph, cam, point) = setup();
        graph.add_edge(edge(point, cam)).unwrap();
    }

    #[test]
    fn swapped_vertex_order_is_rejected() {
        let (mut graph, cam, point) = setup();
        let err = graph.add_edge(edge(cam, point)).unwrap_err();
        assert!(matches!(
            err,
            crate::solvers::graph::GraphError::VertexTypeMismatch { .. }
        ));
    }
    /// The dual camera edge borrows f64 intrinsics from storage and must match
    /// the analytic 2x3 and 2x6 blocks.
    #[test]
    fn dual_camera_edge_matches_analytic() {
        use crate::lie_types::lie::TangentW;
        let mut graph = Graph::default();
        let cam = graph
            .add_vertex(CamVertex::new_with_storage(
                SE3::from_xyzrpy(0.2, -0.1, 0.3, 0.05, -0.02, 0.03),
                true,
                CameraIntrinsics {
                    fx: 500.0,
                    fy: 520.0,
                    cx: 320.0,
                    cy: 240.0,
                    baseline: 0.1,
                },
            ))
            .unwrap();
        let point = graph
            .add_vertex(PointLieVertex::<SE3>::new(
                PointW::<SE3>::try_from_iterator(&[1.0, 2.0, 6.0]).unwrap(),
                true,
            ))
            .unwrap();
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
        let v_point = PointLieVertex::<SE3>::new(
            PointW::<SE3>::try_from_iterator(&[0.95, 2.05, 6.02]).unwrap(),
            true,
        );
        let mut analytic = edge(point, cam);
        let mut dual =
            PointCam3dEdgeAutodiff::try_new(*analytic.data(), [point, cam], *analytic.info_ref())
                .unwrap();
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

    fn valid_intrinsics() -> CameraIntrinsics {
        CameraIntrinsics {
            fx: 100.0,
            fy: 100.0,
            cx: 320.0,
            cy: 240.0,
            baseline: 0.1,
        }
    }

    fn camera_with(intrinsics: CameraIntrinsics) -> CamVertex {
        CamVertex::new_with_storage(
            SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            true,
            intrinsics,
        )
    }

    fn point_at(point: [f64; 3]) -> PointLieVertex<SE3> {
        PointLieVertex::<SE3>::new(PointW::<SE3>::try_from_iterator(&point).unwrap(), true)
    }

    #[test]
    fn projects_point_checks_intrinsics_depth_and_image_bounds() {
        let cam = camera_with(valid_intrinsics());
        let center = point_at([0.0, 0.0, 1.0]);
        // Projects to cx = 320, cy = 240.
        assert!(PointCam3dEdgeAnalytic::projects_point(&cam, &center));
        assert!(PointCam3dEdgeAnalytic::projects_point_in_image(
            &cam, &center, 640, 480
        ));
        // Bounds are half-open: u=320 is outside a width-320 image.
        assert!(!PointCam3dEdgeAnalytic::projects_point_in_image(
            &cam, &center, 320, 480
        ));
        assert!(PointCam3dEdgeAnalytic::projects_point_in_image(
            &cam, &center, 321, 241
        ));

        let offscreen = point_at([10.0, 0.0, 1.0]);
        assert!(PointCam3dEdgeAnalytic::projects_point(&cam, &offscreen));
        assert!(!PointCam3dEdgeAnalytic::projects_point_in_image(
            &cam, &offscreen, 640, 480
        ));

        // Behind the camera / threshold boundary.
        assert!(!PointCam3dEdgeAnalytic::projects_point(
            &cam,
            &point_at([0.0, 0.0, -1.0])
        ));
        assert!(!depth_is_valid_with(MIN_DEPTH, MIN_DEPTH));
        assert!(depth_is_valid_with(MIN_DEPTH * 2.0, MIN_DEPTH));
        assert!(!PointCam3dEdgeAnalytic::projects_point_with_min_depth(
            &cam, &center, 2.0
        ));
        assert!(PointCam3dEdgeAnalytic::projects_point_with_min_depth(
            &cam, &center, 0.5
        ));

        // Degenerate / non-finite intrinsics are rejected.
        let default_cam = camera_with(CameraIntrinsics::default());
        assert!(!PointCam3dEdgeAnalytic::projects_point(
            &default_cam,
            &center
        ));
        let mut bad = valid_intrinsics();
        bad.fx = 0.0;
        assert!(!PointCam3dEdgeAnalytic::projects_point(
            &camera_with(bad),
            &center
        ));
        let mut bad = valid_intrinsics();
        bad.cy = f64::NAN;
        assert!(!PointCam3dEdgeAnalytic::projects_point(
            &camera_with(bad),
            &center
        ));
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct MinDepthTwo;
    impl CamDepthPolicy for MinDepthTwo {
        const MIN_DEPTH: f64 = 2.0;
    }

    type MinDepthTwoEdge =
        BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, Analytic, MinDepthTwo>;

    #[test]
    fn camera_depth_policy_is_configurable_per_edge_kind() {
        let cam = camera_with(valid_intrinsics());
        let point = point_at([0.0, 0.0, 1.5]);
        let measurement = PointW::<SE2>::try_from_iterator(&[100.0, 200.0]).unwrap();
        let info = na::Matrix2::identity();
        let refs: [&dyn crate::vertices::vertex::VertexTrait; 2] = [&point, &cam];

        let default_edge = PointCam3dEdgeAnalytic::try_new(measurement, [0, 1], info).unwrap();
        let default_residual = default_edge.get_residual(&refs);
        assert!(default_residual.norm() > 1.0);

        let mut custom_edge = MinDepthTwoEdge::try_new(measurement, [0, 1], info).unwrap();
        custom_edge.compute_jacobians(&refs);
        assert_eq!(custom_edge.get_residual(&refs).norm(), 0.0);
        for idx in 0..2 {
            assert_eq!(custom_edge.get_jacobian(idx).norm(), 0.0);
        }
    }

    #[test]
    fn dual_depth_branch_preserves_derivative_above_threshold() {
        use crate::lie_types::scalar::Dual;
        let cam = camera_with(valid_intrinsics());
        let point = point_at([0.0, 0.0, 1.5]);
        let refs: [&dyn crate::vertices::vertex::VertexTrait; 2] = [&point, &cam];
        let typed = <VertexTypes as VertexTuple>::try_downcast(&refs).unwrap();
        let mut data = VertexTypes::lift_data::<Dual>(&typed);
        VertexTypes::perturb(&mut data, 0, 0);
        let edge = PointCam3dEdgeAnalytic::try_new(
            PointW::<SE2>::try_from_iterator(&[100.0, 200.0]).unwrap(),
            [0, 1],
            na::Matrix2::identity(),
        )
        .unwrap();
        let residual = edge.eval::<Dual>(&data, &typed);
        assert!((residual[0].re + 220.0).abs() < 1e-9);
        assert!((residual[1].re + 40.0).abs() < 1e-9);
        assert!((residual[0].eps - (-100.0 / 1.5)).abs() < 1e-9);
        assert_eq!(residual[1].eps, 0.0);

        // Below the threshold the residual collapses to a zero dual, including
        // its derivative lane: the switch is intentionally non-differentiable.
        let below = point_at([0.0, 0.0, MIN_DEPTH * 0.5]);
        let refs: [&dyn crate::vertices::vertex::VertexTrait; 2] = [&below, &cam];
        let typed = <VertexTypes as VertexTuple>::try_downcast(&refs).unwrap();
        let mut data = VertexTypes::lift_data::<Dual>(&typed);
        VertexTypes::perturb(&mut data, 0, 0);
        let residual = edge.eval::<Dual>(&data, &typed);
        assert!(residual.iter().all(|d| d.re == 0.0 && d.eps == 0.0));
    }
}
