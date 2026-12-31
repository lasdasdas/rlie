#![allow(clippy::many_single_char_names)]
use nalgebra as na;

use crate::edges::edge::{
    Analytic, AnalyticJacobian, Autodiff, BaseEdge, EdgeOf, JacobianMode, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{LieScalar, PointW, RealLift, RealPart};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::na::types::OMatrixf;
use crate::vertices::vertex::{CamCalibVertex, CamVertex, CameraIntrinsics, PointLieVertex};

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
pub trait CamDepthPolicy: Copy {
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
pub type PointCam3dEdge<Mode> =
    EdgeOf<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, Mode, PointCamKind>;

/// Analytic variant of [`PointCam3dEdge`].
pub type PointCam3dEdgeAnalytic = PointCam3dEdge<Analytic>;

/// Dual counterpart of [`PointCam3dEdge`].
///
/// The point and camera pose are lifted to `Dual`, while the camera intrinsics
/// in `storage` stay f64 and are lifted to `S` as constants at the point of use.
pub type PointCam3dEdgeAutodiff = PointCam3dEdge<Autodiff>;

/// Depth under which (and at which) the projection is singular.
pub const MIN_DEPTH: f64 = 1e-6;

/// True when `z` is strictly deeper than `min_depth`.
///
/// The depth cutoff is deliberately a hard, non-differentiable switch: values
/// at or below the threshold return a zero residual and zero Jacobians, while
/// values just above it are projected with the usual `1 / z` scaling.
#[must_use]
pub fn depth_is_valid_with(z: f64, min_depth: f64) -> bool {
    depth_is_valid_scalar(z, min_depth)
}

#[inline]
#[must_use]
fn depth_is_valid_scalar<S: LieScalar + RealLift + 'static>(z: S, min_depth: f64) -> bool {
    // Compare as the scalar itself (never narrowing through f64) so dual values
    // keep their derivative lanes through the projection branch.
    z > S::from_f64(min_depth)
}

fn intrinsics_are_valid(intrinsics: &CameraIntrinsics) -> bool {
    intrinsics.validate().is_ok()
}

fn point_in_camera<S: LieScalar + RealLift + RealPart + 'static>(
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
    for BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, (Mode, Kind)>
where
    Mode: JacobianMode,
    Kind: CamDepthPolicy,
{
    #[allow(refining_impl_trait)]
    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        (point, cam): &(PointW<SE3<S>>, crate::lie_types::lie::ManifoldW<SE3<S>>),
        refs: &<VertexTypes as VertexTuple>::RefTuple<'_>,
    ) -> na::SVector<S, 2> {
        let p_cam = point_in_camera(cam, point);
        if !depth_is_valid_scalar(p_cam.z, Kind::MIN_DEPTH) {
            return na::SVector::zeros();
        }

        // Storage stays f64: intrinsics are constants lifted at the point of use.
        let (_point, cam_v) = *refs;
        let intrinsics = &cam_v.storage;
        let inv_z = S::one() / p_cam.z;
        let u = S::from_f64(intrinsics.fx) * p_cam.x * inv_z + S::from_f64(intrinsics.cx);
        let v_img = S::from_f64(intrinsics.fy) * p_cam.y * inv_z + S::from_f64(intrinsics.cy);

        let meas = (*self.data()).map_scalar(S::from_f64).into_inner();
        na::SVector::<S, 2>::new(meas[0] - u, meas[1] - v_img)
    }
}

impl<Kind> AnalyticJacobian<VertexTypes>
    for BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, (Analytic, Kind)>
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

// -----------------------------------------------------------------------------
// Calibration-differentiable camera edge (A11)
// -----------------------------------------------------------------------------
//
// This variant treats camera intrinsics (fx, fy, cx, cy) as an optimizable 4D
// Euclidean vertex instead of fixed f64 storage. Residual evaluation is written
// over the generic scalar `S`, so autodiff propagates derivatives through
// intrinsics as well as pose/point.

pub type ActJacobianCamCalibW = OMatrixf<f64, 2, 4>;
pub type JacobianTypesCalib = (ActJacobianCamPointW, ActJacobianCamW, ActJacobianCamCalibW);
pub type VertexTypesCalib = (
    PointLieVertex<SE3>,
    crate::vertices::vertex::SE3Vertex,
    CamCalibVertex,
);

/// Camera projection edge with differentiable calibration `(fx, fy, cx, cy)`.
///
/// Vertices: `(point, cam_pose, calib)`.
/// - `point`: 3D point in world frame
/// - `cam_pose`: camera pose (`SE3`, world-from-camera / pose as used by existing cam edge)
/// - `calib`: Euclidean `[fx, fy, cx, cy]`
///
/// The measurement is a 2D pixel `[u, v]`.
pub type PointCamCalib3dEdge<Mode> =
    EdgeOf<PointW<SE2>, CamInfo, 3, JacobianTypesCalib, VertexTypesCalib, Mode, PointCamKind>;

/// Analytic variant of [`PointCamCalib3dEdge`].
pub type PointCamCalib3dEdgeAnalytic = PointCamCalib3dEdge<Analytic>;

/// Dual/autodiff counterpart of [`PointCamCalib3dEdge`].
pub type PointCamCalib3dEdgeAutodiff = PointCamCalib3dEdge<Autodiff>;

fn calib_is_valid<S: LieScalar + RealPart + 'static>(calib: &na::SVector<S, 4>) -> bool {
    let fx = calib[0].real_f64();
    let fy = calib[1].real_f64();
    let cx = calib[2].real_f64();
    let cy = calib[3].real_f64();
    fx.is_finite() && fy.is_finite() && cx.is_finite() && cy.is_finite() && fx != 0.0 && fy != 0.0
}

impl<Mode, Kind> TypedEdge<VertexTypesCalib>
    for BaseEdge<PointW<SE2>, CamInfo, 3, JacobianTypesCalib, VertexTypesCalib, (Mode, Kind)>
where
    Mode: JacobianMode,
    Kind: CamDepthPolicy,
{
    #[allow(refining_impl_trait)]
    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        (point, cam, calib): &(
            PointW<SE3<S>>,
            crate::lie_types::lie::ManifoldW<SE3<S>>,
            na::SVector<S, 4>,
        ),
        _refs: &<VertexTypesCalib as VertexTuple>::RefTuple<'_>,
    ) -> na::SVector<S, 2> {
        let p_cam = point_in_camera(cam, point);
        if !depth_is_valid_scalar(p_cam.z, Kind::MIN_DEPTH) {
            return na::SVector::zeros();
        }
        // Real-part validation only; keeps branch deterministic for Dual values.
        if !calib_is_valid(calib) {
            return na::SVector::zeros();
        }

        let fx = calib[0];
        let fy = calib[1];
        let cx = calib[2];
        let cy = calib[3];
        let inv_z = S::one() / p_cam.z;
        let u = fx * p_cam.x * inv_z + cx;
        let v_img = fy * p_cam.y * inv_z + cy;

        let meas = (*self.data()).map_scalar(S::from_f64).into_inner();
        na::SVector::<S, 2>::new(meas[0] - u, meas[1] - v_img)
    }
}

impl<Kind> AnalyticJacobian<VertexTypesCalib>
    for BaseEdge<PointW<SE2>, CamInfo, 3, JacobianTypesCalib, VertexTypesCalib, (Analytic, Kind)>
where
    Kind: CamDepthPolicy,
{
    fn compute_jacobians_typed(
        &mut self,
        (point, cam, calib): &(
            PointW<SE3>,
            crate::lie_types::lie::ManifoldW<SE3>,
            na::SVector<f64, 4>,
        ),
        _refs: &<VertexTypesCalib as VertexTuple>::RefTuple<'_>,
    ) {
        let p_cam = point_in_camera(cam, point);
        let fx = calib[0];
        let fy = calib[1];
        if !depth_is_valid_with(p_cam.z, Kind::MIN_DEPTH) || !calib_is_valid(calib) {
            let jacobians = self.jacobians_mut();
            jacobians.0 = na::Matrix2x3::zeros();
            jacobians.1 = na::Matrix2x6::zeros();
            jacobians.2 = na::Matrix2x4::zeros();
            return;
        }

        let x = p_cam.x;
        let y = p_cam.y;
        let z = p_cam.z;
        let z2 = z * z;
        let inv_z = 1.0 / z;

        let mut j_proj_pcam = na::Matrix2x3::zeros();
        j_proj_pcam[(0, 0)] = fx * inv_z;
        j_proj_pcam[(0, 2)] = -fx * x / z2;
        j_proj_pcam[(1, 1)] = fy * inv_z;
        j_proj_pcam[(1, 2)] = -fy * y / z2;

        let j_pcam_wrt_se3 = cam.point_jacobian_wrt_manifold(point).into_inner();
        let jacobians = self.jacobians_mut();
        jacobians.1 = -(j_proj_pcam * j_pcam_wrt_se3);

        let r = cam.get_rotation();
        jacobians.0 = -(j_proj_pcam * r.into_inner());

        // residual = meas - [fx*x/z + cx, fy*y/z + cy]
        jacobians.2 = na::Matrix2x4::new(-x * inv_z, 0.0, -1.0, 0.0, 0.0, -y * inv_z, 0.0, -1.0);
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    use super::*;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
    use crate::io::G2oParse;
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
        (graph, cam.into(), point.into())
    }

    fn edge(point: usize, cam: usize) -> PointCam3dEdgeAnalytic {
        PointCam3dEdgeAnalytic::try_new_raw(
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
        let mut analytic = edge(point.into(), cam.into());
        let mut dual =
            PointCam3dEdgeAutodiff::try_new(*analytic.data(), (point, cam), *analytic.info_ref())
                .unwrap();
        let vs: [&dyn crate::vertices::vertex::VertexTrait; 2] = [&v_point, &v_cam];
        analytic.compute_jacobians(&vs);
        dual.compute_jacobians(&vs);
        assert!((analytic.get_residual(&vs) - dual.get_residual(&vs)).norm() < 1e-8);
        for i in 0..2 {
            let a = analytic.get_jacobian(i);
            let b = dual.get_jacobian(i);
            assert!((a - b).abs().max() < 1e-5, "block {i}: {a} vs {b}");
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
        BaseEdge<PointW<SE2>, CamInfo, 2, JacobianTypes, VertexTypes, (Analytic, MinDepthTwo)>;

    #[test]
    fn camera_depth_policy_is_configurable_per_edge_kind() {
        let cam = camera_with(valid_intrinsics());
        let point = point_at([0.0, 0.0, 1.5]);
        let measurement = PointW::<SE2>::try_from_iterator(&[100.0, 200.0]).unwrap();
        let info = na::Matrix2::identity();
        let refs: [&dyn crate::vertices::vertex::VertexTrait; 2] = [&point, &cam];

        let default_edge = PointCam3dEdgeAnalytic::try_new_raw(measurement, [0, 1], info).unwrap();
        let default_residual = default_edge.get_residual(&refs);
        assert!(default_residual.norm() > 1.0);

        let mut custom_edge = MinDepthTwoEdge::try_new_raw(measurement, [0, 1], info).unwrap();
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
        VertexTypes::perturb::<1>(&mut data, 0, 0, 0);
        let edge = PointCam3dEdgeAnalytic::try_new_raw(
            PointW::<SE2>::try_from_iterator(&[100.0, 200.0]).unwrap(),
            [0, 1],
            na::Matrix2::identity(),
        )
        .unwrap();
        let residual = edge.eval::<Dual>(&data, &typed);
        assert!((residual[0].re + 220.0).abs() < 1e-9);
        assert!((residual[1].re + 40.0).abs() < 1e-9);
        assert!((residual[0].eps_lane(0) - (-100.0 / 1.5)).abs() < 1e-9);
        assert_eq!(residual[1].eps_lane(0), 0.0);

        // Below the threshold the residual collapses to a zero dual, including
        // its derivative lane: the switch is intentionally non-differentiable.
        let below = point_at([0.0, 0.0, MIN_DEPTH * 0.5]);
        let refs: [&dyn crate::vertices::vertex::VertexTrait; 2] = [&below, &cam];
        let typed = <VertexTypes as VertexTuple>::try_downcast(&refs).unwrap();
        let mut data = VertexTypes::lift_data::<Dual>(&typed);
        VertexTypes::perturb::<1>(&mut data, 0, 0, 0);
        let residual = edge.eval::<Dual>(&data, &typed);
        assert!(residual.iter().all(|d| d.re == 0.0 && d.eps_lane(0) == 0.0));
    }

    #[test]
    fn calib_edge_autodiff_matches_analytic_including_intrinsics() {
        use crate::lie_types::scalar::Dual;
        use crate::vertices::vertex::{CamCalibVertex, SE3Vertex};

        let cam_pose = SE3Vertex::new(SE3::from_xyzrpy(0.1, -0.05, 0.2, 0.02, -0.01, 0.03), true);
        let point = PointLieVertex::<SE3>::new(
            PointW::<SE3>::try_from_iterator(&[0.4, -0.2, 3.0]).unwrap(),
            true,
        );
        let calib = CamCalibVertex::from_intrinsics(valid_intrinsics(), true);

        let measurement = PointW::<SE2>::try_from_iterator(&[310.0, 245.0]).unwrap();
        let info = na::Matrix2::<f64>::new(2.0, 0.1, 0.1, 1.5);

        let mut analytic =
            PointCamCalib3dEdgeAnalytic::try_new_raw(measurement, [0, 1, 2], info).unwrap();
        let mut autodiff =
            PointCamCalib3dEdgeAutodiff::try_new_raw(measurement, [0, 1, 2], info).unwrap();
        let refs: [&dyn crate::vertices::vertex::VertexTrait; 3] = [&point, &cam_pose, &calib];

        analytic.compute_jacobians(&refs);
        autodiff.compute_jacobians(&refs);

        // 0=point(3), 1=pose(6), 2=calib(4)
        for idx in 0..3 {
            let a = analytic.get_jacobian(idx);
            let b = autodiff.get_jacobian(idx);
            assert_eq!(a.nrows(), b.nrows());
            assert_eq!(a.ncols(), b.ncols());
            let mut max_abs = 0.0f64;
            for r in 0..a.nrows() {
                for c in 0..a.ncols() {
                    max_abs = max_abs.max((a[(r, c)] - b[(r, c)]).abs());
                }
            }
            assert!(max_abs < 5e-5, "jacobian {idx} max abs diff {max_abs}");
        }

        // Calibration block must be non-zero and match the closed form.
        let j_calib = analytic.get_jacobian(2);
        assert!(j_calib.norm() > 1e-6);
        // d/d(cx) on u residual is -1, d/d(cy) on v residual is -1
        assert!((j_calib[(0, 2)] - (-1.0)).abs() < 1e-9);
        assert!((j_calib[(1, 3)] - (-1.0)).abs() < 1e-9);

        // Prove differentiability: perturbing fx changes residual (dual lane non-zero).
        let typed = <VertexTypesCalib as VertexTuple>::try_downcast(&refs).unwrap();
        let mut data = VertexTypesCalib::lift_data::<Dual>(&typed);
        // vi=2 is calib, k=0 is fx
        VertexTypesCalib::perturb::<1>(&mut data, 2, 0, 0);
        let r = autodiff.eval::<Dual>(&data, &typed);
        assert!(
            r[0].eps_lane(0).abs() > 1e-6,
            "residual should depend on fx"
        );
        assert_eq!(r[1].eps_lane(0), 0.0);
    }

    #[test]
    fn camera_intrinsics_validate_reports_typed_errors() {
        use crate::vertices::vertex::CameraIntrinsicsError;

        let mut intr = valid_intrinsics();
        intr.fx = f64::NAN;
        assert!(matches!(
            intr.validate(),
            Err(CameraIntrinsicsError::NonFinite { field: "fx" })
        ));

        let mut intr = valid_intrinsics();
        intr.baseline = f64::INFINITY;
        assert!(matches!(
            intr.validate(),
            Err(CameraIntrinsicsError::NonFinite { field: "baseline" })
        ));

        let mut intr = valid_intrinsics();
        intr.fx = 0.0;
        assert!(matches!(
            intr.validate(),
            Err(CameraIntrinsicsError::ZeroFocal { field: "fx" })
        ));

        let mut intr = valid_intrinsics();
        intr.fy = 0.0;
        assert!(matches!(
            intr.validate(),
            Err(CameraIntrinsicsError::ZeroFocal { field: "fy" })
        ));
    }

    #[test]
    fn cam_vertex_try_new_with_storage_rejects_invalid_intrinsics() {
        use crate::vertices::vertex::CameraIntrinsicsError;

        let mut intr = valid_intrinsics();
        intr.fx = 0.0;
        let err = match CamVertex::try_new_with_storage(
            SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            true,
            intr,
        ) {
            Ok(_) => panic!("expected invalid intrinsics error"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            CameraIntrinsicsError::ZeroFocal { field: "fx" }
        ));
    }

    #[test]
    fn unchecked_invalid_intrinsics_are_not_validated_by_edge_evaluation() {
        // Existing behavior: invalid intrinsics constructed via unchecked
        // new_with_storage are not validated at edge evaluation time. Projection
        // helpers (`projects_point*`) reject them, but eval/jacobians use the
        // stored values as-is.
        let cam = camera_with(CameraIntrinsics {
            fx: 0.0,
            fy: 0.0,
            cx: 0.0,
            cy: 0.0,
            baseline: 0.0,
        });
        let point = point_at([0.0, 0.0, 1.0]);
        assert!(!PointCam3dEdgeAnalytic::projects_point(&cam, &point));

        let refs: [&dyn crate::vertices::vertex::VertexTrait; 2] = [&point, &cam];
        let mut edge = PointCam3dEdgeAnalytic::try_new_raw(
            PointW::<SE2>::try_from_iterator(&[100.0, 200.0]).unwrap(),
            [0, 1],
            na::Matrix2::identity(),
        )
        .unwrap();
        edge.compute_jacobians(&refs);
        // With fx=fy=cx=cy=0 the projection is (0,0), so residual is the measurement.
        let residual = edge.get_residual(&refs);
        assert!((residual[0] - 100.0).abs() < 1e-12);
        assert!((residual[1] - 200.0).abs() < 1e-12);
        // Jacobians are zero because fx/fy are zero.
        for idx in 0..2 {
            assert_eq!(edge.get_jacobian(idx).norm(), 0.0);
        }
    }
}
