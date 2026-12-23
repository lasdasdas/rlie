//! Injection of the rsophus Lie-group optimizer into kornia-slam's bundle
//! adjustment.
//!
//! This module solves the same BA problem as `kornia_3d::ba_schur::bundle_adjust_schur`
//! — poses, points and reprojection observations with the same conventions
//! (pose tangent `[rho; omega]`, `T_cw`, 3-D world points) — but with
//! `rsophus::solvers::SparseSolver` over a `Graph` of `CamVertex`,
//! `PointLieVertex` and `PointCam3dEdge` factors. It exists to validate the
//! rsophus Lie types and optimizer against a real, independently implemented
//! SLAM bundle adjustment.

use kornia_3d::ba::{BaObservation, BaParams, BaResult};
use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Vec3F64};
use nalgebra as na;

use rsophus::edges::cam_edge::PointCam3dEdge;
use rsophus::io::Iter;
use rsophus::lie_types::lie::{ManifoldW, PointW};
use rsophus::lie_types::se2::SE2;
use rsophus::lie_types::se3::{CamInfo, SE3};
use rsophus::solvers::graph::Graph;
use rsophus::solvers::solver_traits::{FactorGraph, LM, LMOpts, SolverTraits};
use rsophus::solvers::sparse_solver::SparseSolver;
use rsophus::vertices::vertex::{CamVertex, CameraIntrinsics, PointLieVertex};

/// What the rsophus solve produced, for comparison against kornia's result.
pub struct RsophusBaResult {
    pub poses: Vec<Pose3d>,
    pub points: Vec<Vec3F64>,
    pub chi2_before: f64,
    pub chi2_after: f64,
}

fn pose_to_manifold(pose: &Pose3d) -> ManifoldW<SE3> {
    let mut m = na::Matrix4::<f64>::identity();
    let cols = pose.rotation.to_cols_array();
    for c in 0..3 {
        for r in 0..3 {
            m[(r, c)] = cols[c * 3 + r];
        }
    }
    m[(0, 3)] = pose.translation.x;
    m[(1, 3)] = pose.translation.y;
    m[(2, 3)] = pose.translation.z;
    ManifoldW::<SE3>::na_new(m)
}

fn manifold_to_pose(pose: &ManifoldW<SE3>) -> Pose3d {
    let m = pose.as_inner();
    let mut cols = [0.0_f64; 9];
    for c in 0..3 {
        for r in 0..3 {
            cols[c * 3 + r] = m[(r, c)];
        }
    }
    Pose3d::new(
        Mat3F64::from_cols_array(&cols),
        Vec3F64::new(m[(0, 3)], m[(1, 3)], m[(2, 3)]),
    )
}

/// Solve the BA problem with rsophus. Returns `None` when the problem is
/// empty or the solver cannot be set up.
pub fn bundle_adjust_rsophus(
    poses: &[Pose3d],
    points: &[Vec3F64],
    observations: &[BaObservation],
    camera: &PinholeCamera,
    params: &BaParams,
) -> Option<RsophusBaResult> {
    if poses.is_empty() || points.is_empty() || observations.is_empty() {
        return None;
    }

    // A pose/point is fixed when any observation that references it says so.
    let mut pose_fixed = vec![false; poses.len()];
    let mut point_fixed = vec![false; points.len()];
    for o in observations {
        if o.pose_idx < poses.len() && o.fixed_pose {
            pose_fixed[o.pose_idx] = true;
        }
        if o.point_idx < points.len() && o.fixed_point {
            point_fixed[o.point_idx] = true;
        }
    }

    let intrinsics = CameraIntrinsics {
        fx: camera.fx,
        fy: camera.fy,
        cx: camera.cx,
        cy: camera.cy,
        baseline: 0.0,
    };
    let mut graph = Graph::default();
    let mut solver = SparseSolver::new(&mut graph);

    let cam_ids: Vec<usize> = poses
        .iter()
        .enumerate()
        .map(|(i, pose)| {
            solver.add_vertex(CamVertex::new_with_storage(
                pose_to_manifold(pose),
                !pose_fixed[i],
                intrinsics,
            ))
        })
        .collect();

    let point_ids: Vec<usize> = points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            solver.add_vertex(PointLieVertex::<SE3>::new(
                PointW::<SE3>::from_iterator(&[p.x, p.y, p.z]),
                !point_fixed[i],
            ))
        })
        .collect();

    let pixel_information = na::Matrix2::<f64>::identity();
    for o in observations {
        if o.pose_idx >= poses.len() || o.point_idx >= points.len() {
            continue;
        }
        solver.add_edge(PointCam3dEdge::new(
            PointW::<SE2>::from_iterator(&[f64::from(o.pixel[0]), f64::from(o.pixel[1])]),
            [point_ids[o.point_idx], cam_ids[o.pose_idx]],
            CamInfo::<SE3>::na_new(pixel_information),
        ));
    }

    let chi2_before = solver.get_chi2();
    let opts = LMOpts {
        max_iter: params.max_iterations.max(1),
        lambda_init: f64::from(params.initial_lambda).max(1.0e-9),
        ..LMOpts::default()
    };
    let _ = <SparseSolver as SolverTraits<LM>>::solve(&mut solver, opts);
    let chi2_after = solver.get_chi2();

    let graph = solver.base;
    let mut out_poses = poses.to_vec();
    for (i, &id) in cam_ids.iter().enumerate() {
        let vertices = graph.query_vertices(&[id]);
        let cam = rsophus::utils::try_downcast_vertex::<CamVertex>(vertices[0].as_any()).ok()?;
        out_poses[i] = manifold_to_pose(&cam.data);
    }
    let mut out_points = points.to_vec();
    for (i, &id) in point_ids.iter().enumerate() {
        let vertices = graph.query_vertices(&[id]);
        let point =
            rsophus::utils::try_downcast_vertex::<PointLieVertex<SE3>>(vertices[0].as_any())
                .ok()?;
        let p = &point.data.inner;
        out_points[i] = Vec3F64::new(p[0], p[1], p[2]);
    }

    Some(RsophusBaResult {
        poses: out_poses,
        points: out_points,
        chi2_before,
        chi2_after,
    })
}

/// Mean reprojection error, in pixels, of a pose/point set against the
/// observations. Uses kornia's own projection so both solvers are scored the
/// same way.
pub fn reprojection_rms(
    poses: &[Pose3d],
    points: &[Vec3F64],
    observations: &[BaObservation],
    camera: &PinholeCamera,
) -> f64 {
    let mut sum = 0.0;
    let mut n = 0;
    for o in observations {
        let (Some(pose), Some(point)) = (poses.get(o.pose_idx), points.get(o.point_idx)) else {
            continue;
        };
        if let Some((u, v, z)) = kornia_3d::camera::project_point(camera, pose, point)
            && z > 0.0
        {
            let du = f64::from(u) - f64::from(o.pixel[0]);
            let dv = f64::from(v) - f64::from(o.pixel[1]);
            sum += du * du + dv * dv;
            n += 1;
        }
    }
    if n == 0 {
        return f64::INFINITY;
    }
    (sum / n as f64).sqrt()
}

/// Run rsophus on the same problem, report both, and return the chosen result.
///
/// `RSOPHUS_BA=1` makes rsophus's solution drive the pipeline; otherwise the
/// original solver's result is kept and the comparison is only printed.
pub fn choose_ba_result(
    kornia_ba: BaResult,
    poses: &[Pose3d],
    points: &[Vec3F64],
    observations: &[BaObservation],
    camera: &PinholeCamera,
    params: &BaParams,
    label: &str,
) -> BaResult {
    let Some(ours) = bundle_adjust_rsophus(poses, points, observations, camera, params) else {
        return kornia_ba;
    };
    let theirs = reprojection_rms(&kornia_ba.poses, &kornia_ba.points, observations, camera);
    let mine = reprojection_rms(&ours.poses, &ours.points, observations, camera);
    eprintln!(
        "[rsophus_ba] {label}: kornia_rms={theirs:.3}px rsophus_rms={mine:.3}px rsophus_chi2={:.3e}->{:.3e}",
        ours.chi2_before, ours.chi2_after
    );
    if std::env::var_os("RSOPHUS_BA").is_some() {
        BaResult {
            poses: ours.poses,
            points: ours.points,
            depth_scales: Vec::new(),
            camera: None,
            iterations: 0,
            converged: true,
            final_cost: ours.chi2_after as f32,
        }
    } else {
        kornia_ba
    }
}
