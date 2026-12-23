//! Compare rsophus's optimizer against slamkit-rs's `BundleAdjuster` on the
//! reconstruction slamkit itself produced (the map JSON from `slamkit_run`).
//!
//! Both solvers get exactly the same poses, points and observations; the
//! reported cost is slamkit's own Huber-weighted `total_error`, evaluated on
//! each solver's answer.

use clap::Parser;
use nalgebra as na;
use slamkit_rs::{BundleAdjuster, CameraIntrinsics, Observation};
use std::collections::HashMap;
use std::path::PathBuf;

use rsophus::edges::cam_edge::PointCam3dEdge;
use rsophus::io::Iter;
use rsophus::lie_types::lie::{ManifoldW, PointW};
use rsophus::lie_types::se2::SE2;
use rsophus::lie_types::se3::{CamInfo, SE3};
use rsophus::solvers::graph::Graph;
use rsophus::solvers::solver_traits::{FactorGraph, LM, LMOpts, SolverTraits};
use rsophus::solvers::sparse_solver::SparseSolver;
use rsophus::utils::try_downcast_vertex;
use rsophus::vertices::vertex::{CamVertex, CameraIntrinsics as RsIntrinsics, PointLieVertex};

type Pose = (na::Matrix3<f64>, na::Vector3<f64>);

#[derive(Parser)]
struct Cli {
    /// Map JSON written by `slamkit_run --map-out`.
    #[arg(default_value = "/tmp/opencode/slamkit_fr1_map.json")]
    map: PathBuf,
    /// Iterations for both solvers.
    #[arg(long, default_value_t = 10)]
    iterations: usize,
}

fn matrix3(value: &serde_json::Value) -> na::Matrix3<f64> {
    let flat: Vec<f64> = value
        .as_array()
        .expect("rotation array")
        .iter()
        .map(|v| v.as_f64().expect("rotation element"))
        .collect();
    // nalgebra serializes column-major.
    na::Matrix3::from_column_slice(&flat)
}

fn vector3(value: &serde_json::Value) -> na::Vector3<f64> {
    let flat: Vec<f64> = value
        .as_array()
        .expect("translation array")
        .iter()
        .map(|v| v.as_f64().expect("translation element"))
        .collect();
    na::Vector3::from_column_slice(&flat)
}

fn pose_to_manifold(pose: &Pose) -> ManifoldW<SE3> {
    let mut m = na::Matrix4::<f64>::identity();
    m.fixed_view_mut::<3, 3>(0, 0).copy_from(&pose.0);
    m.fixed_view_mut::<3, 1>(0, 3).copy_from(&pose.1);
    ManifoldW::<SE3>::na_new(m)
}

fn manifold_to_pose(pose: &ManifoldW<SE3>) -> Pose {
    let m = pose.as_inner();
    let rotation = na::Matrix3::from_fn(|r, c| m[(r, c)]);
    let translation = na::Vector3::new(m[(0, 3)], m[(1, 3)], m[(2, 3)]);
    (rotation, translation)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let text = std::fs::read_to_string(&cli.map)?;
    let map: serde_json::Value = serde_json::from_str(&text)?;

    let intrinsics = CameraIntrinsics::new(
        map["intrinsics"]["fx"].as_f64().expect("fx"),
        map["intrinsics"]["fy"].as_f64().expect("fy"),
        map["intrinsics"]["cx"].as_f64().expect("cx"),
        map["intrinsics"]["cy"].as_f64().expect("cy"),
    );

    let keyframes = map["keyframes"].as_array().expect("keyframes");
    let poses: Vec<Pose> = keyframes
        .iter()
        .map(|kf| (matrix3(&kf["pose"][0]), vector3(&kf["pose"][1])))
        .collect();

    let mut point_ids: Vec<usize> = map["points"]
        .as_object()
        .expect("points")
        .keys()
        .map(|id| id.parse().expect("point id"))
        .collect();
    point_ids.sort_unstable();
    let point_index: HashMap<usize, usize> = point_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (*id, index))
        .collect();
    let points: Vec<na::Point3<f64>> = point_ids
        .iter()
        .map(|id| {
            let p = &map["points"][id.to_string()]["position"];
            na::Point3::new(
                p[0].as_f64().expect("x"),
                p[1].as_f64().expect("y"),
                p[2].as_f64().expect("z"),
            )
        })
        .collect();

    let mut observations: Vec<Observation> = Vec::new();
    for (kf_idx, kf) in keyframes.iter().enumerate() {
        let Some(assoc) = kf["point_of_keypoint"].as_object() else {
            continue;
        };
        for (kp_str, point_id) in assoc {
            let kp_idx: usize = kp_str.parse().expect("kp index");
            let point_id = point_id.as_u64().expect("point id") as usize;
            let Some(&point_idx) = point_index.get(&point_id) else {
                continue;
            };
            let kp = &kf["keypoints"][kp_idx];
            observations.push(
                Observation::new(
                    kf_idx,
                    point_idx,
                    na::Point2::new(kp["x"].as_f64().expect("u"), kp["y"].as_f64().expect("v")),
                )
                .at_level(kp["octave"].as_i64().expect("octave") as u8),
            );
        }
    }
    eprintln!(
        "[compare] poses={} points={} observations={}",
        poses.len(),
        points.len(),
        observations.len()
    );

    // ── slamkit's BundleAdjuster ────────────────────────────────────
    let adjuster = BundleAdjuster::new(intrinsics).with_max_iterations(cli.iterations);
    let cost_before = adjuster.total_error(&poses, &points, &observations);
    let (mut their_poses, mut their_points) = (poses.clone(), points.clone());
    let their_steps = adjuster.optimize(
        &mut their_poses,
        &mut their_points,
        &observations,
        true,
    );
    let their_cost = adjuster.total_error(&their_poses, &their_points, &observations);

    // ── rsophus's SparseSolver ───────────────────────────────────────
    let rs_intrinsics = RsIntrinsics {
        fx: intrinsics.fx,
        fy: intrinsics.fy,
        cx: intrinsics.cx,
        cy: intrinsics.cy,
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
                i != 0,
                rs_intrinsics,
            ))
        })
        .collect();
    let pt_ids: Vec<usize> = points
        .iter()
        .map(|p| {
            solver.add_vertex(PointLieVertex::<SE3>::new(
                PointW::<SE3>::from_iterator(&[p.x, p.y, p.z]),
                true,
            ))
        })
        .collect();
    let pixel_information = na::Matrix2::<f64>::identity();
    for o in &observations {
        solver.add_edge(PointCam3dEdge::new(
            PointW::<SE2>::from_iterator(&[o.pixel.x, o.pixel.y]),
            [pt_ids[o.point], cam_ids[o.keyframe]],
            CamInfo::<SE3>::na_new(pixel_information),
        ));
    }
    let chi_before = solver.get_chi2();
    let _ = <SparseSolver as SolverTraits<LM>>::solve(
        &mut solver,
        LMOpts {
            max_iter: cli.iterations,
            lambda_init: 1.0e-4,
            ..LMOpts::default()
        },
    );
    let chi_after = solver.get_chi2();
    let graph = solver.base;
    let mut our_poses = poses.clone();
    for (i, &id) in cam_ids.iter().enumerate() {
        let vertices = graph.query_vertices(&[id]);
        let cam = try_downcast_vertex::<CamVertex>(vertices[0].as_any())?;
        our_poses[i] = manifold_to_pose(&cam.data);
    }
    let mut our_points = points.clone();
    for (i, &id) in pt_ids.iter().enumerate() {
        let vertices = graph.query_vertices(&[id]);
        let point = try_downcast_vertex::<PointLieVertex<SE3>>(vertices[0].as_any())?;
        let p = &point.data.inner;
        our_points[i] = na::Point3::new(p[0], p[1], p[2]);
    }
    let our_cost = adjuster.total_error(&our_poses, &our_points, &observations);

    // Plain L2 reprojection cost (what rsophus minimizes), for both answers.
    let l2 = |poses: &[Pose], points: &[na::Point3<f64>]| {
        observations
            .iter()
            .map(|o| {
                let (r, t) = &poses[o.keyframe];
                let cam = r * points[o.point].coords + t;
                let u = intrinsics.fx * cam.x / cam.z + intrinsics.cx;
                let v = intrinsics.fy * cam.y / cam.z + intrinsics.cy;
                (u - o.pixel.x).powi(2) + (v - o.pixel.y).powi(2)
            })
            .sum::<f64>()
    };
    let l2_before = l2(&poses, &points);
    let l2_slamkit = l2(&their_poses, &their_points);
    let l2_rsophus = l2(&our_poses, &our_points);
    println!(
        "[compare] huber cost before={cost_before:.1} slamkit={their_cost:.1} ({their_steps} steps) rsophus={our_cost:.1}"
    );
    println!(
        "[compare] l2 cost    before={l2_before:.1} slamkit={l2_slamkit:.1} rsophus={l2_rsophus:.1}  (rsophus raw chi2 {chi_before:.3e}->{chi_after:.3e})"
    );
    Ok(())
}
