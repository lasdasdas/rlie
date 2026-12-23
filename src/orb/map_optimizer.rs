//! Map optimization: the tracker produces a map of keyframes and landmarks, and
//! this turns it into a factor graph and solves it.
//!
//! The tracker estimates poses frame by frame, so its keyframes drift against
//! each other and the map shears: each landmark is anchored to one keyframe
//! pose, and those poses come from a chain of relative estimates. Here every
//! landmark pixel measurement constrains both its position and the keyframe pose
//! it was seen in, and the two-view relative measurements tie the keyframes
//! into a chain, so the errors redistribute instead of accumulating.
//!
//! Vertex conventions match the solver, not the tracker: a `CamVertex` holds
//! `T_cw` (world to camera), the tracker holds `T_wc`, and the conversion is an
//! inverse.
//!
//! A monocular map has a seven-degree-of-freedom gauge freedom, so the first
//! keyframe is pinned with a unary edge and the relative measurements carry the
//! scale. Without at least one relative measurement there is nothing to fix the
//! scale and [`optimize_map`] refuses to run rather than return a degenerate
//! solution.

use std::collections::HashMap;

use anyhow::{Result, bail};
use nalgebra as na;
use opencv::core::Mat;
use opencv::prelude::*;

use crate::edges::cam_edge::PointCam3dEdge;
use crate::edges::cam_relative_edge::CamRelativeEdge;
use crate::edges::cam_relative_scale_free_edge::CamRelativeScaleFreeEdge;
use crate::io::Iter;
use crate::lie_types::lie::{JacobianW, ManifoldW, PointW};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::{CamInfo, SE3};
use crate::orb::tracker::MapTracker;
use crate::solvers::graph::Graph;
use crate::solvers::solver_traits::{
    FactorGraph, LM, LMOpts, SolveResult, SolverTraits, StopReason,
};
use crate::solvers::sparse_solver::SparseSolver;
use crate::utils::try_downcast_vertex;
use crate::vertices::vertex::{CamVertex, CameraIntrinsics, PointLieVertex};

/// Weights and stopping criteria for one map optimization.
#[derive(Clone, Debug)]
pub struct MapOptimizationOptions {
    pub max_iter: usize,
    pub lambda_init: f64,
    /// Reprojection noise of a landmark pixel measurement, in pixels.
    pub pixel_sigma: f64,
    /// Noise of a two-view relative pose measurement, per tangent axis.
    pub relative_sigma: f64,
    /// Extra weighting for a measurement the map derived from its own poses:
    /// it is circular, so it should only hold the gauge, not drive the solution.
    pub map_derived_weight: f64,
    /// Refuse the solution when the mean reprojection error stays above this,
    /// in pixels. A map this inconsistent carries no usable information, and
    /// writing it back would corrupt the trajectory.
    pub max_mean_reprojection: f64,
}

impl Default for MapOptimizationOptions {
    fn default() -> Self {
        Self {
            max_iter: 10,
            lambda_init: 1.0e-4,
            pixel_sigma: 1.0,
            relative_sigma: 0.05,
            map_derived_weight: 0.1,
            max_mean_reprojection: 20.0,
        }
    }
}

/// What one optimization run did.
#[derive(Clone, Debug)]
pub struct MapOptimizationResult {
    pub keyframes: usize,
    pub landmarks: usize,
    pub observations: usize,
    pub relative_edges: usize,
    pub loop_edges: usize,
    pub chi_before: f64,
    pub chi_after: f64,
    pub stop_reason: StopReason,
}

impl MapOptimizationResult {
    #[must_use]
    pub fn reduced(&self) -> bool {
        self.chi_after <= self.chi_before
    }
}

/// Optimize the tracker's local map in place.
///
/// Returns `Ok(None)` when the map is too small to constrain (fewer than two
/// keyframes, or no landmark seen twice), and an error when the gauge cannot be
/// fixed, which for a monocular map means no relative measurement.
pub fn optimize_map(
    tracker: &mut MapTracker,
    options: &MapOptimizationOptions,
) -> Result<Option<MapOptimizationResult>> {
    let k_matrix = tracker.camera_matrix().try_clone()?;
    let intrinsics = Intrinsics::from_matrix(&k_matrix)?;
    // The pose graph spans the full history: evicted keyframes stay in the graph
    // so a loop can redistribute drift over the whole trajectory, not just the
    // local window.
    let keyframes: Vec<_> = tracker
        .history()
        .iter()
        .chain(tracker.keyframes())
        .cloned()
        .collect();
    let landmarks: Vec<_> = tracker
        .map_points()
        .filter(|point| point.observations.len() >= 2)
        .map(|point| (point.id, point.position, point.observations.clone()))
        .collect();

    if keyframes.len() < 2 || landmarks.is_empty() {
        return Ok(None);
    }
    if !keyframes.iter().any(|kf| kf.relative_measurement.is_some()) {
        bail!("monocular map has no relative measurement to fix its scale");
    }

    // Frame id to the index of the keyframe that carries it.
    let frame_to_keyframe: HashMap<u64, usize> = keyframes
        .iter()
        .enumerate()
        .map(|(i, kf)| (kf.frame_id, i))
        .collect();

    // The sparse Cholesky solver is the reference batch solver: the Bayes tree
    // is an incremental algorithm, and re-eliminating the whole map from
    // scratch every time (which is what this batch optimization does) only
    // adds its approximation on top.
    let mut graph = Graph::default();
    let mut solver = SparseSolver::new(&mut graph);

    // The first keyframe is held fixed: a monocular map can otherwise rotate,
    // translate and rescale freely, and the relative measurements are what
    // should decide the scale, not the gauge.
    let mut camera_vertices = Vec::with_capacity(keyframes.len());
    for (i, keyframe) in keyframes.iter().enumerate() {
        let vertex = solver.add_vertex(CamVertex::new_with_storage(
            camera_from_world(keyframe.pose)?,
            i != 0,
            CameraIntrinsics {
                fx: intrinsics.fx,
                fy: intrinsics.fy,
                cx: intrinsics.cx,
                cy: intrinsics.cy,
                baseline: 0.0,
            },
        ));
        camera_vertices.push(vertex);
    }

    let point_vertices: HashMap<usize, usize> = landmarks
        .iter()
        .map(|(id, position, _)| {
            let vertex = solver.add_vertex(PointLieVertex::<SE3>::new(
                PointW::<SE3>::from_iterator(position),
                true,
            ));
            (*id, vertex)
        })
        .collect();

    let pixel_information =
        na::OMatrix::<f64, na::Const<2>, na::Const<2>>::identity() * options.pixel_sigma.powi(-2);
    let pose_information = na::OMatrix::<f64, na::Const<6>, na::Const<6>>::identity()
        * options.relative_sigma.powi(-2);
    let weak_pose_information = pose_information * options.map_derived_weight;

    let mut observations = 0;
    if std::env::var_os("TRACKER_DBG").is_some() {
        // TEMP DEBUG: reprojection error of every observation under the
        // incoming map, to tell calibration bias (radial) from map noise.
        let mut errs: Vec<(f64, f64, f64)> = Vec::new(); // (err_px, radius_px, depth)
        for (id, position, point_observations) in &landmarks {
            if !point_vertices.contains_key(id) {
                continue;
            }
            for observation in point_observations {
                let Some(&keyframe) = frame_to_keyframe.get(&observation.keyframe_frame) else {
                    continue;
                };
                let pose = &keyframes[keyframe].pose;
                let inv = match pose.as_inner().try_inverse() {
                    Some(inv) => inv,
                    None => continue,
                };
                let p = na::Vector4::new(position[0], position[1], position[2], 1.0);
                let cam = inv * p;
                if cam[2] <= 0.0 {
                    continue;
                }
                let u = intrinsics.fx * cam[0] / cam[2] + intrinsics.cx;
                let v = intrinsics.fy * cam[1] / cam[2] + intrinsics.cy;
                let err = (u - observation.pixel[0]).hypot(v - observation.pixel[1]);
                let r = (observation.pixel[0] - intrinsics.cx)
                    .hypot(observation.pixel[1] - intrinsics.cy);
                errs.push((err, r, cam[2]));
            }
        }
        errs.sort_by(|a, b| f64::total_cmp(&a.0, &b.0));
        let n = errs.len();
        let q = |f: f64| errs[((n as f64 - 1.0) * f).round() as usize];
        // Correlation between error and image radius: distortion bias would
        // make it strongly positive.
        let mean_err: f64 = errs.iter().map(|e| e.0).sum::<f64>() / n as f64;
        let mean_r: f64 = errs.iter().map(|e| e.1).sum::<f64>() / n as f64;
        let cov: f64 = errs
            .iter()
            .map(|e| (e.0 - mean_err) * (e.1 - mean_r))
            .sum::<f64>()
            / n as f64;
        let sd_err = (errs.iter().map(|e| (e.0 - mean_err).powi(2)).sum::<f64>() / n as f64).sqrt();
        let sd_r = (errs.iter().map(|e| (e.1 - mean_r).powi(2)).sum::<f64>() / n as f64).sqrt();
        eprintln!(
            "[cal] n={n} err_median={:.1} err_p90={:.1} err_max={:.1} radius_median={:.1} corr(err,radius)={:.2} depth_median={:.1}",
            q(0.5).0,
            q(0.9).0,
            q(1.0).0,
            q(0.5).1,
            cov / (sd_err * sd_r).max(1e-12),
            q(0.5).2
        );
    }
    for (id, _, point_observations) in &landmarks {
        let Some(&point_vertex) = point_vertices.get(id) else {
            continue;
        };
        for observation in point_observations {
            let Some(&keyframe) = frame_to_keyframe.get(&observation.keyframe_frame) else {
                continue;
            };
            let measurement = PointW::<SE2>::from_iterator(&observation.pixel);
            solver.add_edge(PointCam3dEdge::new(
                measurement,
                [point_vertex, camera_vertices[keyframe]],
                CamInfo::<SE3>::na_new(pixel_information),
            ));
            observations += 1;
        }
    }

    // TEMP DEBUG: disable the pose edges to isolate the landmark side.
    let skip_pose_edges = std::env::var_os("MAPOPT_NO_POSE_EDGES").is_some();
    if skip_pose_edges {
        eprintln!("[mapopt] relative pose edges disabled (MAPOPT_NO_POSE_EDGES)");
    }

    let mut relative_edges = 0;
    for (i, keyframe) in keyframes.iter().enumerate() {
        if skip_pose_edges {
            break;
        }
        let Some(measurement) = keyframe.relative_measurement else {
            continue;
        };
        let Some(&from) = frame_to_keyframe.get(&measurement.from_keyframe) else {
            continue;
        };
        // A two-view measurement only knows the translation up to scale, so it
        // is added as a direction-only edge: its magnitude would otherwise
        // fight the map's scale. Map-derived measurements already carry the
        // map's own scale and stay full 6-DoF (weakly weighted, they are
        // circular) to hold the scale gauge.
        if measurement.map_derived {
            solver.add_edge(CamRelativeEdge::new(
                measurement.transform,
                [camera_vertices[from], camera_vertices[i]],
                JacobianW::<SE3>::na_new(weak_pose_information),
            ));
        } else {
            solver.add_edge(CamRelativeScaleFreeEdge::new(
                measurement.transform,
                [camera_vertices[from], camera_vertices[i]],
                JacobianW::<SE3>::na_new(pose_information),
            ));
        }
        relative_edges += 1;
    }

    // Loop closures are the same relative constraint between non-consecutive
    // keyframes: strong edges that pull the accumulated drift back together.
    let mut loop_edges = 0;
    for measurement in tracker.loop_closures() {
        if skip_pose_edges {
            break;
        }
        let Some(&from) = frame_to_keyframe.get(&measurement.from_keyframe) else {
            continue;
        };
        let Some(&to) = frame_to_keyframe.get(&measurement.to_keyframe) else {
            continue;
        };
        if from == to {
            continue;
        }
        // A loop closure is a two-view measurement too: direction only.
        solver.add_edge(CamRelativeScaleFreeEdge::new(
            measurement.transform,
            [camera_vertices[from], camera_vertices[to]],
            JacobianW::<SE3>::na_new(pose_information),
        ));
        loop_edges += 1;
    }

    let chi_before = solver.get_chi2();
    let result: SolveResult = <SparseSolver as SolverTraits<LM>>::solve(
        &mut solver,
        LMOpts {
            max_iter: options.max_iter,
            lambda_init: options.lambda_init,
            ..LMOpts::default()
        },
    );
    let chi_after = solver.get_chi2();

    // Only accept a solution that explains the observations. Chasing a
    // hopeless map moves every pose and leaves the tracker worse off.
    if observations > 0 {
        let mean = (chi_after / observations as f64).sqrt();
        if !mean.is_finite() || mean > options.max_mean_reprojection {
            return Ok(None);
        }
    }

    // Write the solution back into the map.
    let graph: &Graph = solver.base;
    let mut new_poses = HashMap::new();
    for (i, keyframe) in keyframes.iter().enumerate() {
        let vertex = camera_vertices[i];
        let optimized = graph
            .query_vertices(&[vertex])
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("missing camera vertex {vertex}"))?;
        let cam = try_downcast_vertex::<CamVertex>(optimized.as_any())?;
        new_poses.insert(keyframe.frame_id, world_from_camera(cam.data)?);
    }
    let mut new_points = HashMap::new();
    for (id, _, _) in &landmarks {
        let vertex = point_vertices[id];
        let optimized = graph
            .query_vertices(&[vertex])
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("missing point vertex {vertex}"))?;
        let point = try_downcast_vertex::<PointLieVertex<SE3>>(optimized.as_any())?;
        let inner = point.data.inner;
        new_points.insert(*id, [inner[0], inner[1], inner[2]]);
    }

    tracker.apply_map_optimization(&new_poses, &new_points);

    Ok(Some(MapOptimizationResult {
        keyframes: keyframes.len(),
        landmarks: landmarks.len(),
        observations,
        relative_edges,
        loop_edges,
        chi_before,
        chi_after,
        stop_reason: result.stop_reason,
    }))
}

/// Pose intrinsics, read once out of the camera matrix.
#[derive(Clone, Copy, Debug)]
struct Intrinsics {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}

impl Intrinsics {
    /// Pixel of a camera-frame point, if it is in front of the camera.
    #[cfg(test)]
    fn project(&self, cam: &na::Vector3<f64>) -> Option<(f64, f64, f64)> {
        if cam[2] <= 1.0e-6 {
            return None;
        }
        Some((
            self.fx * cam[0] / cam[2] + self.cx,
            self.fy * cam[1] / cam[2] + self.cy,
            cam[2],
        ))
    }

    fn from_matrix(k_matrix: &Mat) -> Result<Self> {
        Ok(Self {
            fx: *k_matrix.at_2d::<f64>(0, 0)?,
            fy: *k_matrix.at_2d::<f64>(1, 1)?,
            cx: *k_matrix.at_2d::<f64>(0, 2)?,
            cy: *k_matrix.at_2d::<f64>(1, 2)?,
        })
    }
}

/// `T_wc` to `T_cw`, the convention the camera vertices use.
fn camera_from_world(pose: ManifoldW<SE3>) -> Result<ManifoldW<SE3>> {
    let inverse = pose
        .as_inner()
        .try_inverse()
        .ok_or_else(|| anyhow::anyhow!("pose is not invertible"))?;
    Ok(ManifoldW::<SE3>::na_new(inverse))
}

/// `T_cw` to `T_wc`, the convention the tracker uses.
fn world_from_camera(pose: ManifoldW<SE3>) -> Result<ManifoldW<SE3>> {
    camera_from_world(pose)
}
#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core::{KeyPoint, Mat, Vector};

    use crate::orb::create_camera_matrix;
    use crate::orb::frame::FrameFeatures;
    use crate::orb::tracker::{TrackerConfig, world_point_in_camera};
    use crate::vertices::vertex::PointLieVertex;

    /// A synthetic clip: a camera walking along x while looking at a fixed set
    /// of points, with one unique descriptor per point.
    struct SyntheticScene {
        intr: Intrinsics,
        scene: Vec<[f64; 3]>,
    }

    impl SyntheticScene {
        fn new() -> Self {
            let k = create_camera_matrix(458.0, 457.0, 367.0, 248.0).expect("k");
            let intr = Intrinsics::from_matrix(&k).expect("intr");
            let scene = (0..40)
                .map(|i| {
                    [
                        (i % 8) as f64 * 0.6 - 2.1,
                        (i / 8) as f64 * 0.5 - 1.2,
                        4.0 + (i % 4) as f64 * 0.4,
                    ]
                })
                .collect();
            Self { intr, scene }
        }

        fn pose(step: f64) -> ManifoldW<SE3> {
            SE3::from_xyzrpy(0.25 * step, 0.0, 0.0, 0.0, 0.0, 0.01 * step)
        }

        fn frame(&self, pose: ManifoldW<SE3>) -> FrameFeatures {
            let keypoints: Vector<KeyPoint> = self
                .scene
                .iter()
                .filter_map(|w| {
                    let (u, v, _) = self.intr.project(&world_point_in_camera(pose, w))?;
                    KeyPoint::new_point_def(opencv::core::Point2f::new(u as f32, v as f32), 1.0)
                        .ok()
                })
                .collect();
            let descriptors: Vec<[u8; 32]> = (0..self.scene.len())
                .map(|i| {
                    let mut row = [0_u8; 32];
                    row[0] = i as u8;
                    row
                })
                .collect();
            let rows: Vec<&[u8]> = descriptors.iter().map(|d| d.as_slice()).collect();
            crate::orb::frame::FrameFeatures::new(
                keypoints,
                Mat::from_slice_2d(&rows).expect("descriptors"),
                752,
                480,
            )
        }
    }

    /// A keyframe whose pose came from chaining two-view motions drifts away
    /// from the landmarks it saw. The optimizer must pull it back towards the
    /// pose that actually explains those landmarks.
    #[test]
    fn optimization_corrects_a_drifted_keyframe() {
        let k = create_camera_matrix(458.0, 457.0, 367.0, 248.0).expect("k");
        let scene = SyntheticScene::new();
        let config = TrackerConfig {
            motion_scale_hint: Some(0.25),
            init_min_points: 30,
            kf_max_frame_gap: 2,
            kf_max_baseline_ratio: 0.02,
            kf_tracked_ratio: 1.1,
            ..TrackerConfig::default()
        };
        let mut tracker = MapTracker::new(k, config).expect("tracker");

        for step in 0..14 {
            tracker
                .process(&scene.frame(SyntheticScene::pose(step as f64)))
                .expect("track");
        }
        assert!(
            tracker.map_size() > 10,
            "the synthetic clip should build a map, got {}",
            tracker.map_size()
        );

        // Drift the best-connected keyframe the way a bad two-view chain
        // would: it saw plenty of landmarks, so the graph can pull it back.
        let index = tracker
            .keyframes()
            .iter()
            .enumerate()
            .max_by_key(|(_, kf)| kf.tracked_points())
            .map(|(i, _)| i)
            .expect("a keyframe");
        assert!(
            tracker.keyframes()[index].tracked_points() > 5,
            "the drifted keyframe needs observations to be corrected"
        );
        let drift = SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.02, -0.03, 0.04);
        tracker.keyframes_mut()[index].pose = drift * tracker.keyframes()[index].pose;

        let (observations_before, rms_before, _) = tracker.map_reprojection_error();
        let result = optimize_map(&mut tracker, &MapOptimizationOptions::default())
            .expect("optimize")
            .expect("a result");
        assert!(result.chi_after < result.chi_before, "{result:?}");
        assert!(result.observations > 10, "{result:?}");

        // The promise the integration makes is not that one pose returns to
        // where it was: a monocular bundle can legitimately move the map to fit
        // the observations better. It is that the map ends up explaining those
        // observations instead of contradicting them.
        let (observations_after, rms_after, _) = tracker.map_reprojection_error();
        assert_eq!(observations_before, observations_after);
        assert!(
            rms_after < rms_before,
            "map rms {rms_before:.3} -> {rms_after:.3} px\n{result:?}"
        );
        assert!(
            rms_after < 1.0,
            "map still inconsistent at {rms_after:.3} px"
        );
    }

    /// A `CamVertex` must project a world point to the same pixel the tracker
    /// does. The tracker works in `T_wc` and the solver in `T_cw`, so if this
    /// conversion is wrong every reprojection edge is silently wrong too.
    #[test]
    fn camera_vertex_projection_matches_tracker() {
        let k = create_camera_matrix(458.0, 457.0, 367.0, 248.0).expect("k");
        let intr = Intrinsics::from_matrix(&k).expect("intr");
        let tracker = MapTracker::new(k.clone(), Default::default()).expect("tracker");

        let pose = SE3::from_xyzrpy(0.3, -0.2, 0.1, 0.05, -0.03, 0.08);
        let world = [2.0_f64, 0.5, 6.0];

        let expected = tracker
            .project_point(pose, &world)
            .expect("tracker projection");

        let vertex = CamVertex::new_with_storage(
            camera_from_world(pose).expect("T_cw"),
            false,
            CameraIntrinsics {
                fx: intr.fx,
                fy: intr.fy,
                cx: intr.cx,
                cy: intr.cy,
                baseline: 0.0,
            },
        );
        let point = PointLieVertex::<SE3>::new(PointW::<SE3>::from_iterator(&world), false);
        let p_cam = (vertex.data * point.data).inner;
        let got = (
            intr.fx * p_cam[0] / p_cam[2] + intr.cx,
            intr.fy * p_cam[1] / p_cam[2] + intr.cy,
            p_cam[2],
        );
        assert!(
            (got.0 - expected.0).abs() < 1.0e-9,
            "{got:?} vs {expected:?}"
        );
        assert!(
            (got.1 - expected.1).abs() < 1.0e-9,
            "{got:?} vs {expected:?}"
        );
        assert!(
            (got.2 - expected.2).abs() < 1.0e-9,
            "{got:?} vs {expected:?}"
        );

        // And the round trip back to the tracker's convention.
        let back = world_from_camera(vertex.data).expect("T_wc");
        for i in 0..3 {
            assert!((back.as_inner()[(i, 3)] - pose.as_inner()[(i, 3)]).abs() < 1.0e-9);
        }
    }
}
