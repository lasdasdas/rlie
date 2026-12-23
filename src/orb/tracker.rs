//! Map-based tracking: a local map of triangulated landmarks plus keyframes,
//! with the camera pose from `solvePnPRansac` on 3D-2D correspondences.
//!
//! The two-view front end in [`crate::orb::frame`] recovers a relative pose from
//! an essential matrix, which fixes rotation but leaves translation with unit
//! norm: consecutive poses can be composed but the trajectory has no metric
//! scale. This tracker fixes that by building a local map; once the map exists,
//! PnP estimates a translation in the units of the map itself, so the trajectory
//! is scale-consistent instead of a random walk in shape.
//!
//! The absolute scale of the map is still fixed by the bootstrap pair, because
//! essential-matrix recovery only ever gives a ratio. [`TrackerConfig::motion_scale_hint`]
//! lets an external odometry source (wheel odometry, IMU) supply metres per
//! bootstrap unit; without a hint the map is internally consistent but in
//! arbitrary units.
//!
//! Conventions: poses are `T_wc` (camera to world), so the translation column is
//! the camera centre in the world frame and a world point projects as
//! `X_cam = R^T (X_world - t)`.

use std::collections::HashMap;

use anyhow::Result;
use nalgebra as na;
use opencv::core::{CV_64FC1, DMatch, KeyPoint, Mat, NORM_HAMMING, Point2f, Point3d, Vector};
use opencv::prelude::*;
use opencv::{calib3d, features2d};

use crate::lie_types::lie::{ManifoldW, TangentW};
use crate::lie_types::se3::SE3;
use crate::orb::frame::{FrameFeatures, MatchConfig, StepResult};

/// Sentinel for keypoints in a keyframe that have no landmark yet.
pub const NO_POINT: usize = usize::MAX;

/// A two-view pose measurement between two keyframes.
#[derive(Clone, Copy, Debug)]
pub struct RelativeMeasurement {
    /// Frame id of the keyframe the measurement starts from.
    pub from_keyframe: u64,
    /// Frame id of the keyframe the measurement ends at.
    pub to_keyframe: u64,
    /// Transform from that keyframe's camera frame into this one, in the
    /// solver's `T_cw` convention. Essential-matrix recovery fixes the rotation
    /// and the direction of the translation; only its magnitude is arbitrary.
    pub transform: ManifoldW<SE3>,
    /// True when this came from composing poses rather than from two-view
    /// matching. Such a measurement is circular: it is the map's own answer.
    /// It still anchors the scale gauge, but the optimizer weights it down.
    pub map_derived: bool,
}

/// A pixel measurement of a landmark in one keyframe.
#[derive(Clone, Copy, Debug)]
pub struct LandmarkObservation {
    /// Frame id of the keyframe the pixel was measured in.
    pub keyframe_frame: u64,
    pub pixel: [f64; 2],
}

/// A triangulated landmark in the world frame.
#[derive(Clone, Debug)]
pub struct MapPoint {
    pub id: usize,
    /// Position in the world frame: map units, metres if a scale hint was given.
    pub position: [f64; 3],
    /// ORB descriptor of the keypoint it was created from.
    pub descriptor: Vec<u8>,
    /// Pyramid octave of that keypoint. ORB descriptors are only comparable
    /// across views at the same image scale, which the octave encodes.
    pub octave: i32,
    /// Landmark depth in that keyframe, so the octave the current view should
    /// see can be predicted from the depth ratio.
    pub anchor_depth: f64,
    /// Keyframe pixel measurements, which is what the optimizer constrains the
    /// position with. Bounded by [`TrackerConfig::max_observations_per_point`].
    pub observations: Vec<LandmarkObservation>,
    pub last_seen_frame: u64,
    /// Frames in a row where the landmark projected into view but matched
    /// nothing.
    pub consecutive_misses: u32,
    pub bad: bool,
}

impl MapPoint {
    pub fn observation_count(&self) -> usize {
        self.observations.len()
    }
}

impl MapPoint {
    pub fn translation(&self) -> na::Vector3<f64> {
        na::Vector3::from_column_slice(&self.position)
    }

    /// Octave this landmark should appear at when viewed at `depth`, given
    /// the octave and depth of the keyframe it was created from.
    fn predicted_octave(&self, depth: f64) -> i32 {
        const ORB_SCALE_FACTOR: f64 = 1.2;
        if self.anchor_depth <= 1.0e-9 || depth <= 1.0e-9 {
            return self.octave;
        }
        let shift = (self.anchor_depth / depth).ln() / ORB_SCALE_FACTOR.ln();
        self.octave + shift.round() as i32
    }
}

/// A frame kept for triangulation against later frames.
#[derive(Clone)]
pub struct Keyframe {
    pub id: usize,
    pub frame_id: u64,
    /// `T_wc` of the camera when the keyframe was taken.
    pub pose: ManifoldW<SE3>,
    pub features: FrameFeatures,
    /// Per keypoint: landmark id, or [`NO_POINT`].
    pub point_ids: Vec<usize>,
    /// Per keypoint: depth in this camera, `f64::INFINITY` when unknown.
    pub depths: Vec<f64>,
    /// Keyframe this one was triangulated against.
    pub reference_keyframe: Option<usize>,
    /// Two-view pose measurement against the reference keyframe, in the solver's
    /// `T_cw` convention: the transform from the reference camera frame into
    /// this one. `None` when the pose came from PnP against the map, which is
    /// already map-consistent and needs no relative constraint.
    pub relative_measurement: Option<RelativeMeasurement>,
    /// Landmark id to keypoint index, so a landmark can find its anchor view.
    point_index: std::collections::HashMap<usize, usize>,
}

impl Keyframe {
    #[allow(clippy::too_many_arguments)]
    fn new(
        id: usize,
        frame_id: u64,
        pose: ManifoldW<SE3>,
        features: FrameFeatures,
        point_ids: Vec<usize>,
        depths: Vec<f64>,
        reference_keyframe: Option<usize>,
        relative_measurement: Option<RelativeMeasurement>,
    ) -> Self {
        let point_index = point_ids
            .iter()
            .enumerate()
            .filter(|(_, id)| **id != NO_POINT)
            .map(|(kp, &id)| (id, kp))
            .collect();
        Self {
            id,
            frame_id,
            pose,
            features,
            point_ids,
            depths,
            reference_keyframe,
            relative_measurement,
            point_index,
        }
    }

    pub fn tracked_points(&self) -> usize {
        self.point_ids.iter().filter(|&&id| id != NO_POINT).count()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackStatus {
    /// First frame of the sequence: the world frame is anchored at the camera.
    Initialising,
    /// Pose from PnP against the map.
    Tracked,
    /// The pose came from the two-view front end while seeding the map.
    Relocalising,
    /// No pose: the caller should hold.
    Lost,
}

impl TrackStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Initialising => "init",
            Self::Tracked => "tracked",
            Self::Relocalising => "reloc",
            Self::Lost => "lost",
        }
    }
}

/// Per-frame tracker output.
#[derive(Clone)]
pub struct TrackResult {
    pub frame_id: u64,
    /// `T_wc`, `None` when tracking failed.
    pub pose: Option<ManifoldW<SE3>>,
    pub status: TrackStatus,
    /// Landmarks projected into the image.
    pub visible: usize,
    /// Correspondences that survived PnP RANSAC.
    pub tracked: usize,
    /// Correspondences handed to PnP.
    pub matched_points: usize,
    /// Landmarks triangulated this frame.
    pub new_points: usize,
    /// Keyframe inserted this frame.
    pub keyframe: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct TrackerStats {
    pub frames: u64,
    pub tracked_frames: u64,
    pub lost_frames: u64,
    pub relocalised_frames: u64,
    /// Frames tracked by PnP since the start: this is what gates the two-view
    /// bootstrap, which is only allowed until the map can carry the tracking.
    pub map_tracks: u64,
    /// PnP solutions thrown out as implausible motion.
    pub rejected_poses: u64,
    pub keyframes: u64,
    pub triangulated_points: u64,
    /// Distance travelled by the camera centre, in map units.
    pub path_length: f64,
    /// Mean camera speed, in map units per frame.
    pub mean_speed: f64,
}

/// Why triangulations were rejected, so a dead map is explainable.
#[derive(Clone, Copy, Debug, Default)]
pub struct TriangulationStats {
    pub candidates: usize,
    pub ratio_rejected: usize,
    pub already_mapped: usize,
    pub linear_triangulation_failed: usize,
    pub behind_camera: usize,
    pub depth_rejected: usize,
    pub parallax_rejected: usize,
    /// Merged into an existing landmark instead of creating a second one.
    pub duplicates: usize,
    pub created: usize,
}

/// Tuning for [`MapTracker`]. Defaults are measured on EuRoC V1_01_easy.
#[derive(Clone, Debug)]
pub struct TrackerConfig {
    /// Ratio test / RANSAC settings for the two-view bootstrap.
    pub match_config: MatchConfig,
    /// Descriptor search window when matching landmarks by projection, in pixels.
    pub search_radius: f64,
    /// Ratio between best and second-best match in that window.
    pub association_ratio: f32,
    /// Drop an association beyond this reprojection distance, in pixels.
    pub feature_reproj_dist: f64,
    /// Minimum 3D-2D correspondences for PnP.
    pub min_pnp_points: usize,
    /// Upper bound on correspondences handed to PnP, keeps cost flat.
    pub max_pnp_correspondences: usize,
    pub pnp_reproj_threshold: f64,
    pub pnp_iterations: i32,
    pub pnp_confidence: f64,
    /// Reject a pose that turns the camera further than this in one frame.
    pub max_frame_rotation: f64,
    /// Reject a pose that moves the camera further than this fraction of the
    /// median landmark depth in one frame.
    pub max_frame_translation: f64,
    /// Minimum parallax between two views before a triangulation is trusted.
    pub min_parallax_deg: f64,
    /// Minimum median ray parallax between the anchor keyframe and the current
    /// frame before the map is initialized. Below it the essential-matrix
    /// translation is poorly constrained and the triangulated depths are
    /// barely observable.
    pub init_min_parallax_deg: f64,
    /// Minimum landmarks the initialization must triangulate. A map seeded
    /// with a handful of points cannot be tracked against, and relocalisation
    /// has nothing to recover from.
    pub init_min_points: usize,
    /// Minimum median inter-frame pixel motion for a two-view step to be
    /// trusted; below it the pair is degenerate (e.g. a near-static start) and
    /// the pose is held instead of estimated.
    pub min_relative_motion_px: f64,
    /// Reject landmarks closer than this, in map units.
    pub min_depth: f64,
    /// Reject landmarks further than this, in map units.
    pub max_depth: f64,
    /// Minimum frame gap between keyframes.
    pub kf_min_frame_gap: usize,
    /// Insert a keyframe when tracked/visible falls below this.
    pub kf_tracked_ratio: f64,
    /// Insert a keyframe once the camera has moved this fraction of the median
    /// landmark depth away from the reference keyframe.
    pub kf_max_baseline_ratio: f64,
    /// Insert a keyframe after this many frames even when tracking is healthy,
    /// so a static scene still builds up map overlap.
    pub kf_max_frame_gap: usize,
    /// Metres per bootstrap unit. `None` keeps the map in arbitrary units.
    pub motion_scale_hint: Option<f64>,
    /// Upper bound on the scale the map assigns to a bootstrap translation.
    /// The default of 1 keeps the classic monocular convention (essential-matrix
    /// translation of unit norm); the estimate only helps when the map is
    /// already good, and a map built during a static start is not.
    pub max_bootstrap_scale: f64,
    /// Refine landmark positions against their anchor keyframe during
    /// tracking, so the map stays consistent with the poses that produced it.
    pub refine_landmarks: bool,
    /// Keep at most this many keyframe observations per landmark, so the
    /// optimizer graph stays bounded on long sequences.
    pub max_observations_per_point: usize,
    /// Drop landmarks not seen for this many frames.
    pub point_max_age: u64,
    /// Drop a landmark that has failed to associate this many frames running:
    /// it projects into empty image space, so it is junk from a bad
    /// triangulation rather than a feature the tracker lost.
    pub point_max_misses: u32,
    /// Keyframes kept in the local map.
    pub keyframes_to_keep: usize,
    /// Purged keyframes retained for loop detection and the pose graph.
    pub history_to_keep: usize,
    /// Minimum PnP inliers for a revisit to be accepted as a loop closure.
    pub min_loop_inliers: usize,
    /// A loop must be a revisit: reject a closure whose observed baseline is
    /// further than this fraction of the median landmark depth.
    pub loop_max_baseline_ratio: f64,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            match_config: MatchConfig::default(),
            search_radius: 12.0,
            association_ratio: 0.9,
            feature_reproj_dist: 4.0,
            min_pnp_points: 30,
            max_pnp_correspondences: 4000,
            pnp_reproj_threshold: 2.0,
            pnp_iterations: 200,
            pnp_confidence: 0.995,
            max_frame_rotation: 0.35,
            max_frame_translation: 0.25,
            min_parallax_deg: 3.0,
            init_min_parallax_deg: 2.0,
            init_min_points: 100,
            min_relative_motion_px: 1.0e-6,
            min_depth: 0.05,
            max_depth: 1.0e6,
            kf_min_frame_gap: 3,
            kf_tracked_ratio: 0.5,
            kf_max_baseline_ratio: 0.15,
            kf_max_frame_gap: 30,
            motion_scale_hint: None,
            max_bootstrap_scale: 1.0,
            refine_landmarks: true,
            max_observations_per_point: 6,
            point_max_age: 60,
            point_max_misses: 10,
            keyframes_to_keep: 8,
            history_to_keep: 200,
            min_loop_inliers: 50,
            loop_max_baseline_ratio: 0.15,
        }
    }
}

/// One frame's tracking result, before it is committed to the map.
struct Tracking {
    pose: ManifoldW<SE3>,
    /// Per keypoint of the current frame: landmark id or [`NO_POINT`].
    point_ids: Vec<usize>,
    /// Per keypoint: landmark depth in the current camera.
    depths: Vec<f64>,
    visible: usize,
    matched: usize,
    inliers: usize,
}

/// Pinhole intrinsics, read once out of `K`.
#[derive(Clone, Copy, Debug)]
struct Intrinsics {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}

impl Intrinsics {
    fn from_mat(k_matrix: &Mat) -> Result<Self> {
        Ok(Self {
            fx: *k_matrix.at_2d::<f64>(0, 0)?,
            fy: *k_matrix.at_2d::<f64>(1, 1)?,
            cx: *k_matrix.at_2d::<f64>(0, 2)?,
            cy: *k_matrix.at_2d::<f64>(1, 2)?,
        })
    }

    /// Pixel of a camera-frame point, if it is in front of the camera.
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
}

/// Local-map tracker: search-by-projection association, PnP RANSAC for the
/// pose, motion-only refinement, keyframe-driven triangulation for growth.
pub struct MapTracker {
    intr: Intrinsics,
    k_matrix: Mat,
    config: TrackerConfig,
    points: HashMap<usize, MapPoint>,
    keyframes: Vec<Keyframe>,
    /// Keyframes evicted from the local map but kept for loop detection and the
    /// pose graph over the full history.
    history: Vec<Keyframe>,
    /// Extra relative measurements that close loops, in the same convention as
    /// [`Keyframe::relative_measurement`].
    loop_closures: Vec<RelativeMeasurement>,
    /// Landmarks referenced by history keyframes, held out of the age purge so a
    /// revisit can still find 3D points to match against.
    loop_landmarks: std::collections::HashSet<usize>,
    next_point_id: usize,
    reference_keyframe: Option<usize>,

    /// `T_wc` of the most recent frame with a pose.
    pose: Option<ManifoldW<SE3>>,
    /// World-frame increment between the last two posed frames.
    speed: Option<ManifoldW<SE3>>,
    /// Previous frame and the landmarks it tracked, for optical-flow
    /// association. Both are updated together, so the pixels always belong to
    /// `prev_image`.
    prev_image: Option<Mat>,
    prev_landmarks: Vec<(usize, [f64; 2])>,
    /// Landmark ids and depths of the latest tracking, for the keyframe record.
    pending: Option<(Vec<usize>, Vec<f64>)>,
    /// Two-view increments since the last keyframe, chained into one relative
    /// measurement. `None` marks a frame with no measurement (a PnP frame),
    /// which makes the whole chain unusable.
    two_view_chain: Vec<Option<ManifoldW<SE3>>>,
    /// Triangulation rejection counters.
    pub triangulation: TriangulationStats,
    frame_id: u64,
    stats: TrackerStats,
}

impl MapTracker {
    pub fn new(k_matrix: Mat, config: TrackerConfig) -> Result<Self> {
        let intr = Intrinsics::from_mat(&k_matrix)?;
        Ok(Self {
            intr,
            k_matrix,
            config,
            points: HashMap::new(),
            keyframes: Vec::new(),
            history: Vec::new(),
            loop_closures: Vec::new(),
            loop_landmarks: std::collections::HashSet::new(),
            next_point_id: 0,
            reference_keyframe: None,
            pose: None,
            speed: None,
            prev_image: None,
            prev_landmarks: Vec::new(),
            pending: None,
            two_view_chain: Vec::new(),
            triangulation: TriangulationStats::default(),
            frame_id: 0,
            stats: TrackerStats::default(),
        })
    }

    #[must_use]
    pub fn stats(&self) -> &TrackerStats {
        &self.stats
    }

    /// How well the stored landmark positions explain their stored
    /// observations: `(observations, rms_pixels, worst_pixels)`.
    ///
    /// A map the tracker has drifted away from scores badly here even when PnP
    /// still finds inliers, because inliers only measure the part of the map
    /// that happens to line up.
    #[must_use]
    pub fn map_reprojection_error(&self) -> (usize, f64, f64) {
        let poses: HashMap<u64, ManifoldW<SE3>> = self
            .keyframes
            .iter()
            .map(|kf| (kf.frame_id, kf.pose))
            .collect();
        let mut errors = Vec::new();
        for point in self.points.values() {
            for observation in &point.observations {
                let Some(pose) = poses.get(&observation.keyframe_frame) else {
                    continue;
                };
                if let Some((u, v, _)) = self.project_point(*pose, &point.position) {
                    errors.push((u - observation.pixel[0]).hypot(v - observation.pixel[1]));
                }
            }
        }
        if errors.is_empty() {
            return (0, 0.0, 0.0);
        }
        errors.sort_by(f64::total_cmp);
        let rms = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt();
        (errors.len(), rms, errors[errors.len() - 1])
    }

    /// The camera matrix the tracker projects with.
    #[must_use]
    pub fn camera_matrix(&self) -> &Mat {
        &self.k_matrix
    }

    #[must_use]
    pub fn map_size(&self) -> usize {
        self.points.len()
    }

    #[must_use]
    pub fn keyframes(&self) -> &[Keyframe] {
        &self.keyframes
    }

    /// Keyframes evicted from the local map, oldest first.
    #[must_use]
    pub fn history(&self) -> &[Keyframe] {
        &self.history
    }

    /// Relative measurements that close loops, for the pose graph.
    #[must_use]
    pub fn loop_closures(&self) -> &[RelativeMeasurement] {
        &self.loop_closures
    }

    /// Record a loop closure, e.g. from a simulator or an external place
    /// recognition front end.
    pub fn add_loop_closure(&mut self, measurement: RelativeMeasurement) {
        self.loop_closures.push(measurement);
    }

    /// Mutable access, for callers that adjust the map (an optimizer writing
    /// results back, a simulator injecting ground truth).
    pub fn keyframes_mut(&mut self) -> &mut [Keyframe] {
        &mut self.keyframes
    }

    pub fn map_points(&self) -> impl Iterator<Item = &MapPoint> {
        self.points.values()
    }

    /// Landmark positions, ready to be handed to the optimizer as point vertices.
    #[must_use]
    pub fn landmarks(&self) -> Vec<[f64; 3]> {
        self.points.values().map(|p| p.position).collect()
    }

    /// `T_wc` of the latest frame with a pose.
    #[must_use]
    pub fn world_from_camera(&self) -> Option<ManifoldW<SE3>> {
        self.pose
    }

    pub fn set_motion_scale_hint(&mut self, hint: Option<f64>) {
        self.config.motion_scale_hint = hint;
    }

    /// Take the result of a map optimization: new keyframe poses, new landmark
    /// positions.
    ///
    /// The current pose lives outside the optimized set, so it is carried along
    /// by the same correction that the nearest keyframe received; otherwise the
    /// tracker would jump on the next frame.
    pub fn apply_map_optimization(
        &mut self,
        keyframe_poses: &HashMap<u64, ManifoldW<SE3>>,
        landmarks: &HashMap<usize, [f64; 3]>,
    ) {
        // Remember the pre-optimization keyframe poses: the current pose lives
        // outside the optimized set, so it is carried along by the same
        // world-frame correction the newest keyframe received.
        let old_poses: HashMap<u64, ManifoldW<SE3>> = self
            .keyframes
            .iter()
            .map(|kf| (kf.frame_id, kf.pose))
            .collect();
        for keyframe in &mut self.keyframes {
            if let Some(pose) = keyframe_poses.get(&keyframe.frame_id) {
                keyframe.pose = *pose;
            }
        }
        for keyframe in &mut self.history {
            if let Some(pose) = keyframe_poses.get(&keyframe.frame_id) {
                keyframe.pose = *pose;
            }
        }
        for (id, position) in landmarks {
            if let Some(point) = self.points.get_mut(id) {
                point.position = *position;
            }
        }

        // World-frame correction applied by the optimizer to the newest local
        // keyframe: `T_wc_new * T_wc_old^-1`. A correction too large for one
        // frame of motion means the map moved rather than the estimate being
        // refined, and carrying it into the current pose would fling the
        // trajectory: let the next PnP re-fit.
        let correction = self.keyframes.iter().rev().find_map(|kf| {
            let optimized = keyframe_poses.get(&kf.frame_id)?;
            let before = old_poses.get(&kf.frame_id)?;
            let before_inverse = before.as_inner().try_inverse()?;
            Some(ManifoldW::<SE3>::na_new(
                *optimized.as_inner() * before_inverse,
            ))
        });
        if let (Some(correction), Some(pose)) = (correction, self.pose) {
            let corrected = ManifoldW::<SE3>::na_new(*correction.as_inner() * *pose.as_inner());
            if self.motion_is_plausible(pose, corrected) {
                self.pose = Some(corrected);
            }
        }
        if std::env::var_os("TRACKER_DBG").is_some() {
            let t = self.pose.map(|p| translation(&p));
            eprintln!(
                "[opt] correction_t={:?} pose_after={t:?} median_depth={:?}",
                correction.map(|c| translation(&c).norm()),
                self.median_depth()
            );
        }
        self.speed = None;
    }

    /// Track one frame; the map, keyframes and statistics are updated in place.
    pub fn process(&mut self, features: &FrameFeatures) -> Result<TrackResult> {
        self.process_with_image(features, None)
    }

    /// Track one frame, with the image available for optical-flow
    /// association. Passing `None` behaves exactly like [`Self::process`].
    pub fn process_with_image(
        &mut self,
        features: &FrameFeatures,
        image: Option<&Mat>,
    ) -> Result<TrackResult> {
        let frame_id = self.frame_id;
        self.frame_id += 1;
        self.stats.frames += 1;
        // TEMP DEBUG (env-gated): which branch moved the pose, and by how much.
        let dbg_prev_pose = self.pose;
        let dbg_on = std::env::var_os("TRACKER_DBG").is_some();

        let mut new_points = 0;
        let mut keyframe = None;
        let mut visible = 0;
        let mut tracked = 0;
        let mut matched = 0;
        let mut branch = "init";

        let status = if self.pose.is_none() {
            // World frame is anchored at the first camera.
            self.pose = Some(identity_pose());
            self.pending = None;
            keyframe = self.insert_keyframe_if_needed(features, 0, 0)?;
            TrackStatus::Initialising
        } else if let Some(track) = self.track_by_map(features, image)? {
            // A PnP pose is already map-consistent: no relative measurement.
            branch = "pnp";
            self.two_view_chain.push(None);
            (visible, matched, tracked) = (track.visible, track.matched, track.inliers);
            self.commit_pose(track.pose);
            self.stats.map_tracks += 1;
            self.stats.tracked_frames += 1;
            let (point_ids, depths, created) = self.grow_map(features, &track);
            new_points = created;
            self.pending = Some((point_ids, depths));
            keyframe = self.insert_keyframe_if_needed(features, visible, tracked)?;
            TrackStatus::Tracked
        } else if let Some(track) = self.relocalise(features)? {
            // Global keyframe matching recovered the pose after the local map
            // slipped out of view. Tried before the two-view bootstrap: once a
            // map exists it is the only source with a consistent scale, so this
            // is what lets PnP take over as soon as the first landmarks appear.
            branch = "relocalise";
            self.two_view_chain.push(None);
            (visible, matched, tracked) = (track.visible, track.matched, track.inliers);
            self.commit_pose(track.pose);
            self.stats.map_tracks += 1;
            self.stats.tracked_frames += 1;
            if image.is_some() {
                self.prev_landmarks = track
                    .point_ids
                    .iter()
                    .enumerate()
                    .filter_map(|(kp_idx, &id)| {
                        if id == NO_POINT {
                            return None;
                        }
                        let pt = features.keypoints.get(kp_idx).ok()?.pt();
                        Some((id, [f64::from(pt.x), f64::from(pt.y)]))
                    })
                    .collect();
            }
            let (point_ids, depths, created) = self.grow_map(features, &track);
            new_points = created;
            self.pending = Some((point_ids, depths));
            keyframe = self.insert_keyframe_if_needed(features, visible, tracked)?;
            TrackStatus::Tracked
        } else if self.points.is_empty()
            && let Some((pose, increment, point_ids, depths, created)) =
                self.try_initialize(features)?
        {
            // The map is seeded from the anchor keyframe with a well-conditioned
            // baseline; from here on the pose comes from PnP or relocalisation
            // only, so the map stays anchored to the scale fixed here.
            branch = "bootstrap";
            self.two_view_chain.clear();
            self.two_view_chain.push(Some(increment));
            self.commit_pose(pose);
            // The init baseline spans many frames, so its increment is not a
            // per-frame velocity: predicting with it would put the association
            // window a whole baseline ahead of every landmark. Hold the pose
            // until PnP supplies a real velocity.
            self.speed = None;
            self.stats.relocalised_frames += 1;
            new_points = created;
            if image.is_some() {
                self.prev_landmarks = point_ids
                    .iter()
                    .enumerate()
                    .filter_map(|(kp_idx, &id)| {
                        if id == NO_POINT {
                            return None;
                        }
                        let pt = features.keypoints.get(kp_idx).ok()?.pt();
                        Some((id, [f64::from(pt.x), f64::from(pt.y)]))
                    })
                    .collect();
            }
            self.pending = Some((point_ids, depths));
            // Force the keyframe: it carries the landmarks the map was just
            // seeded with, and it is the reference the next frames track.
            keyframe = self.insert_keyframe(features)?;
            TrackStatus::Relocalising
        } else {
            branch = if self.points.is_empty() {
                "init_wait"
            } else {
                "lost"
            };
            self.pending = None;
            self.two_view_chain.push(None);
            self.stats.lost_frames += 1;
            TrackStatus::Lost
        };

        // Keep the flow chain in sync: the stored landmark pixels belong to
        // the frame that produced them, so the image is only advanced
        // when a pose was actually recovered.
        if image.is_some() && matches!(status, TrackStatus::Tracked | TrackStatus::Relocalising) {
            self.prev_image = image.cloned();
        }

        self.stats.triangulated_points += new_points as u64;
        self.stats.mean_speed = self.stats.path_length / self.stats.frames.max(1) as f64;

        if dbg_on {
            let step = match (dbg_prev_pose, self.pose) {
                (Some(a), Some(b)) => (translation(&a) - translation(&b)).norm(),
                _ => 0.0,
            };
            let depth = self.median_depth();
            let mut radii: Vec<f64> = self
                .points
                .values()
                .filter(|p| !p.bad)
                .map(|p| p.position[0].hypot(p.position[1]).hypot(p.position[2]))
                .collect();
            radii.sort_by(f64::total_cmp);
            let median_radius = radii.get(radii.len() / 2).copied();
            let ref_kf = self
                .reference_keyframe
                .and_then(|i| self.keyframes.get(i))
                .map(|kf| (kf.frame_id, kf.tracked_points()));
            eprintln!(
                "[track] frame={frame_id} branch={branch} step={step:.3} median_depth={depth:?} median_radius={median_radius:?} tracked={tracked} visible={visible} speed_t={:?} ref_kf={ref_kf:?}",
                self.speed
                    .map(|s| (translation(&s).norm() * 1000.0).round() / 1000.0),
            );
        }

        Ok(TrackResult {
            frame_id,
            pose: self.pose,
            status,
            visible,
            tracked,
            matched_points: matched,
            new_points,
            keyframe,
        })
    }

    /// Landmark association by optical flow (when images are available) or by
    /// projection under the constant-velocity pose prediction, then PnP RANSAC
    /// and motion-only refinement.
    fn track_by_map(
        &mut self,
        features: &FrameFeatures,
        image: Option<&Mat>,
    ) -> Result<Option<Tracking>> {
        let rows = descriptor_rows(&features.descriptors);
        if rows.is_empty() {
            return Ok(None);
        }

        let predicted = self.predict_pose();

        let mut visible = 0;
        for point in self.points.values().filter(|p| !p.bad) {
            if let Some((u, v, depth)) = self.project_point(predicted, &point.position)
                && (self.config.min_depth..self.config.max_depth).contains(&depth)
                && in_frame(u, v, features.width, features.height)
            {
                visible += 1;
            }
        }

        // Optical-flow association first: landmarks tracked in the previous
        // frame are followed into this one by dense flow. This keeps their ids
        // across frames instead of re-matching ORB descriptors, which on this
        // data are barely more discriminative than a nearby keypoint.
        let mut flow_corr: Vec<(usize, usize, [f64; 3], [f64; 2])> = Vec::new();
        if let (Some(prev_image), Some(image)) = (&self.prev_image, image)
            && !self.prev_landmarks.is_empty()
        {
            // The dense flow is an in-out array: it must be allocated with the
            // image size and CV_32FC2 before the call.
            let mut flow = Mat::new_rows_cols_with_default(
                features.height as i32,
                features.width as i32,
                opencv::core::CV_32FC2,
                opencv::core::Scalar::all(0.0),
            )
            .unwrap_or_default();
            let rlof =
                opencv::optflow::calc_optical_flow_dense_rlof_def(prev_image, image, &mut flow);
            if std::env::var_os("TRACKER_DBG").is_some() {
                eprintln!(
                    "[flow] rlof ok={} err={:?} size={}x{} type={}",
                    rlof.is_ok(),
                    rlof.as_ref().err(),
                    flow.cols(),
                    flow.rows(),
                    flow.typ()
                );
            }
            if rlof.is_ok() {
                let (cols, rows_n) = (flow.cols(), flow.rows());
                for &(id, [u, v]) in &self.prev_landmarks {
                    let Some(point) = self.points.get(&id) else {
                        continue;
                    };
                    if point.bad {
                        continue;
                    }
                    let (x, y) = (u.round() as i32, v.round() as i32);
                    if x < 0 || y < 0 || x >= cols || y >= rows_n {
                        continue;
                    }
                    let Ok(f) = flow.at_2d::<opencv::core::Vec2f>(y, x) else {
                        continue;
                    };
                    let [dx, dy] = f.0;
                    flow_corr.push((
                        usize::MAX,
                        id,
                        point.position,
                        [u + f64::from(dx), v + f64::from(dy)],
                    ));
                }
            }
        }

        if std::env::var_os("TRACKER_DBG").is_some() {
            eprintln!(
                "[flow] frame={} prev_image={} image={} prev_landmarks={} flow_corr={}",
                self.frame_id,
                self.prev_image.is_some(),
                image.is_some(),
                self.prev_landmarks.len(),
                flow_corr.len()
            );
        }

        let mut empty_ids: Vec<usize> = Vec::new();
        let using_flow = flow_corr.len() >= self.config.min_pnp_points;
        // Every landmark the flow followed, inliers or not: the next frame's
        // flow chain must not shrink to whatever PnP happened to keep.
        let flow_tracked: Vec<(usize, [f64; 2])> = flow_corr.iter().map(|c| (c.1, c.3)).collect();
        let corr: Vec<(usize, usize, [f64; 3], [f64; 2])> = if using_flow {
            flow_corr
        } else {
            let grid = KeypointGrid::new(&features.keypoints, self.config.search_radius);
            // One keypoint per landmark, assigned greedily by descriptor
            // distance. Only keypoints at the octave the landmark's depth
            // predicts are considered: an ORB descriptor is only comparable
            // across views at the same image scale.
            let mut best_for_kp: Vec<Option<(usize, f32)>> = vec![None; features.keypoints.len()];
            for point in self.points.values().filter(|p| !p.bad) {
                let Some((u, v, depth)) = self.project_point(predicted, &point.position) else {
                    continue;
                };
                if !(self.config.min_depth..self.config.max_depth).contains(&depth) {
                    continue;
                }
                if !in_frame(u, v, features.width, features.height) {
                    continue;
                }
                let predicted_octave = point.predicted_octave(depth);
                let (mut best, mut second) = (f32::MAX, f32::MAX);
                let mut best_idx = usize::MAX;
                let mut any_candidate = false;
                for kp_idx in grid.candidates(u, v) {
                    let (Ok(kp), Some(row)) = (
                        features.keypoints.get(kp_idx as usize),
                        rows.get(kp_idx as usize),
                    ) else {
                        continue;
                    };
                    any_candidate = true;
                    if (kp.octave() - predicted_octave).abs() > 1 {
                        continue;
                    }
                    let dist = hamming(&point.descriptor, row) as f32;
                    if dist < best {
                        second = best;
                        best = dist;
                        best_idx = kp_idx as usize;
                    } else if dist < second {
                        second = dist;
                    }
                }
                if best_idx == usize::MAX {
                    // Nothing within the search radius: a landmark that
                    // projects into empty image space is junk, not a
                    // feature we lost. An octave mismatch is not evidence
                    // of junk, so it is not counted as a miss.
                    if !any_candidate {
                        empty_ids.push(point.id);
                    }
                    continue;
                }
                if best >= self.config.association_ratio * second {
                    continue;
                }
                let Ok(kp) = features.keypoints.get(best_idx) else {
                    continue;
                };
                if distance(kp.pt(), (u, v)) > self.config.search_radius {
                    continue;
                }
                match best_for_kp[best_idx] {
                    Some((_, d)) if d <= best => {}
                    _ => best_for_kp[best_idx] = Some((point.id, best)),
                }
            }

            // (keypoint index, landmark, world point, pixel)
            let mut corr: Vec<(usize, usize, [f64; 3], [f64; 2])> = Vec::new();
            for (kp_idx, slot) in best_for_kp.iter().enumerate() {
                let Some((id, _)) = slot else {
                    continue;
                };
                let Some(point) = self.points.get(id) else {
                    continue;
                };
                let Ok(kp) = features.keypoints.get(kp_idx) else {
                    continue;
                };
                let pt = kp.pt();
                corr.push((
                    kp_idx,
                    *id,
                    point.position,
                    [f64::from(pt.x), f64::from(pt.y)],
                ));
            }
            corr
        };
        for id in &empty_ids {
            if let Some(point) = self.points.get_mut(id) {
                point.consecutive_misses += 1;
            }
        }

        let matched = corr.len();
        if std::env::var_os("TRACKER_DBG").is_some() {
            // Reprojection error of the associations under the current pose,
            // before PnP: a correct association is a few pixels off at most.
            let pose = self.pose.unwrap_or_else(identity_pose);
            let mut errs: Vec<f64> = corr
                .iter()
                .map(|(_, _, world, pixel)| self.reprojection_error(&pose, world, pixel))
                .collect();
            errs.sort_by(f64::total_cmp);
            let q = |f: f64| {
                if errs.is_empty() {
                    0.0
                } else {
                    errs[((errs.len() - 1) as f64 * f) as usize]
                }
            };
            eprintln!(
                "[assoc] frame={} corr={} err_p50={:.1} p90={:.1} p99={:.1} max={:.1}",
                self.frame_id,
                errs.len(),
                q(0.5),
                q(0.9),
                q(0.99),
                q(1.0)
            );
        }
        if matched < self.config.min_pnp_points {
            if std::env::var_os("TRACKER_DBG").is_some() {
                eprintln!(
                    "[pnp] frame={} matched={} visible={} -> too few",
                    self.frame_id, matched, visible
                );
            }
            return Ok(None);
        }

        // Keep the PnP cost flat on long sequences: subsample deterministically.
        let step = matched.div_ceil(self.config.max_pnp_correspondences).max(1);
        let subset: Vec<&(usize, usize, [f64; 3], [f64; 2])> = corr.iter().step_by(step).collect();
        let points3d: Vec<[f64; 3]> = subset.iter().map(|c| c.2).collect();
        let points2d: Vec<[f64; 2]> = subset.iter().map(|c| c.3).collect();

        let pnp = self.solve_pnp(&points3d, &points2d, Some(predicted))?;
        let dbg_on = std::env::var_os("TRACKER_DBG").is_some();
        let Some((pose, inliers)) = pnp else {
            if dbg_on {
                eprintln!(
                    "[pnp] frame={} matched={} visible={} -> no pose",
                    self.frame_id, matched, visible
                );
            }
            return Ok(None);
        };
        let min_support = self.config.min_pnp_points.max(matched / 10);
        if inliers.len() < min_support {
            if dbg_on {
                eprintln!(
                    "[pnp] frame={} matched={} inliers={} support_min={} -> rejected",
                    self.frame_id,
                    matched,
                    inliers.len(),
                    min_support
                );
            }
            return Ok(None);
        }
        // A pose that jumps is worse than no pose: once the map slips out of
        // view, PnP will happily fit a few wrong correspondences and run away.
        if let Some(previous) = self.pose
            && !self.motion_is_plausible(previous, pose)
        {
            if dbg_on {
                eprintln!(
                    "[pnp] frame={} matched={} inliers={} -> implausible pose rejected",
                    self.frame_id,
                    matched,
                    inliers.len()
                );
            }
            self.stats.rejected_poses += 1;
            return Ok(None);
        }
        if dbg_on {
            eprintln!(
                "[pnp] frame={} matched={} inliers={} step={:.3}",
                self.frame_id,
                matched,
                inliers.len(),
                self.pose
                    .map_or(0.0, |p| (translation(&p) - translation(&pose)).norm())
            );
        }

        // Refine on the RANSAC inliers, then re-check the reprojection distance.
        let inlier_ids: Vec<usize> = inliers.iter().map(|&i| subset[i].1).collect();
        let mut inlier3d: Vec<[f64; 3]> = inliers.iter().map(|&i| points3d[i]).collect();
        let inlier2d: Vec<[f64; 2]> = inliers.iter().map(|&i| points2d[i]).collect();
        let pnp_pose = pose;
        let pose = refine_motion_only(&self.intr, &pose, &inlier3d, &inlier2d);
        if dbg_on {
            let before = inlier3d
                .iter()
                .zip(&inlier2d)
                .filter(|(p3, p2)| {
                    self.reprojection_error(&pnp_pose, p3, p2) <= self.config.feature_reproj_dist
                })
                .count();
            let after = inlier3d
                .iter()
                .zip(&inlier2d)
                .filter(|(p3, p2)| {
                    self.reprojection_error(&pose, p3, p2) <= self.config.feature_reproj_dist
                })
                .count();
            let cost_before: f64 = inlier3d
                .iter()
                .zip(&inlier2d)
                .map(|(p3, p2)| residual(&self.intr, &pnp_pose, p3, p2).norm_squared())
                .sum();
            let cost_after: f64 = inlier3d
                .iter()
                .zip(&inlier2d)
                .map(|(p3, p2)| residual(&self.intr, &pose, p3, p2).norm_squared())
                .sum();
            eprintln!(
                "[refine] frame={} n={} before_kept={} after_kept={} cost {:.3e}->{:.3e} pose_move={:.3}",
                self.frame_id,
                inlier3d.len(),
                before,
                after,
                cost_before,
                cost_after,
                (translation(&pnp_pose) - translation(&pose)).norm()
            );
            if before < inlier3d.len() / 2 {
                let seed = self.predict_pose();
                let fb = refine_motion_only(&self.intr, &seed, &inlier3d, &inlier2d);
                let fb_kept = inlier3d
                    .iter()
                    .zip(&inlier2d)
                    .filter(|(p3, p2)| {
                        self.reprojection_error(&fb, p3, p2) <= self.config.feature_reproj_dist
                    })
                    .count();
                let fb_cost: f64 = inlier3d
                    .iter()
                    .zip(&inlier2d)
                    .map(|(p3, p2)| residual(&self.intr, &fb, p3, p2).norm_squared())
                    .sum();
                eprintln!(
                    "[refine] frame={} fallback_from_pred: kept={} cost={:.3e} move_from_pnp={:.3}",
                    self.frame_id,
                    fb_kept,
                    fb_cost,
                    (translation(&pnp_pose) - translation(&fb)).norm()
                );
            }
        }

        // Motion-only refinement cannot fix a map built from noisy bootstrap
        // poses, so refine the landmarks against their anchor view too.
        let anchors: Vec<Option<(ManifoldW<SE3>, [f64; 2])>> =
            inlier_ids.iter().map(|&id| self.anchor_for(id)).collect();
        let pose = if self.config.refine_landmarks {
            self.refine_pose_and_landmarks(&pose, &mut inlier3d, &inlier2d, &anchors)
        } else {
            pose
        };

        let mut point_ids = vec![NO_POINT; features.keypoints.len()];
        let mut depths = vec![f64::INFINITY; features.keypoints.len()];
        let mut kept = 0;
        let mut flow_landmarks: Vec<(usize, [f64; 2])> = Vec::new();
        for (slot, &i) in inliers.iter().enumerate() {
            let (kp_idx, id, ..) = *subset[i];
            let err = self.reprojection_error(&pose, &inlier3d[slot], &points2d[i]);
            if err > self.config.feature_reproj_dist {
                continue;
            }
            // Store the refined landmark: the map must stay consistent with the
            // poses that PnP produced, or it drifts apart frame by frame.
            if let Some(point) = self.points.get_mut(&id) {
                point.position = inlier3d[slot];
            }
            // Optical-flow correspondences have no keypoint index; they only
            // feed the next frame's flow, not this keyframe.
            if kp_idx != usize::MAX {
                point_ids[kp_idx] = id;
                depths[kp_idx] = self
                    .project_point(pose, &inlier3d[slot])
                    .map_or(f64::INFINITY, |(_, _, d)| d);
            }
            flow_landmarks.push((id, points2d[i]));
            kept += 1;
        }
        let needed = self.config.min_pnp_points.max(inliers.len() / 2);
        if kept < needed {
            if dbg_on {
                eprintln!(
                    "[pnp] frame={} matched={} inliers={} kept={} needed={} -> rejected",
                    self.frame_id,
                    matched,
                    inliers.len(),
                    kept,
                    needed
                );
            }
            return Ok(None);
        }
        if image.is_some() {
            self.prev_landmarks = if using_flow {
                flow_tracked
            } else {
                flow_landmarks
            };
        }

        Ok(Some(Tracking {
            pose,
            point_ids,
            depths,
            visible,
            matched,
            inliers: kept,
        }))
    }

    /// Recover the pose after tracking loss by matching the frame against the
    /// retained keyframes and running PnP on the landmarks those keyframes own.
    /// The match is global, so it works when the local map has slipped out of
    /// view and projection association finds nothing.
    fn relocalise(&self, features: &FrameFeatures) -> Result<Option<Tracking>> {
        let rows = descriptor_rows(&features.descriptors);
        if rows.is_empty() || self.keyframes.is_empty() {
            return Ok(None);
        }
        let ratio = self.config.match_config.ratio_threshold;

        // Best keyframe by the number of reprojection-consistent inliers.
        let mut best: Option<(usize, Tracking)> = None;
        let dbg_on = std::env::var_os("TRACKER_DBG").is_some();
        for keyframe in &self.keyframes {
            if descriptor_rows(&keyframe.features.descriptors).is_empty()
                || !keyframe.point_ids.iter().any(|&id| id != NO_POINT)
            {
                continue;
            }
            let Ok(mut matcher) = features2d::BFMatcher::create(NORM_HAMMING, false) else {
                continue;
            };
            if matcher.add(&keyframe.features.descriptors).is_err() {
                continue;
            }
            let mut knn = Vector::<Vector<DMatch>>::new();
            if matcher
                .knn_match_def(&features.descriptors, &mut knn, 2)
                .is_err()
            {
                continue;
            }

            // One keypoint per landmark: the same 3-D point matched by two
            // keypoints at different pixels cannot be explained by any pose.
            let mut best_match: std::collections::HashMap<usize, (f32, usize, [f64; 2])> =
                std::collections::HashMap::new();
            for kp_idx in 0..features.keypoints.len() {
                let Ok(pair) = knn.get(kp_idx) else { continue };
                if pair.len() < 2 {
                    continue;
                }
                let (Ok(m1), Ok(m2)) = (pair.get(0), pair.get(1)) else {
                    continue;
                };
                if m1.distance >= ratio * m2.distance {
                    continue;
                }
                let Some(&id) = keyframe.point_ids.get(m1.train_idx as usize) else {
                    continue;
                };
                if id == NO_POINT {
                    continue;
                }
                let Some(point) = self.points.get(&id) else {
                    continue;
                };
                if point.bad {
                    continue;
                }
                let Ok(kp) = features.keypoints.get(kp_idx) else {
                    continue;
                };
                let pt = kp.pt();
                let pixel = [f64::from(pt.x), f64::from(pt.y)];
                match best_match.get(&id) {
                    Some(&(best, _, _)) if best <= m1.distance => {}
                    _ => {
                        best_match.insert(id, (m1.distance, kp_idx, pixel));
                    }
                }
            }
            let corr: Vec<(usize, usize, [f64; 3], [f64; 2])> = best_match
                .into_iter()
                .filter_map(|(id, (_, kp_idx, pixel))| {
                    Some((kp_idx, id, self.points.get(&id)?.position, pixel))
                })
                .collect();
            let mapped = keyframe
                .point_ids
                .iter()
                .filter(|&&id| id != NO_POINT)
                .count();
            if corr.len() < self.config.min_pnp_points {
                if dbg_on {
                    eprintln!(
                        "[reloc] frame={} kf={} mapped={} corr={} -> too few",
                        self.frame_id,
                        keyframe.frame_id,
                        mapped,
                        corr.len()
                    );
                }
                continue;
            }

            let step = corr
                .len()
                .div_ceil(self.config.max_pnp_correspondences)
                .max(1);
            let subset: Vec<&(usize, usize, [f64; 3], [f64; 2])> =
                corr.iter().step_by(step).collect();
            let points3d: Vec<[f64; 3]> = subset.iter().map(|c| c.2).collect();
            let points2d: Vec<[f64; 2]> = subset.iter().map(|c| c.3).collect();
            let pnp = self.solve_pnp(&points3d, &points2d, Some(keyframe.pose))?;
            let Some((pose, inliers)) = pnp else {
                if dbg_on {
                    eprintln!(
                        "[reloc] frame={} kf={} mapped={} corr={} -> pnp failed",
                        self.frame_id,
                        keyframe.frame_id,
                        mapped,
                        corr.len()
                    );
                }
                continue;
            };
            let inlier3d: Vec<[f64; 3]> = inliers.iter().map(|&i| points3d[i]).collect();
            let inlier2d: Vec<[f64; 2]> = inliers.iter().map(|&i| points2d[i]).collect();
            let pose = refine_motion_only(&self.intr, &pose, &inlier3d, &inlier2d);
            if let Some(previous) = self.pose
                && !self.motion_is_plausible(previous, pose)
            {
                if dbg_on {
                    eprintln!(
                        "[reloc] frame={} kf={} corr={} inliers={} -> implausible pose rejected",
                        self.frame_id,
                        keyframe.frame_id,
                        corr.len(),
                        inliers.len()
                    );
                }
                continue;
            }

            let mut ids = Vec::new();
            for &i in &inliers {
                let (kp_idx, id, world, pixel) = *subset[i];
                if self.reprojection_error(&pose, &world, &pixel) <= self.config.feature_reproj_dist
                {
                    ids.push((kp_idx, id));
                }
            }
            let needed = self.config.min_pnp_points.max(inliers.len() / 2);
            if ids.len() < needed {
                if dbg_on {
                    eprintln!(
                        "[reloc] frame={} kf={} corr={} inliers={} kept={} needed={} -> rejected",
                        self.frame_id,
                        keyframe.frame_id,
                        corr.len(),
                        inliers.len(),
                        ids.len(),
                        needed
                    );
                }
                continue;
            }
            let matched = corr.len();
            let kept = ids.len();
            if dbg_on {
                eprintln!(
                    "[reloc] frame={} kf={} corr={} inliers={} kept={} step={:.3}",
                    self.frame_id,
                    keyframe.frame_id,
                    corr.len(),
                    inliers.len(),
                    kept,
                    self.pose
                        .map_or(0.0, |p| (translation(&p) - translation(&pose)).norm())
                );
            }
            if best.as_ref().is_none_or(|(n, _)| kept > *n) {
                let mut point_ids = vec![NO_POINT; features.keypoints.len()];
                let mut depths = vec![f64::INFINITY; features.keypoints.len()];
                for (kp_idx, id) in ids {
                    point_ids[kp_idx] = id;
                    depths[kp_idx] = self
                        .points
                        .get(&id)
                        .and_then(|point| self.project_point(pose, &point.position))
                        .map_or(f64::INFINITY, |(_, _, depth)| depth);
                }
                let visible = self
                    .points
                    .values()
                    .filter(|point| !point.bad)
                    .filter(|point| {
                        self.project_point(pose, &point.position)
                            .is_some_and(|(u, v, depth)| {
                                (self.config.min_depth..self.config.max_depth).contains(&depth)
                                    && in_frame(u, v, features.width, features.height)
                            })
                    })
                    .count();
                best = Some((
                    kept,
                    Tracking {
                        pose,
                        point_ids,
                        depths,
                        visible,
                        matched,
                        inliers: kept,
                    },
                ));
            }
        }

        Ok(best.map(|(_, track)| track))
    }

    /// Match a freshly inserted keyframe against the retained history: a revisit
    /// that PnP can solve is a loop closure, and the observed relative pose is
    /// the measurement the pose graph needs to pull the accumulated drift back.
    fn detect_loops(&mut self, keyframe_idx: usize) {
        let Some(current) = self.keyframes.get(keyframe_idx) else {
            return;
        };
        if self.history.is_empty() {
            return;
        }
        if descriptor_rows(&current.features.descriptors).is_empty() {
            return;
        }
        let Some(depth) = self.median_depth() else {
            return;
        };
        let baseline_limit = self.config.loop_max_baseline_ratio * depth;
        let ratio = self.config.match_config.ratio_threshold;
        let mut found: Vec<RelativeMeasurement> = Vec::new();
        for old in &self.history {
            // A revisit must be near in the current map, which keeps the global
            // descriptor matching from running over the whole history.
            if (translation(&old.pose) - translation(&current.pose)).norm() > 4.0 * baseline_limit {
                continue;
            }
            if descriptor_rows(&old.features.descriptors).is_empty() {
                continue;
            }
            let Ok(mut matcher) = features2d::BFMatcher::create(NORM_HAMMING, false) else {
                continue;
            };
            if matcher.add(&old.features.descriptors).is_err() {
                continue;
            }
            let mut knn = Vector::<Vector<DMatch>>::new();
            if matcher
                .knn_match_def(&current.features.descriptors, &mut knn, 2)
                .is_err()
            {
                continue;
            }

            let mut points3d: Vec<[f64; 3]> = Vec::new();
            let mut points2d: Vec<[f64; 2]> = Vec::new();
            for kp_idx in 0..current.features.keypoints.len() {
                let Ok(pair) = knn.get(kp_idx) else { continue };
                if pair.len() < 2 {
                    continue;
                }
                let (Ok(m1), Ok(m2)) = (pair.get(0), pair.get(1)) else {
                    continue;
                };
                if m1.distance >= ratio * m2.distance {
                    continue;
                }
                let Some(&id) = old.point_ids.get(m1.train_idx as usize) else {
                    continue;
                };
                if id == NO_POINT {
                    continue;
                }
                let Some(point) = self.points.get(&id) else {
                    continue;
                };
                if point.bad {
                    continue;
                }
                let Ok(kp) = current.features.keypoints.get(kp_idx) else {
                    continue;
                };
                // Express the landmark in the old keyframe's own frame, so PnP
                // measures the relative pose instead of re-reading the drifted
                // world positions.
                let cam = world_point_in_camera(old.pose, &point.position);
                let pt = kp.pt();
                points3d.push([cam[0], cam[1], cam[2]]);
                points2d.push([f64::from(pt.x), f64::from(pt.y)]);
            }
            let dbg_on = std::env::var_os("TRACKER_DBG").is_some();
            if points3d.len() < self.config.min_loop_inliers {
                if dbg_on {
                    eprintln!(
                        "[loop] current_kf={} old_kf={} corr={} -> too few",
                        current.frame_id,
                        old.frame_id,
                        points3d.len()
                    );
                }
                continue;
            }
            let seed = old
                .pose
                .as_inner()
                .try_inverse()
                .map(|inv| ManifoldW::<SE3>::na_new(inv * *current.pose.as_inner()));
            let Ok(Some((pose_wc, inliers))) = self.solve_pnp(&points3d, &points2d, seed) else {
                if dbg_on {
                    eprintln!(
                        "[loop] current_kf={} old_kf={} corr={} -> pnp failed",
                        current.frame_id,
                        old.frame_id,
                        points3d.len()
                    );
                }
                continue;
            };
            if dbg_on {
                let baseline = pose_wc.as_inner().try_inverse().map_or(f64::NAN, |inv| {
                    translation(&ManifoldW::<SE3>::na_new(inv)).norm()
                });
                eprintln!(
                    "[loop] current_kf={} old_kf={} corr={} inliers={} baseline={:.3} limit={:.3}",
                    current.frame_id,
                    old.frame_id,
                    points3d.len(),
                    inliers.len(),
                    baseline,
                    baseline_limit
                );
            }
            if inliers.len() < self.config.min_loop_inliers {
                continue;
            }
            // `solve_pnp` inverted the raw PnP solution, which is already the
            // relative transform `old_camera -> current_camera` because the
            // object points were expressed in the old keyframe's frame.
            let Some(transform) = pose_wc.as_inner().try_inverse() else {
                continue;
            };
            let transform = ManifoldW::<SE3>::na_new(transform);
            // A closure connects two views that actually revisit each other, not
            // any pair that happens to share landmarks.
            if translation(&transform).norm() > baseline_limit {
                continue;
            }
            found.push(RelativeMeasurement {
                from_keyframe: old.frame_id,
                to_keyframe: current.frame_id,
                transform,
                map_derived: false,
            });
        }
        for candidate in found {
            if let Some(slot) = self
                .loop_closures
                .iter_mut()
                .find(|m| m.from_keyframe == candidate.from_keyframe)
            {
                if translation(&slot.transform).norm() <= translation(&candidate.transform).norm() {
                    continue;
                }
                *slot = candidate;
            } else {
                self.loop_closures.push(candidate);
            }
        }
    }

    /// `solvePnPRansac` on the correspondences; returns the pose and the inlier
    /// indices into the input arrays.
    ///
    /// OpenCV's RANSAC occasionally returns a pose whose declared inliers do
    /// not reproject (its iterative refinement diverges on some frames), so the
    /// result is checked and, if needed, re-refined from `seed` before being
    /// trusted.
    fn solve_pnp(
        &self,
        points3d: &[[f64; 3]],
        points2d: &[[f64; 2]],
        seed: Option<ManifoldW<SE3>>,
    ) -> Result<Option<(ManifoldW<SE3>, Vec<usize>)>> {
        let object_points =
            Vector::<Point3d>::from_iter(points3d.iter().map(|p| Point3d::new(p[0], p[1], p[2])));
        let image_points = Vector::<Point2f>::from_iter(
            points2d
                .iter()
                .map(|p| Point2f::new(p[0] as f32, p[1] as f32)),
        );

        let mut rvec = Mat::default();
        let mut tvec = Mat::default();
        let mut inlier_mask = Mat::default();
        let ok = calib3d::solve_pnp_ransac(
            &object_points,
            &image_points,
            &self.k_matrix,
            &Mat::default(),
            &mut rvec,
            &mut tvec,
            false,
            self.config.pnp_iterations,
            self.config.pnp_reproj_threshold as f32,
            self.config.pnp_confidence,
            &mut inlier_mask,
            calib3d::SOLVEPNP_ITERATIVE,
        )?;

        let inliers = read_inlier_mask(&inlier_mask, points3d.len());
        if !ok || inliers.len() < self.config.min_pnp_points {
            if std::env::var_os("TRACKER_DBG").is_some() {
                eprintln!(
                    "[solve_pnp] frame={} n={} ok={} inliers={} -> too few",
                    self.frame_id,
                    points3d.len(),
                    ok,
                    inliers.len()
                );
            }
            return Ok(None);
        }

        let mut rmat = Mat::default();
        calib3d::rodrigues_def(&rvec, &mut rmat)?;
        let pose = self.wc_from_pnp(&rmat, &tvec)?;

        let good_count = |candidate: &ManifoldW<SE3>| {
            inliers
                .iter()
                .filter(|&&i| {
                    self.reprojection_error(candidate, &points3d[i], &points2d[i])
                        <= self.config.feature_reproj_dist
                })
                .count()
        };
        let needed = self.config.min_pnp_points.max(inliers.len() / 2);
        if good_count(&pose) < needed {
            if std::env::var_os("TRACKER_DBG").is_some() {
                eprintln!(
                    "[solve_pnp] frame={} n={} inliers={} good={} needed={} -> refine fallback seed={}",
                    self.frame_id,
                    points3d.len(),
                    inliers.len(),
                    good_count(&pose),
                    needed,
                    seed.is_some()
                );
            }
            let Some(seed) = seed else {
                return Ok(None);
            };
            let in3: Vec<[f64; 3]> = inliers.iter().map(|&i| points3d[i]).collect();
            let in2: Vec<[f64; 2]> = inliers.iter().map(|&i| points2d[i]).collect();
            let recovered = refine_motion_only(&self.intr, &seed, &in3, &in2);
            if std::env::var_os("TRACKER_DBG").is_some() {
                eprintln!(
                    "[solve_pnp] frame={} recovered_good={} needed={}",
                    self.frame_id,
                    good_count(&recovered),
                    needed
                );
            }
            if good_count(&recovered) < needed {
                return Ok(None);
            }
            return Ok(Some((recovered, inliers)));
        }
        if std::env::var_os("TRACKER_DBG").is_some() {
            eprintln!(
                "[solve_pnp] frame={} n={} inliers={} good={} -> ok",
                self.frame_id,
                points3d.len(),
                inliers.len(),
                good_count(&pose)
            );
        }
        Ok(Some((pose, inliers)))
    }

    /// Is the motion from `previous` to `next` physically plausible for one
    /// frame of a hand-held or mounted camera?
    fn motion_is_plausible(&self, previous: ManifoldW<SE3>, next: ManifoldW<SE3>) -> bool {
        let rotation = (previous.as_inner().fixed_view::<3, 3>(0, 0).to_owned()
            - next.as_inner().fixed_view::<3, 3>(0, 0).to_owned())
        .norm();
        // Small-angle: ||R1 - R2||_F is 2*sin(theta/2).
        let angle = rotation * 0.5_f64.sqrt();
        if angle > self.config.max_frame_rotation {
            return false;
        }
        let step = (translation(&previous) - translation(&next)).norm();
        // The depth term allows a larger jump at greater scene depth, while the
        // speed term keeps a fast but consistent motion (e.g. a synthetic test
        // or a fast pan) from being rejected by a small scene.
        let speed_limit = self
            .speed
            .map_or(0.0, |speed| translation(&speed).norm() * 5.0);
        let depth_limit = match self.median_depth() {
            Some(depth) => self.config.max_frame_translation * depth,
            None => f64::INFINITY,
        };
        step <= speed_limit.max(depth_limit)
    }

    /// Read one element as f64 whatever the Mat depth: OpenCV returns CV_32F
    /// outputs when the inputs were CV_32F, which triangulation and PnP both do.
    fn read_element_f64(mat: &Mat, row: usize) -> Result<f64> {
        if mat.typ() == CV_64FC1 {
            Ok(*mat.at_2d::<f64>(row as i32, 0)?)
        } else {
            Ok(f64::from(*mat.at_2d::<f32>(row as i32, 0)?))
        }
    }

    /// PnP returns `T_cw`; the tracker works in `T_wc`.
    fn wc_from_pnp(&self, rmat: &Mat, tvec: &Mat) -> Result<ManifoldW<SE3>> {
        let mut r = na::Matrix3::<f64>::zeros();
        let mut t = na::Vector3::<f64>::zeros();
        for i in 0..3 {
            t[i] = Self::read_element_f64(tvec, i)?;
            for j in 0..3 {
                r[(i, j)] = *rmat.at_2d::<f64>(i as i32, j as i32)?;
            }
        }
        // T_wc = T_cw^-1 = [R^T | -R^T t].
        let mut m = na::OMatrix::<f64, na::U4, na::U4>::identity();
        for i in 0..3 {
            for j in 0..3 {
                m[(i, j)] = r[(j, i)];
            }
        }
        let new_t = -(r.transpose() * t);
        for i in 0..3 {
            m[(i, 3)] = new_t[i];
        }
        Ok(ManifoldW::<SE3>::na_new(m))
    }

    /// Constant-velocity pose prediction; falls back to the last pose.
    ///
    /// `speed` is the body-frame increment `T_prev_curr` from `commit_pose`,
    /// so applying it to the last world pose is a right multiplication:
    /// `T_wc_next = T_wc_last * T_last_next`.
    fn predict_pose(&self) -> ManifoldW<SE3> {
        let last = self.pose.unwrap_or_else(identity_pose);
        self.speed.map_or(last, |speed| last * speed)
    }

    /// Project a world point with the tracker's own `T_wc` convention.
    pub fn project_point(&self, pose: ManifoldW<SE3>, point: &[f64; 3]) -> Option<(f64, f64, f64)> {
        self.intr.project(&world_point_in_camera(pose, point))
    }

    fn reprojection_error(
        &self,
        pose: &ManifoldW<SE3>,
        point3d: &[f64; 3],
        point2d: &[f64; 2],
    ) -> f64 {
        residual(&self.intr, pose, point3d, point2d).norm()
    }

    fn commit_pose(&mut self, pose: ManifoldW<SE3>) {
        if let Some(previous) = self.pose {
            self.speed = previous
                .as_inner()
                .try_inverse()
                .map(|inverse| ManifoldW::<SE3>::na_new(inverse * *pose.as_inner()));
            self.stats.path_length += (translation(&previous) - translation(&pose)).norm();
        }
        self.pose = Some(pose);
    }

    /// Initialize the map from the anchor keyframe once the two-view geometry
    /// is well conditioned.
    ///
    /// The essential matrix fixes the rotation exactly but the translation only
    /// up to scale, so a map seeded too early has landmarks at a huge depth
    /// whose positions are barely observable. Waiting until the median ray
    /// parallax is large enough makes the triangulation well conditioned, and
    /// the scale is then fixed once and for all (unit baseline, or the
    /// configured hint) instead of being re-estimated per frame.
    ///
    /// Returns the pose, the `T_cw` increment from the anchor, the per-keypoint
    /// landmark ids and depths, and the number of landmarks created.
    fn try_initialize(
        &mut self,
        features: &FrameFeatures,
    ) -> Result<Option<(ManifoldW<SE3>, ManifoldW<SE3>, Vec<usize>, Vec<f64>, usize)>> {
        let Some(ref_idx) = self.reference_keyframe else {
            return Ok(None);
        };
        let (relative, anchor_pose) = {
            let Some(reference) = self.keyframes.get(ref_idx) else {
                return Ok(None);
            };
            let step = features.step_with_config(
                &reference.features,
                &self.k_matrix,
                &self.config.match_config,
            )?;
            let Some(relative) = step.transform else {
                return Ok(None);
            };
            if self
                .observed_pixel_motion_between(&reference.features, features, &step)
                .is_none_or(|m| m <= self.config.min_relative_motion_px)
            {
                return Ok(None);
            }
            let Some(parallax) =
                self.median_parallax(&reference.features, features, &step, relative)
            else {
                return Ok(None);
            };
            if std::env::var_os("TRACKER_DBG").is_some() {
                eprintln!(
                    "[init] frame={} ref={} matches={} median_parallax={:.2}deg need={:.2}",
                    self.frame_id,
                    reference.frame_id,
                    step.matches.len(),
                    parallax,
                    self.config.init_min_parallax_deg,
                );
            }
            if parallax < self.config.init_min_parallax_deg {
                return Ok(None);
            }
            (relative, reference.pose)
        };

        let scale = self.config.motion_scale_hint.unwrap_or(1.0);
        let scaled = self.apply_scale_hint(relative, scale);
        let pose = anchor_pose * scaled;
        let increment = scaled
            .as_inner()
            .try_inverse()
            .map(ManifoldW::<SE3>::na_new)
            .unwrap_or(scaled);

        let mut point_ids = vec![NO_POINT; features.keypoints.len()];
        let mut depths = vec![f64::INFINITY; features.keypoints.len()];
        let first_new_id = self.next_point_id;
        let saved_point_ids = self.keyframes[ref_idx].point_ids.clone();
        let saved_point_index = self.keyframes[ref_idx].point_index.clone();
        let created =
            self.triangulate_against(ref_idx, features, pose, &mut point_ids, &mut depths);
        if created < self.config.init_min_points {
            self.points.retain(|&id, _| id < first_new_id);
            self.next_point_id = first_new_id;
            self.keyframes[ref_idx].point_ids = saved_point_ids;
            self.keyframes[ref_idx].point_index = saved_point_index;
            if std::env::var_os("TRACKER_DBG").is_some() {
                eprintln!(
                    "[init] frame={} created={} need={} -> waiting",
                    self.frame_id, created, self.config.init_min_points
                );
            }
            return Ok(None);
        }
        Ok(Some((pose, increment, point_ids, depths, created)))
    }

    /// Median angle between the viewing rays of the matched features after
    /// removing the relative rotation: a baseline-free measure of how well the
    /// triangulation is conditioned.
    fn median_parallax(
        &self,
        prev: &FrameFeatures,
        current: &FrameFeatures,
        step: &StepResult,
        relative: ManifoldW<SE3>,
    ) -> Option<f64> {
        let rotation = relative.get_rotation().into_inner();
        let mut angles = Vec::with_capacity(step.matches.len());
        for m in step.matches.iter() {
            let (Ok(a), Ok(b)) = (
                prev.keypoints.get(m.train_idx as usize),
                current.keypoints.get(m.query_idx as usize),
            ) else {
                continue;
            };
            let (pa, pb) = (a.pt(), b.pt());
            let ray_a = na::Vector3::new(
                (f64::from(pa.x) - self.intr.cx) / self.intr.fx,
                (f64::from(pa.y) - self.intr.cy) / self.intr.fy,
                1.0,
            )
            .normalize();
            let ray_b = na::Vector3::new(
                (f64::from(pb.x) - self.intr.cx) / self.intr.fx,
                (f64::from(pb.y) - self.intr.cy) / self.intr.fy,
                1.0,
            );
            // `relative` maps current-camera coordinates into the anchor frame.
            let ray_b_in_anchor = (rotation * ray_b).normalize();
            let cos = ray_a.dot(&ray_b_in_anchor).clamp(-1.0, 1.0);
            angles.push(cos.acos().to_degrees());
        }
        if angles.len() < 8 {
            return None;
        }
        angles.sort_by(f64::total_cmp);
        Some(angles[angles.len() / 2])
    }

    fn observed_pixel_motion_between(
        &self,
        prev: &FrameFeatures,
        current: &FrameFeatures,
        step: &StepResult,
    ) -> Option<f64> {
        let mut motions = Vec::new();
        for m in step.matches.iter() {
            let (Ok(a), Ok(b)) = (
                prev.keypoints.get(m.train_idx as usize),
                current.keypoints.get(m.query_idx as usize),
            ) else {
                continue;
            };
            let (pa, pb) = (a.pt(), b.pt());
            motions
                .push((f64::from(pa.x) - f64::from(pb.x)).hypot(f64::from(pa.y) - f64::from(pb.y)));
        }
        if motions.len() < 8 {
            return None;
        }
        motions.sort_by(f64::total_cmp);
        Some(motions[motions.len() / 2])
    }

    /// Rescale a relative pose: the translation is the only part with an
    /// arbitrary magnitude, the rotation is already metric.
    fn apply_scale_hint(&self, relative: ManifoldW<SE3>, scale: f64) -> ManifoldW<SE3> {
        let mut m = *relative.as_inner();
        for i in 0..3 {
            m[(i, 3)] *= scale;
        }
        ManifoldW::<SE3>::na_new(m)
    }

    /// Update landmark observations and triangulate new ones against the reference
    /// keyframe. Returns the landmark ids and depths including the new points.
    fn grow_map(
        &mut self,
        features: &FrameFeatures,
        track: &Tracking,
    ) -> (Vec<usize>, Vec<f64>, usize) {
        for &id in &track.point_ids {
            if id == NO_POINT {
                continue;
            }
            let depth = self.project_point(track.pose, &self.points[&id].position);
            if let Some(point) = self.points.get_mut(&id) {
                point.last_seen_frame = self.frame_id;
                point.consecutive_misses = 0;
                point.bad = point.bad || depth.is_some_and(|(_, _, d)| d < self.config.min_depth);
            }
        }

        let mut point_ids = track.point_ids.clone();
        let mut depths = track.depths.clone();
        let Some(ref_idx) = self.reference_keyframe else {
            return (point_ids, depths, 0);
        };
        let Some(reference) = self.keyframes.get(ref_idx) else {
            return (point_ids, depths, 0);
        };
        if self.frame_id < reference.frame_id + self.config.kf_min_frame_gap as u64 {
            return (point_ids, depths, 0);
        }
        let created =
            self.triangulate_against(ref_idx, features, track.pose, &mut point_ids, &mut depths);
        (point_ids, depths, created)
    }

    /// Match the current frame against reference keyframe `ref_idx` and
    /// triangulate every keypoint pair that has no landmark yet.
    fn triangulate_against(
        &mut self,
        ref_idx: usize,
        features: &FrameFeatures,
        pose: ManifoldW<SE3>,
        point_ids: &mut [usize],
        depths: &mut [f64],
    ) -> usize {
        let Some(reference) = self.keyframes.get(ref_idx).cloned() else {
            return 0;
        };
        let ref_pose = reference.pose;
        let ref_ids = reference.point_ids.clone();
        let ref_rows = descriptor_rows(&reference.features.descriptors);
        if ref_rows.is_empty() || features.descriptors.rows() == 0 {
            return 0;
        }

        let Ok(mut matcher) = features2d::BFMatcher::create(NORM_HAMMING, false) else {
            return 0;
        };
        if matcher.add(&reference.features.descriptors).is_err() {
            return 0;
        }
        let mut knn = Vector::<Vector<DMatch>>::new();
        if matcher
            .knn_match_def(&features.descriptors, &mut knn, 2)
            .is_err()
        {
            return 0;
        }

        let ratio = self.config.match_config.ratio_threshold;
        if (translation(&ref_pose) - translation(&pose)).norm() < 1.0e-6 {
            return 0;
        }

        let mut created = 0;
        for kp_idx in 0..features.keypoints.len() {
            if point_ids[kp_idx] != NO_POINT {
                continue;
            }
            self.triangulation.candidates += 1;
            let Ok(pair) = knn.get(kp_idx) else { continue };
            if pair.len() < 2 {
                continue;
            }
            let (Ok(m1), Ok(m2)) = (pair.get(0), pair.get(1)) else {
                continue;
            };
            if m1.distance >= ratio * m2.distance {
                self.triangulation.ratio_rejected += 1;
                continue;
            }
            let ref_kp_idx = m1.train_idx as usize;
            if ref_kp_idx >= ref_ids.len() || ref_ids[ref_kp_idx] != NO_POINT {
                self.triangulation.already_mapped += 1;
                continue;
            }
            let (Ok(cur_kp), Ok(ref_kp)) = (
                features.keypoints.get(kp_idx),
                reference.features.keypoints.get(ref_kp_idx),
            ) else {
                continue;
            };
            let (cur_pt, ref_pt) = (cur_kp.pt(), ref_kp.pt());
            let cur_px = [f64::from(cur_pt.x), f64::from(cur_pt.y)];
            let ref_px = [f64::from(ref_pt.x), f64::from(ref_pt.y)];
            let Ok(world) = triangulate_pair(&self.k_matrix, ref_pose, pose, ref_px, cur_px) else {
                self.triangulation.linear_triangulation_failed += 1;
                continue;
            };

            // Cheirality, depth and parallax gates.
            let (Some((_, _, depth_ref)), Some((_, _, depth_cur))) = (
                self.project_point(ref_pose, &world),
                self.project_point(pose, &world),
            ) else {
                self.triangulation.behind_camera += 1;
                continue;
            };
            if !(self.config.min_depth..self.config.max_depth).contains(&depth_ref)
                || !(self.config.min_depth..self.config.max_depth).contains(&depth_cur)
            {
                self.triangulation.depth_rejected += 1;
                continue;
            }
            if parallax_deg(&world, ref_pose, pose) < self.config.min_parallax_deg {
                self.triangulation.parallax_rejected += 1;
                continue;
            }

            // The same scene point gets re-triangulated from every new
            // reference keyframe; merge it into the existing landmark instead
            // of growing the cloud with duplicates.
            if let Some(id) = self.duplicate_landmark(&world, depth_cur, pose, cur_px) {
                point_ids[kp_idx] = id;
                depths[kp_idx] = depth_cur;
                self.triangulation.duplicates += 1;
                continue;
            }

            let id = self.next_point_id;
            self.next_point_id += 1;
            let descriptor = ref_rows
                .get(ref_kp_idx)
                .map_or_else(Vec::new, |r| r.to_vec());
            let octave = reference
                .features
                .keypoints
                .get(ref_kp_idx)
                .map_or(0, |kp| kp.octave());
            self.points.insert(
                id,
                MapPoint {
                    id,
                    position: world,
                    descriptor,
                    octave,
                    anchor_depth: depth_ref,
                    observations: vec![LandmarkObservation {
                        keyframe_frame: reference.frame_id,
                        pixel: ref_px,
                    }],
                    last_seen_frame: self.frame_id,
                    consecutive_misses: 0,
                    bad: false,
                },
            );
            self.keyframes[ref_idx].point_ids[ref_kp_idx] = id;
            self.keyframes[ref_idx].point_index.insert(id, ref_kp_idx);
            point_ids[kp_idx] = id;
            depths[kp_idx] = depth_cur;
            created += 1;
            self.triangulation.created += 1;
        }
        created
    }

    /// An existing landmark that is the same scene point as a freshly
    /// triangulated one: close in 3-D (within the depth uncertainty, so two
    /// points on the same ray at different depths are not merged) *and*
    /// projecting onto the same pixel in the current frame (so nearby but
    /// distinct points are not merged either).
    fn duplicate_landmark(
        &self,
        world: &[f64; 3],
        depth: f64,
        pose: ManifoldW<SE3>,
        pixel: [f64; 2],
    ) -> Option<usize> {
        const DUPLICATE_DEPTH_RATIO: f64 = 0.1;
        const DUPLICATE_PIXEL_DIST: f64 = 2.0;
        let threshold2 = (DUPLICATE_DEPTH_RATIO * depth).powi(2);
        let mut best: Option<(usize, f64)> = None;
        for point in self.points.values() {
            if point.bad {
                continue;
            }
            let d2 = (point.position[0] - world[0]).powi(2)
                + (point.position[1] - world[1]).powi(2)
                + (point.position[2] - world[2]).powi(2);
            if d2 > threshold2 {
                continue;
            }
            let Some((u, v, _)) = self.project_point(pose, &point.position) else {
                continue;
            };
            if (u - pixel[0]).hypot(v - pixel[1]) > DUPLICATE_PIXEL_DIST {
                continue;
            }
            if best.is_none_or(|(_, best_d2)| d2 < best_d2) {
                best = Some((point.id, d2));
            }
        }
        best.map(|(id, _)| id)
    }

    /// Insert a keyframe when the tracked fraction drops, or when this is the
    /// first frame; returns the new keyframe id.
    fn insert_keyframe_if_needed(
        &mut self,
        features: &FrameFeatures,
        visible: usize,
        tracked: usize,
    ) -> Result<Option<usize>> {
        let first = self.keyframes.is_empty();
        if !first {
            let gap = self
                .keyframes
                .last()
                .map_or(u64::MAX, |kf| self.frame_id - kf.frame_id);
            if gap < self.config.kf_min_frame_gap as u64 {
                return Ok(None);
            }
            // A healthy tracker that has not moved far keeps its keyframes: the
            // reference only needs to advance when there is a real baseline.
            let ratio_bad =
                visible > 0 && (tracked as f64) / (visible as f64) < self.config.kf_tracked_ratio;
            let baseline_bad = self.baseline_over_depth();
            let frame_gap = gap >= self.config.kf_max_frame_gap as u64;
            if !(ratio_bad || baseline_bad || frame_gap) {
                return Ok(None);
            }
        }
        self.insert_keyframe(features)
    }

    /// Insert a keyframe unconditionally; the caller decides when.
    fn insert_keyframe(&mut self, features: &FrameFeatures) -> Result<Option<usize>> {
        let pose = self.pose.unwrap_or_else(identity_pose);
        let (point_ids, depths) = self.pending.clone().unwrap_or_else(|| {
            (
                vec![NO_POINT; features.keypoints.len()],
                vec![f64::INFINITY; features.keypoints.len()],
            )
        });
        let reference_keyframe = self.reference_keyframe;
        let relative_measurement = self.chained_relative_measurement();
        // A keyframe is where landmark positions get measured: turn the ids it
        // carries into pixel observations for the optimizer.
        for (kp_idx, &id) in point_ids.iter().enumerate() {
            if id == NO_POINT {
                continue;
            }
            let Ok(kp) = features.keypoints.get(kp_idx) else {
                continue;
            };
            let pt = kp.pt();
            if let Some(point) = self.points.get_mut(&id) {
                let observation = LandmarkObservation {
                    keyframe_frame: self.frame_id,
                    pixel: [f64::from(pt.x), f64::from(pt.y)],
                };
                if !point
                    .observations
                    .iter()
                    .any(|o| o.keyframe_frame == observation.keyframe_frame)
                {
                    point.observations.push(observation);
                    let max = self.config.max_observations_per_point;
                    while point.observations.len() > max {
                        point.observations.remove(0);
                    }
                }
            }
        }

        let id = self.keyframes.len();
        self.keyframes.push(Keyframe::new(
            id,
            self.frame_id,
            pose,
            features.clone(),
            point_ids,
            depths,
            reference_keyframe,
            relative_measurement,
        ));
        self.stats.keyframes += 1;
        // Advance the reference to the newest keyframe once it carries enough
        // of the map and the current one has had a long enough tenure. A
        // reference chosen by "most points" is a trap: it keeps accumulating
        // every triangulated landmark, so no later keyframe can ever beat it,
        // and all landmarks stay inside that one camera's frustum. Rotating
        // lazily (one `kf_max_frame_gap` of frames per reference) keeps both
        // the multi-view coverage and enough triangulations per viewpoint.
        let reference_age = self.reference_keyframe.map_or(u64::MAX, |idx| {
            self.frame_id
                .saturating_sub(self.keyframes.get(idx).map_or(0, |kf| kf.frame_id))
        });
        if self.reference_keyframe.is_none()
            || (self.keyframes[id].tracked_points() >= self.config.min_pnp_points
                && reference_age >= self.config.kf_max_frame_gap as u64)
        {
            self.reference_keyframe = Some(id);
        }
        self.purge();
        // The new keyframe is always the newest, so it survives the purge at the
        // end of the local map.
        self.detect_loops(self.keyframes.len().saturating_sub(1));
        Ok(Some(id))
    }

    /// Chain the two-view increments since the last keyframe into a single
    /// measurement.
    ///
    /// When a frame in the chain was tracked by PnP there is no two-view
    /// measurement to compose, but the poses themselves give one: circular, so
    /// it is flagged for the optimizer to weight down, but it is what keeps the
    /// scale gauge fixed once PnP has taken over.
    fn chained_relative_measurement(&mut self) -> Option<RelativeMeasurement> {
        let previous_keyframe = self.keyframes.last()?;
        let previous_frame = previous_keyframe.frame_id;
        let previous_pose = previous_keyframe.pose;
        let chain = std::mem::take(&mut self.two_view_chain);
        if chain.is_empty() {
            return None;
        }

        let mut transform =
            ManifoldW::<SE3>::na_new(na::OMatrix::<f64, na::U4, na::U4>::identity());
        let mut measured = true;
        for increment in chain {
            transform = match increment {
                Some(increment) => increment * transform,
                None => {
                    measured = false;
                    transform
                }
            };
        }
        if measured {
            return Some(RelativeMeasurement {
                from_keyframe: previous_frame,
                to_keyframe: self.frame_id,
                transform,
                map_derived: false,
            });
        }

        // No two-view chain: fall back to what the poses say, in `T_cw` form.
        // The measurement transform is `T_to_from = T_cw_to * T_wc_from`.
        let pose = self.pose?;
        let current = pose.as_inner().try_inverse()?;
        Some(RelativeMeasurement {
            from_keyframe: previous_frame,
            to_keyframe: self.frame_id,
            transform: ManifoldW::<SE3>::na_new(current * *previous_pose.as_inner()),
            map_derived: true,
        })
    }

    /// A view of the landmark inside a keyframe that is still in the local map:
    /// a landmark needs two views to be refined, and keyframes get culled.
    fn anchor_for(&self, id: usize) -> Option<(ManifoldW<SE3>, [f64; 2])> {
        let point = self.points.get(&id)?;
        point.observations.iter().rev().find_map(|observation| {
            let keyframe = self
                .keyframes
                .iter()
                .find(|kf| kf.frame_id == observation.keyframe_frame)?;
            Some((keyframe.pose, observation.pixel))
        })
    }

    /// Refine the pose and the landmarks it sees, alternating between the two:
    /// each landmark is refined from its anchor keyframe view plus the current
    /// view (four constraints for three unknowns), then the pose is re-fitted
    /// with motion-only LM. Doing it jointly in one Schur system is badly
    /// conditioned here, because a monocular map constrains depth only weakly.
    fn refine_pose_and_landmarks(
        &self,
        pose: &ManifoldW<SE3>,
        points: &mut [[f64; 3]],
        pixels: &[[f64; 2]],
        anchors: &[Option<(ManifoldW<SE3>, [f64; 2])>],
    ) -> ManifoldW<SE3> {
        if points.len() < 4 {
            return *pose;
        }
        let mut current = *pose;
        for _ in 0..3 {
            let before = self.joint_cost(&current, points, pixels, anchors);
            for (i, point) in points.iter_mut().enumerate() {
                if let Some((anchor_pose, anchor_pixel)) = &anchors[i] {
                    refine_landmark(
                        &self.intr,
                        &current,
                        anchor_pose,
                        point,
                        anchor_pixel,
                        &pixels[i],
                    );
                }
            }
            current = refine_motion_only(&self.intr, &current, points, pixels);
            let after = self.joint_cost(&current, points, pixels, anchors);
            if after >= before * 0.999 {
                break;
            }
        }
        current
    }

    fn joint_cost(
        &self,
        pose: &ManifoldW<SE3>,
        points: &[[f64; 3]],
        pixels: &[[f64; 2]],
        anchors: &[Option<(ManifoldW<SE3>, [f64; 2])>],
    ) -> f64 {
        points
            .iter()
            .enumerate()
            .map(|(i, point)| {
                let mut cost = residual_at(&self.intr, pose, point, &pixels[i]).norm_squared();
                if let Some((anchor_pose, anchor_pixel)) = &anchors[i] {
                    cost +=
                        residual_at(&self.intr, anchor_pose, point, anchor_pixel).norm_squared();
                }
                cost
            })
            .sum()
    }

    /// Camera distance from the reference keyframe, relative to the median
    /// landmark depth: a scale-free measure of how much parallax is available.
    fn baseline_over_depth(&self) -> bool {
        let Some(pose) = self.pose else {
            return false;
        };
        let Some(reference) = self.reference_keyframe.and_then(|i| self.keyframes.get(i)) else {
            return false;
        };
        let baseline = (translation(&pose) - translation(&reference.pose)).norm();
        let Some(depth) = self.median_depth() else {
            return false;
        };
        baseline > self.config.kf_max_baseline_ratio * depth
    }

    /// Median landmark depth in the current camera.
    fn median_depth(&self) -> Option<f64> {
        let pose = self.pose?;
        let mut depths: Vec<f64> = self
            .points
            .values()
            .filter(|p| !p.bad)
            .filter_map(|p| self.project_point(pose, &p.position).map(|(_, _, d)| d))
            .collect();
        if depths.is_empty() {
            return None;
        }
        depths.sort_by(f64::total_cmp);
        Some(depths[depths.len() / 2])
    }

    /// Recompute which landmarks the retained history keyframes still own.
    fn rebuild_loop_landmarks(&mut self) {
        self.loop_landmarks.clear();
        for keyframe in &self.history {
            for &id in &keyframe.point_ids {
                if id != NO_POINT {
                    self.loop_landmarks.insert(id);
                }
            }
        }
    }

    /// Drop stale landmarks and thin out old keyframes.
    fn purge(&mut self) {
        let now = self.frame_id;
        let max_age = self.config.point_max_age;
        let misses = self.config.point_max_misses;
        // Landmarks an evicted keyframe owns stay alive so a revisit can still
        // match 3D points against it, but junk is junk regardless.
        let protected = std::mem::take(&mut self.loop_landmarks);
        self.points.retain(|id, p| {
            !p.bad
                && (protected.contains(id)
                    || (p.consecutive_misses < misses
                        && now.saturating_sub(p.last_seen_frame) <= max_age))
        });
        self.loop_landmarks = protected;

        let keep = self.config.keyframes_to_keep;
        if self.keyframes.len() <= keep {
            return;
        }
        // Keep the reference, the newest, and the best-connected of the rest.
        let reference = self.reference_keyframe;
        let mut ranked: Vec<usize> = (0..self.keyframes.len()).collect();
        ranked.sort_by_key(|&i| std::cmp::Reverse(self.keyframes[i].tracked_points()));
        let mut survivors = vec![false; self.keyframes.len()];
        survivors[self.keyframes.len() - 1] = true;
        if let Some(reference) = reference {
            survivors[reference] = true;
        }
        for &idx in &ranked {
            if survivors.iter().filter(|&&s| s).count() >= keep {
                break;
            }
            survivors[idx] = true;
        }
        let mut kept: Vec<Keyframe> = Vec::new();
        let mut evicted: Vec<Keyframe> = Vec::new();
        for (i, keyframe) in self.keyframes.iter().enumerate() {
            if survivors[i] {
                kept.push(keyframe.clone());
            } else {
                evicted.push(keyframe.clone());
            }
        }
        // A loop closes against the full history, not just the local map: keep
        // the evicted keyframes and the landmarks they own.
        for keyframe in &evicted {
            for &id in &keyframe.point_ids {
                if id != NO_POINT {
                    self.loop_landmarks.insert(id);
                }
            }
        }
        self.history.extend(evicted);
        if self.history.len() > self.config.history_to_keep {
            let excess = self.history.len() - self.config.history_to_keep;
            self.history.drain(..excess);
            self.rebuild_loop_landmarks();
        }
        // Remap the reference index and the per-keyframe back references.
        let new_reference = reference.map(|idx| survivors[..idx].iter().filter(|&&s| s).count());
        let keyframe_count = kept.len();
        for kf in &mut kept {
            kf.reference_keyframe = kf
                .reference_keyframe
                .map(|old| survivors[..old].iter().filter(|&&s| s).count())
                .filter(|&idx| idx < keyframe_count);
        }
        self.keyframes = kept;
        self.reference_keyframe = new_reference.filter(|&idx| idx < self.keyframes.len());
    }
}

// ---------------------------------------------------------------- helpers.

fn identity_pose() -> ManifoldW<SE3> {
    ManifoldW::<SE3>::na_new(na::OMatrix::<f64, na::U4, na::U4>::identity())
}

/// Camera centre in the world frame.
#[must_use]
pub fn translation(pose: &ManifoldW<SE3>) -> na::Vector3<f64> {
    let m = pose.as_inner();
    na::Vector3::<f64>::new(m[(0, 3)], m[(1, 3)], m[(2, 3)])
}

/// World point in camera coordinates: `X_cam = R^T (X_world - c)`.
#[must_use]
pub fn world_point_in_camera(pose: ManifoldW<SE3>, world: &[f64; 3]) -> na::Vector3<f64> {
    let m = *pose.as_inner();
    let rel = na::Vector3::<f64>::new(
        world[0] - m[(0, 3)],
        world[1] - m[(1, 3)],
        world[2] - m[(2, 3)],
    );
    na::Vector3::<f64>::new(
        m[(0, 0)] * rel[0] + m[(1, 0)] * rel[1] + m[(2, 0)] * rel[2],
        m[(0, 1)] * rel[0] + m[(1, 1)] * rel[1] + m[(2, 1)] * rel[2],
        m[(0, 2)] * rel[0] + m[(1, 2)] * rel[1] + m[(2, 2)] * rel[2],
    )
}

fn in_frame(u: f64, v: f64, width: usize, height: usize) -> bool {
    (0.0..width as f64).contains(&u) && (0.0..height as f64).contains(&v)
}

fn distance(pt: opencv::core::Point2f, other: (f64, f64)) -> f64 {
    (f64::from(pt.x) - other.0).hypot(f64::from(pt.y) - other.1)
}

fn descriptor_rows(descriptors: &Mat) -> Vec<&[u8]> {
    let cols = descriptors.cols().max(1) as usize;
    let rows = descriptors.rows().max(0) as usize;
    match descriptors.data_bytes() {
        Ok(data) if data.len() == rows * cols => data.chunks(cols).collect(),
        _ => Vec::new(),
    }
}

fn hamming(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b).filter(|(x, y)| x != y).count() as u32
}

/// One homogeneous point from a triangulation output, whatever its depth.
fn read_point(mat: &Mat, column: usize) -> Result<[f64; 4]> {
    let mut out = [0.0_f64; 4];
    for (row, value) in out.iter_mut().enumerate() {
        *value = if mat.typ() == CV_64FC1 {
            *mat.at_2d::<f64>(row as i32, column as i32)?
        } else {
            f64::from(*mat.at_2d::<f32>(row as i32, column as i32)?)
        };
    }
    Ok(out)
}

/// Inlier indices from a PnP RANSAC mask. OpenCV does not always size the mask
/// like the input, so read what is there and keep the indices that are in range.
fn read_inlier_mask(mask: &Mat, expected: usize) -> Vec<usize> {
    if mask.cols() != 1 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..mask.rows() as usize {
        if let Ok(v) = mask.at_2d::<i32>(i as i32, 0)
            && *v >= 0
            && (*v as usize) < expected
        {
            out.push(*v as usize);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Projection matrix `[K | 0] * T_cw` for `triangulatePoints`.
fn projection_matrix(k_matrix: &Mat, pose: ManifoldW<SE3>) -> Result<Mat> {
    let m = *pose.as_inner();
    // T_cw = T_wc^-1 = [R^T | -R^T c].
    let mut extr = na::SMatrix::<f64, 3, 4>::zeros();
    for i in 0..3 {
        for j in 0..3 {
            extr[(i, j)] = m[(j, i)];
        }
    }
    let t = -na::Matrix3::<f64>::from_fn(|i, j| m[(j, i)]) * translation(&pose);
    for i in 0..3 {
        extr[(i, 3)] = t[i];
    }
    // P = K * [R | t], so every k of K contributes to each column.
    let mut p = na::SMatrix::<f64, 3, 4>::zeros();
    for i in 0..3 {
        for j in 0..4 {
            for k in 0..3 {
                p[(i, j)] += *k_matrix.at_2d::<f64>(i as i32, k as i32)? * extr[(k, j)];
            }
        }
    }
    let rows: [&[f64]; 3] = [
        &[p[(0, 0)], p[(0, 1)], p[(0, 2)], p[(0, 3)]],
        &[p[(1, 0)], p[(1, 1)], p[(1, 2)], p[(1, 3)]],
        &[p[(2, 0)], p[(2, 1)], p[(2, 2)], p[(2, 3)]],
    ];
    Ok(Mat::from_slice_2d(&rows)?)
}

/// Linear triangulation of one correspondence; returns the world point.
fn triangulate_pair(
    k_matrix: &Mat,
    pose_a: ManifoldW<SE3>,
    pose_b: ManifoldW<SE3>,
    px_a: [f64; 2],
    px_b: [f64; 2],
) -> Result<[f64; 3]> {
    let p_a = projection_matrix(k_matrix, pose_a)?;
    let p_b = projection_matrix(k_matrix, pose_b)?;
    let pts_a = Vector::<Point2f>::from_iter([Point2f::new(px_a[0] as f32, px_a[1] as f32)]);
    let pts_b = Vector::<Point2f>::from_iter([Point2f::new(px_b[0] as f32, px_b[1] as f32)]);
    let mut out = Mat::default();
    calib3d::triangulate_points(&p_a, &p_b, &pts_a, &pts_b, &mut out)?;

    let point = read_point(&out, 0)?;
    let w = point[3];
    if w.abs() < 1.0e-12 {
        return Err(anyhow::anyhow!("degenerate triangulation"));
    }
    // `triangulate_points` returns points in the frame of the projection
    // matrices, and those are `K * T_cw`: the result is already in world
    // coordinates. Transforming it through `T_wc` again would displace it by
    // the first camera's pose.
    Ok([point[0] / w, point[1] / w, point[2] / w])
}

/// Angle between the two viewing rays of a world point, in degrees.
fn parallax_deg(world: &[f64; 3], pose_a: ManifoldW<SE3>, pose_b: ManifoldW<SE3>) -> f64 {
    let a = world_point_in_camera(pose_a, world);
    let b = world_point_in_camera(pose_b, world);
    let cos = a.dot(&b) / (a.norm() * b.norm()).max(1.0e-12);
    cos.clamp(-1.0, 1.0).acos().to_degrees()
}

fn residual_at(
    intr: &Intrinsics,
    pose: &ManifoldW<SE3>,
    point3d: &[f64; 3],
    point2d: &[f64; 2],
) -> na::SVector<f64, 2> {
    residual(intr, pose, point3d, point2d)
}

fn residual(
    intr: &Intrinsics,
    pose: &ManifoldW<SE3>,
    point3d: &[f64; 3],
    point2d: &[f64; 2],
) -> na::SVector<f64, 2> {
    let cam = world_point_in_camera(*pose, point3d);
    if cam[2].abs() < 1.0e-9 {
        return na::SVector::<f64, 2>::zeros();
    }
    na::SVector::<f64, 2>::new(
        intr.fx * cam[0] / cam[2] + intr.cx - point2d[0],
        intr.fy * cam[1] / cam[2] + intr.cy - point2d[1],
    )
}

fn reprojection_cost(
    intr: &Intrinsics,
    pose: &ManifoldW<SE3>,
    points3d: &[[f64; 3]],
    points2d: &[[f64; 2]],
) -> f64 {
    points3d
        .iter()
        .zip(points2d)
        .map(|(p3, p2)| residual(intr, pose, p3, p2).norm_squared())
        .sum()
}

/// Refine one landmark from two views: the anchor keyframe it was seen in, and
/// the current frame. Four residuals for three unknowns, with the step capped so
/// a bad anchor view cannot throw the point across the scene.
fn refine_landmark(
    intr: &Intrinsics,
    current: &ManifoldW<SE3>,
    anchor: &ManifoldW<SE3>,
    point: &mut [f64; 3],
    anchor_pixel: &[f64; 2],
    current_pixel: &[f64; 2],
) {
    let eps = 1.0e-7;
    let views = [(current, current_pixel), (anchor, anchor_pixel)];
    let mut h = na::SMatrix::<f64, 3, 3>::zeros();
    let mut g = na::SVector::<f64, 3>::zeros();
    for (pose, pixel) in views {
        let r0 = residual_at(intr, pose, point, pixel);
        let mut jac = na::SMatrix::<f64, 2, 3>::zeros();
        for k in 0..3 {
            let mut moved = *point;
            moved[k] += eps;
            let rk = residual_at(intr, pose, &moved, pixel);
            jac[(0, k)] = (rk[0] - r0[0]) / eps;
            jac[(1, k)] = (rk[1] - r0[1]) / eps;
        }
        let jt = jac.transpose();
        h += jt * jac;
        g += jt * r0;
    }
    let depth = world_point_in_camera(*current, point).norm().max(1.0e-6);
    let limit = 0.25 * depth;
    for d in 0..3 {
        h[(d, d)] += 1.0e-6 * h[(d, d)].max(1.0) + 1.0e-9;
    }
    let Some(step) = h.try_inverse().map(|inv| -inv * g) else {
        return;
    };
    let norm = na::Vector3::new(step[0], step[1], step[2]).norm();
    let scale = if norm > limit { limit / norm } else { 1.0 };
    for k in 0..3 {
        point[k] += step[k] * scale;
    }
}

/// Motion-only (SE3, 6 DoF) Levenberg-Marquardt on the reprojection error.
fn refine_motion_only(
    intr: &Intrinsics,
    pose: &ManifoldW<SE3>,
    points3d: &[[f64; 3]],
    points2d: &[[f64; 2]],
) -> ManifoldW<SE3> {
    if points3d.len() < 4 {
        return *pose;
    }
    let eps = 1.0e-7;
    let mut current = *pose;
    let mut cost = reprojection_cost(intr, &current, points3d, points2d);
    let mut lambda = 1.0e-4;

    for _ in 0..15 {
        let mut h = na::SMatrix::<f64, 6, 6>::zeros();
        let mut g = na::SVector::<f64, 6>::zeros();
        for (p3, p2) in points3d.iter().zip(points2d) {
            let r0 = residual(intr, &current, p3, p2);
            let mut jac = na::SMatrix::<f64, 2, 6>::zeros();
            for k in 0..6 {
                let mut step = na::SVector::<f64, 6>::zeros();
                step[k] = eps;
                let perturbed = current * TangentW::<SE3>::na_new(step).eexp();
                let rk = residual(intr, &perturbed, p3, p2);
                jac[(0, k)] = (rk[0] - r0[0]) / eps;
                jac[(1, k)] = (rk[1] - r0[1]) / eps;
            }
            let jt = jac.transpose();
            h += jt * jac;
            g += jt * r0;
        }

        let mut improved = false;
        for _ in 0..6 {
            let mut damped = h;
            for i in 0..6 {
                damped[(i, i)] += lambda * (1.0 + damped[(i, i)]);
            }
            let Some(delta) = damped.lu().solve(&-g) else {
                lambda *= 10.0;
                continue;
            };
            let candidate = current * TangentW::<SE3>::na_new(delta).eexp();
            let new_cost = reprojection_cost(intr, &candidate, points3d, points2d);
            if new_cost < cost {
                current = candidate;
                cost = new_cost;
                lambda = (lambda * 0.5).max(1.0e-9);
                improved = true;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    current
}

/// Uniform grid over the keypoints, so projection search is local, not O(N*M).
struct KeypointGrid {
    cell: f64,
    cols: usize,
    rows: usize,
    buckets: Vec<Vec<u32>>,
}

impl KeypointGrid {
    fn new(keypoints: &Vector<KeyPoint>, cell: f64) -> Self {
        let mut max = (cell, cell);
        for i in 0..keypoints.len() {
            if let Ok(kp) = keypoints.get(i) {
                let pt = kp.pt();
                max.0 = max.0.max(f64::from(pt.x) + cell);
                max.1 = max.1.max(f64::from(pt.y) + cell);
            }
        }
        let cols = (max.0 / cell).ceil() as usize + 1;
        let rows = (max.1 / cell).ceil() as usize + 1;
        let mut buckets = vec![Vec::new(); cols * rows];
        for i in 0..keypoints.len() {
            if let Ok(kp) = keypoints.get(i) {
                let pt = kp.pt();
                let cx = cell_index(f64::from(pt.x), cell, cols);
                let cy = cell_index(f64::from(pt.y), cell, rows);
                if let Some(bucket) = buckets.get_mut(cy * cols + cx) {
                    bucket.push(i as u32);
                }
            }
        }
        Self {
            cell,
            cols,
            rows,
            buckets,
        }
    }

    fn candidates(&self, x: f64, y: f64) -> impl Iterator<Item = u32> + '_ {
        let cx = cell_index(x, self.cell, self.cols);
        let cy = cell_index(y, self.cell, self.rows);
        (cy.saturating_sub(1)..=cy + 1)
            .flat_map(move |ry| {
                (cx.saturating_sub(1)..=cx + 1)
                    .filter(move |&rx| rx < self.cols && ry < self.rows)
                    .map(move |rx| &self.buckets[ry * self.cols + rx])
            })
            .flat_map(|bucket| bucket.iter().copied())
    }
}

fn cell_index(value: f64, cell: f64, limit: usize) -> usize {
    (value / cell).floor().max(0.0) as usize % limit.max(1)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::orb::create_camera_matrix;

    fn camera() -> Mat {
        create_camera_matrix(458.0, 457.0, 367.0, 248.0).expect("k")
    }

    #[test]
    fn debug_two_view_step_convention() {
        let k = camera();
        let intr = Intrinsics::from_mat(&k).expect("intr");
        let pose_a = SE3::from_xyzrpy(2.0, -1.0, 0.5, 0.1, -0.2, 0.3);
        // Unit translation relative motion: the essential-matrix step only
        // knows its direction, so making the baseline length one lets us
        // compare the recovered relative transform directly.
        let rel = SE3::from_xyzrpy(0.6, 0.8, 0.0, 0.02, -0.03, 0.04);
        let pose_b = pose_a * rel;
        let scene: Vec<[f64; 3]> = (0..40)
            .map(|i| {
                [
                    (i % 8) as f64 * 0.5 - 1.75,
                    (i / 8) as f64 * 0.4 - 1.0,
                    4.0 + (i % 4) as f64 * 0.5,
                ]
            })
            .collect();
        let frame = |pose: ManifoldW<SE3>| {
            let keypoints: Vector<KeyPoint> = scene
                .iter()
                .filter_map(|w| {
                    let (u, v, _) = intr.project(&world_point_in_camera(pose, w))?;
                    KeyPoint::new_point_def(opencv::core::Point2f::new(u as f32, v as f32), 1.0)
                        .ok()
                })
                .collect();
            let descriptors: Vec<[u8; 32]> = (0..scene.len())
                .map(|i| {
                    let mut row = [0_u8; 32];
                    row[0] = i as u8;
                    row
                })
                .collect();
            let rows: Vec<&[u8]> = descriptors.iter().map(|d| d.as_slice()).collect();
            FrameFeatures::new(
                keypoints,
                Mat::from_slice_2d(&rows).expect("descriptors"),
                752,
                480,
            )
        };
        let fa = frame(pose_a);
        let fb = frame(pose_b);
        let step = fb
            .step_with_config(&fa, &k, &MatchConfig::default())
            .expect("step");
        let got = step.transform.expect("transform");
        println!("pose_b T_wc = {:?}", pose_b.as_inner());
        println!(
            "step.transform (= [R|t] from recoverPose(curr, prev)) = {:?}",
            got.as_inner()
        );
        let composed_wrong = got * pose_a;
        println!("got * prev = {:?}", composed_wrong.as_inner());
        let composed_right = pose_a * got;
        println!("prev * got = {:?}", composed_right.as_inner());
    }

    /// A point seen by two cameras must triangulate back to itself, which is
    /// what the whole map depends on.
    #[test]
    fn triangulation_round_trip() {
        let k = camera();
        let intr = Intrinsics::from_mat(&k).expect("intr");
        let pose_a = identity_pose();
        let pose_b = shift_x(pose_a, 1.0);

        let world = [2.0_f64, 0.5, 6.0];
        let pa = intr
            .project(&world_point_in_camera(pose_a, &world))
            .expect("project a");
        let pb = intr
            .project(&world_point_in_camera(pose_b, &world))
            .expect("project b");

        let got =
            triangulate_pair(&k, pose_a, pose_b, [pa.0, pa.1], [pb.0, pb.1]).expect("triangulate");
        for i in 0..3 {
            assert!((got[i] - world[i]).abs() < 1.0e-6, "{got:?} vs {world:?}");
        }
    }

    /// PnP on exactly-projected points must recover the camera pose.
    #[test]
    fn pnp_round_trip() {
        let k = camera();
        let intr = Intrinsics::from_mat(&k).expect("intr");
        let pose = SE3::from_xyzrpy(0.2, -0.1, 0.3, 0.05, -0.02, 0.08);

        let world: Vec<[f64; 3]> = (0..40)
            .map(|i| {
                [
                    (i % 8) as f64 * 0.7 - 2.0,
                    (i / 8) as f64 * 0.6 - 1.0,
                    3.0 + (i % 3) as f64,
                ]
            })
            .collect();
        let pixels: Vec<[f64; 2]> = world
            .iter()
            .map(|w| {
                let (u, v, _) = intr
                    .project(&world_point_in_camera(pose, w))
                    .expect("project");
                [u, v]
            })
            .collect();

        let tracker = MapTracker::new(k, TrackerConfig::default()).expect("tracker");
        let (got, inliers) = tracker
            .solve_pnp(&world, &pixels, None)
            .expect("pnp ok")
            .expect("pnp inliers");
        assert!(inliers.len() >= 35, "inliers: {}", inliers.len());

        let gm = *got.as_inner();
        let pm = *pose.as_inner();
        // Pixel input is f32, so a few millimetres of slack is all that is fair.
        let translation_error = (translation(&got) - translation(&pose)).norm();
        let rotation_error = na::Matrix3::<f64>::from_fn(|i, j| gm[(i, j)])
            - na::Matrix3::<f64>::from_fn(|i, j| pm[(i, j)]);
        let rotation_error = rotation_error.norm();
        assert!(translation_error < 5.0e-3, "t: {gm:?}");
        assert!(rotation_error < 5.0e-3, "R: {gm:?}");
    }

    /// One bootstrap frame, then a triangulated landmark, then PnP tracking.
    #[test]
    fn tracks_a_synthetic_pair() {
        let k = camera();
        let intr = Intrinsics::from_mat(&k).expect("intr");
        // A little rotation as well as translation: pure translation leaves the
        // two-view rotation unobservable, which is a property of the front end,
        // not something the tracker should be tested on.
        let pose_a = SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let pose_b = SE3::from_xyzrpy(0.5, 0.0, 0.0, 0.0, 0.0, 0.02);

        // Project the same scene points into two frames as ORB keypoints would.
        let scene: Vec<[f64; 3]> = (0..40)
            .map(|i| {
                [
                    (i % 8) as f64 * 0.5 - 1.75,
                    (i / 8) as f64 * 0.4 - 1.0,
                    4.0 + (i % 4) as f64 * 0.5,
                ]
            })
            .collect();
        let frame = |pose: ManifoldW<SE3>| {
            let keypoints: Vector<KeyPoint> = scene
                .iter()
                .filter_map(|w| {
                    let (u, v, _) = intr.project(&world_point_in_camera(pose, w))?;
                    KeyPoint::new_point_def(opencv::core::Point2f::new(u as f32, v as f32), 1.0)
                        .ok()
                })
                .collect();
            // One unique descriptor per scene point, so matching is exact.
            let descriptors: Vec<[u8; 32]> = (0..scene.len())
                .map(|i| {
                    let mut row = [0_u8; 32];
                    row[0] = i as u8;
                    row
                })
                .collect();
            let rows: Vec<&[u8]> = descriptors.iter().map(|d| d.as_slice()).collect();
            FrameFeatures::new(
                keypoints,
                Mat::from_slice_2d(&rows).expect("descriptors"),
                752,
                480,
            )
        };

        // The two-view bootstrap only ever knows |t| = 1, so the hint is what
        // turns the map into metres: the second camera really moved 0.5.
        let config = TrackerConfig {
            motion_scale_hint: Some(0.5),
            init_min_points: 30,
            ..TrackerConfig::default()
        };
        let mut tracker = MapTracker::new(k, config).expect("tracker");
        tracker.process(&frame(pose_a)).expect("first frame");
        let second = tracker.process(&frame(pose_b)).expect("second frame");
        assert_eq!(
            second.status,
            TrackStatus::Relocalising,
            "no map yet, so the pose must come from the two-view path"
        );

        // From here on the map should exist and PnP should take over.
        let mut tracked = 0;
        for step in 1..=6 {
            let pose = SE3::from_xyzrpy(
                0.5 * (step as f64 + 1.0),
                0.0,
                0.0,
                0.0,
                0.0,
                0.02 * step as f64,
            );
            let result = tracker.process(&frame(pose)).expect("track");
            if result.status == TrackStatus::Tracked {
                tracked += 1;
                let got = result.pose.expect("pose");
                assert!(
                    (translation(&got) - translation(&pose)).norm() < 0.05,
                    "{:?} vs {:?}",
                    translation(&got),
                    translation(&pose)
                );
            }
        }
        assert!(tracker.map_size() > 0, "the map must have landmarks");
        assert!(tracked > 0, "PnP never engaged");
    }

    /// A degenerate pair must hold the pose instead of estimating a meaningless
    /// one, so a near-static start must not commit garbage motion.
    #[test]
    fn degenerate_pair_holds_pose() {
        let k = camera();
        let intr = Intrinsics::from_mat(&k).expect("intr");
        let pose_a = SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let pose_b = SE3::from_xyzrpy(0.5, 0.0, 0.0, 0.0, 0.0, 0.02);

        let scene: Vec<[f64; 3]> = (0..40)
            .map(|i| {
                [
                    (i % 8) as f64 * 0.5 - 1.75,
                    (i / 8) as f64 * 0.4 - 1.0,
                    4.0 + (i % 4) as f64 * 0.5,
                ]
            })
            .collect();
        let frame = |pose: ManifoldW<SE3>| {
            let keypoints: Vector<KeyPoint> = scene
                .iter()
                .filter_map(|w| {
                    let (u, v, _) = intr.project(&world_point_in_camera(pose, w))?;
                    KeyPoint::new_point_def(opencv::core::Point2f::new(u as f32, v as f32), 1.0)
                        .ok()
                })
                .collect();
            let descriptors: Vec<[u8; 32]> = (0..scene.len())
                .map(|i| {
                    let mut row = [0_u8; 32];
                    row[0] = i as u8;
                    row
                })
                .collect();
            let rows: Vec<&[u8]> = descriptors.iter().map(|d| d.as_slice()).collect();
            FrameFeatures::new(
                keypoints,
                Mat::from_slice_2d(&rows).expect("descriptors"),
                752,
                480,
            )
        };

        let config = TrackerConfig {
            min_relative_motion_px: 1.0e6,
            ..TrackerConfig::default()
        };
        let mut tracker = MapTracker::new(k, config).expect("tracker");
        tracker.process(&frame(pose_a)).expect("first frame");
        let second = tracker.process(&frame(pose_b)).expect("second frame");
        assert_eq!(
            second.status,
            TrackStatus::Lost,
            "the degenerate pair must hold the pose instead of estimating one"
        );
    }

    /// Losing the local map must not mean losing the camera: matching the frame
    /// against the retained keyframes recovers the pose by PnP.
    #[test]
    fn relocalises_against_a_keyframe() {
        let k = camera();
        let intr = Intrinsics::from_mat(&k).expect("intr");
        let scene: Vec<[f64; 3]> = (0..40)
            .map(|i| {
                [
                    (i % 8) as f64 * 0.5 - 1.75,
                    (i / 8) as f64 * 0.4 - 1.0,
                    4.0 + (i % 4) as f64 * 0.5,
                ]
            })
            .collect();
        let frame = |pose: ManifoldW<SE3>| {
            let keypoints: Vector<KeyPoint> = scene
                .iter()
                .filter_map(|w| {
                    let (u, v, _) = intr.project(&world_point_in_camera(pose, w))?;
                    KeyPoint::new_point_def(opencv::core::Point2f::new(u as f32, v as f32), 1.0)
                        .ok()
                })
                .collect();
            let descriptors: Vec<[u8; 32]> = (0..scene.len())
                .map(|i| {
                    let mut row = [0_u8; 32];
                    row[0] = i as u8;
                    row
                })
                .collect();
            let rows: Vec<&[u8]> = descriptors.iter().map(|d| d.as_slice()).collect();
            FrameFeatures::new(
                keypoints,
                Mat::from_slice_2d(&rows).expect("descriptors"),
                752,
                480,
            )
        };

        let config = TrackerConfig {
            motion_scale_hint: Some(0.5),
            init_min_points: 30,
            ..TrackerConfig::default()
        };
        let mut tracker = MapTracker::new(k, config).expect("tracker");
        tracker.process(&frame(identity_pose())).expect("first");
        for step in 1..=4 {
            let pose = SE3::from_xyzrpy(0.5 * step as f64, 0.0, 0.0, 0.0, 0.0, 0.02 * step as f64);
            tracker.process(&frame(pose)).expect("frame");
        }

        let target = SE3::from_xyzrpy(0.6, 0.1, -0.2, 0.03, -0.02, 0.04);
        let recovered = tracker
            .relocalise(&frame(target))
            .expect("relocalise")
            .expect("the retained keyframes must relocalise the frame");
        assert!(
            (translation(&recovered.pose) - translation(&target)).norm() < 0.05,
            "{:?} vs {:?}",
            translation(&recovered.pose),
            translation(&target)
        );
    }

    /// A revisit must close a loop against the retained history, and the
    /// optimizer must be able to use that constraint.
    #[test]
    fn detects_a_loop_closure() {
        use crate::orb::map_optimizer::{MapOptimizationOptions, optimize_map};

        let k = camera();
        let intr = Intrinsics::from_mat(&k).expect("intr");
        let scene: Vec<[f64; 3]> = (0..40)
            .map(|i| {
                [
                    (i % 8) as f64 * 0.5 - 1.75,
                    (i / 8) as f64 * 0.4 - 1.0,
                    11.0 + (i % 4) as f64 * 0.8,
                ]
            })
            .collect();
        let frame = |pose: ManifoldW<SE3>| {
            let keypoints: Vector<KeyPoint> = scene
                .iter()
                .filter_map(|w| {
                    let (u, v, _) = intr.project(&world_point_in_camera(pose, w))?;
                    KeyPoint::new_point_def(opencv::core::Point2f::new(u as f32, v as f32), 1.0)
                        .ok()
                })
                .collect();
            let descriptors: Vec<[u8; 32]> = (0..scene.len())
                .map(|i| {
                    let mut row = [0_u8; 32];
                    row[0] = i as u8;
                    row
                })
                .collect();
            let rows: Vec<&[u8]> = descriptors.iter().map(|d| d.as_slice()).collect();
            FrameFeatures::new(
                keypoints,
                Mat::from_slice_2d(&rows).expect("descriptors"),
                752,
                480,
            )
        };

        let config = TrackerConfig {
            motion_scale_hint: Some(0.5),
            init_min_points: 30,
            min_parallax_deg: 1.5,
            search_radius: 50.0,
            kf_min_frame_gap: 2,
            kf_max_frame_gap: 3,
            keyframes_to_keep: 2,
            min_loop_inliers: 30,
            ..TrackerConfig::default()
        };
        let mut tracker = MapTracker::new(k, config).expect("tracker");
        tracker.process(&frame(identity_pose())).expect("first");
        for step in 1..=6 {
            let pose = SE3::from_xyzrpy(0.5 * step as f64, 0.0, 0.0, 0.0, 0.0, 0.01 * step as f64);
            tracker.process(&frame(pose)).expect("out");
        }
        for step in 7..=12 {
            let pose = SE3::from_xyzrpy(
                3.0 - 0.5 * (step - 6) as f64,
                0.0,
                0.0,
                0.0,
                0.0,
                0.01 * step as f64,
            );
            tracker.process(&frame(pose)).expect("back");
        }

        assert!(
            !tracker.history().is_empty(),
            "the local map must have evicted keyframes"
        );
        assert!(
            tracker
                .loop_closures()
                .iter()
                .any(|m| translation(&m.transform).norm() < 1.0),
            "the revisit must close a loop"
        );

        let result = optimize_map(&mut tracker, &MapOptimizationOptions::default())
            .expect("optimize")
            .expect("map");
        assert!(result.loop_edges >= 1, "loop edge missing from the graph");
    }

    /// A triangulated point must reproject onto the pixels it came from, in both
    /// views: this pins the pose convention, the projection matrix and the
    /// triangulation together.
    #[test]
    fn triangulated_point_reprojects() {
        let k = camera();
        let intr = Intrinsics::from_mat(&k).expect("intr");
        // Non-identity first pose: with `pose_a = identity` the extra world
        // transform in the triangulation would be a no-op and hide a
        // convention error.
        let pose_a = SE3::from_xyzrpy(0.3, -0.2, 0.1, 0.01, 0.02, -0.03);
        let pose_b = SE3::from_xyzrpy(0.6, 0.05, 0.0, 0.02, -0.01, 0.03);

        for point in [[2.0_f64, 0.5, 6.0], [-1.5, -0.3, 4.0], [0.4, 2.0, 9.0]] {
            let pa = intr
                .project(&world_point_in_camera(pose_a, &point))
                .expect("project a");
            let pb = intr
                .project(&world_point_in_camera(pose_b, &point))
                .expect("project b");
            let world = triangulate_pair(&k, pose_a, pose_b, [pa.0, pa.1], [pb.0, pb.1])
                .expect("triangulate");
            for (pose, want) in [(pose_a, pa), (pose_b, pb)] {
                let (u, v, _) = intr
                    .project(&world_point_in_camera(pose, &world))
                    .expect("reproject");
                // Pixel input is f32, so a small fraction of a pixel is the floor.
                assert!((u - want.0).abs() < 1.0e-3, "u {u} vs {}", want.0);
                assert!((v - want.1).abs() < 1.0e-3, "v {v} vs {}", want.1);
            }
        }
    }

    /// Camera centre one unit along +x.
    fn shift_x(pose: ManifoldW<SE3>, dx: f64) -> ManifoldW<SE3> {
        let mut m = *pose.as_inner();
        m[(0, 3)] += dx;
        ManifoldW::<SE3>::na_new(m)
    }
}
