#![allow(dead_code)]

use core::f64;
use std::collections::HashSet;

use rand::Rng;
use rand_distr::{Distribution, Normal};

use crate::edges::binary_lie_between::BinaryLieEdgeBetween;
use crate::edges::pt_lie::*;
use crate::edges::unary_lie::*;
use crate::lie_types::lie::*;
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::lie_types::so3::SO3;
use crate::na::types::*;
use crate::solvers::graph::Graph;

use crate::vertices::vertex::{LieVertex, PointLieVertex};

pub struct StepResult {
    pub new_vertices: Vec<(usize, Box<dyn crate::vertices::vertex::VertexTrait>)>,
    pub new_edges: Vec<(usize, Box<dyn crate::edges::edge::EdgeTrait>)>,
}

pub trait RandTangentProvider<T: LieTrait> {
    fn rand_tangent_0(sigma_t: f64, sigma_r: f64) -> TangentW<T> {
        Self::rand_tangent(0.0, 0.0, sigma_t, sigma_r)
    }
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<T>;
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<T>;
    fn info(mean_t: f64, sigma_t: f64) -> JacobianW<T>;
    fn info_pt(mean_t: f64, sigma_t: f64) -> ActJacobianPointW<T>;
}
impl RandTangentProvider<SE3> for SE3 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();
        let normal_r = Normal::new(mean_r, sigma_r).unwrap();

        OMatrixf::<f64, 6, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
        )
        .into()
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();

        OMatrixf::<f64, 3, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
        )
        .into()
    }

    fn info(sigma_t: f64, sigma_r: f64) -> JacobianW<Self> {
        let inv_sigma2_t = 1.0 / (sigma_t * sigma_t);
        let inv_sigma2_r = 1.0 / (sigma_r * sigma_r);
        let diagonal_elements = OVectorf::<f64, 6>::new(
            inv_sigma2_t,
            inv_sigma2_t,
            inv_sigma2_t,
            inv_sigma2_r,
            inv_sigma2_r,
            inv_sigma2_r,
        );
        let diagonal_matrix = OMatrixf::<f64, 6, 6>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let inv_sigma2_t = 1.0 / (sigma_t * sigma_t);
        let diagonal_elements = OVectorf::<f64, 3>::new(inv_sigma2_t, inv_sigma2_t, inv_sigma2_t);
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
}

impl RandTangentProvider<SE2> for SE2 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();
        let normal_r = Normal::new(mean_r, sigma_r).unwrap();

        OMatrixf::<f64, 3, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_r.sample(&mut rng),
        )
        .into()
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();

        OMatrixf::<f64, 2, 1>::new(normal_t.sample(&mut rng), normal_t.sample(&mut rng)).into()
    }
    fn info(sigma_t: f64, sigma_r: f64) -> JacobianW<Self> {
        let inv_sigma2_t = 1.0 / (sigma_t * sigma_t);
        let inv_sigma2_r = 1.0 / (sigma_r * sigma_r);
        let diagonal_elements = OVectorf::<f64, 3>::new(inv_sigma2_t, inv_sigma2_t, inv_sigma2_r);
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let inv_sigma2_t = 1.0 / (sigma_t * sigma_t);
        let diagonal_elements = OVectorf::<f64, 2>::new(inv_sigma2_t, inv_sigma2_t);
        let diagonal_matrix = OMatrixf::<f64, 2, 2>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
}

impl RandTangentProvider<SO3> for SO3 {
    fn rand_tangent(_mean_t: f64, mean_r: f64, _sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        let mut rng = rand::rng();
        let normal_r = Normal::new(mean_r, sigma_r).unwrap();

        OMatrixf::<f64, 3, 1>::new(
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
        )
        .into()
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();

        OMatrixf::<f64, 4, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            1.0,
        )
        .into()
    }
    fn info(_sigma_t: f64, sigma_r: f64) -> JacobianW<Self> {
        let inv_sigma2_r = 1.0 / (sigma_r * sigma_r);
        let diagonal_elements = OVectorf::<f64, 3>::new(inv_sigma2_r, inv_sigma2_r, inv_sigma2_r);
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let inv_sigma2_t = 1.0 / (sigma_t * sigma_t);
        let diagonal_elements = OVectorf::<f64, 3>::new(inv_sigma2_t, inv_sigma2_t, inv_sigma2_t);
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
}

pub struct RobotSimInc<LieType: LieTrait> {
    ground_truth: Graph,
    current_pose_id: usize,
    next_vertex_id: usize,
    next_edge_id: usize,
    pose_ids: Vec<usize>,
    observed_landmarks: HashSet<usize>,
    step_count: usize,
    next_loop_closure_step: usize,
    _ph: std::marker::PhantomData<LieType>,
}

impl<LieType> RobotSimInc<LieType>
where
    LieType: LieTrait,
    LieType: RandTangentProvider<LieType>,
    ManifoldW<LieType>: FromDMatrix,
    PointW<LieType>: FromDMatrix,
    TangentW<LieType>: FromDMatrix,
{
    pub fn new() -> Self {
        let mut ground_truth = Graph::default();
        let x0 = ManifoldW::<LieType>::identity();
        ground_truth.add_vertex(LieVertex::new(x0, false));

        let mut rng = rand::rng();
        let loop_closure_interval = rng.random_range(20..40);

        RobotSimInc {
            ground_truth,
            current_pose_id: 1,
            next_vertex_id: 2,
            next_edge_id: 1,
            pose_ids: vec![1],
            observed_landmarks: HashSet::new(),
            step_count: 0,
            next_loop_closure_step: loop_closure_interval,
            _ph: std::marker::PhantomData,
        }
    }

    pub fn step(&mut self) -> StepResult {
        self.step_count += 1;

        let x_true = LieType::rand_tangent_0(1.4, 1e-1).eexp();
        let prev_pose_id = self.current_pose_id;
        self.current_pose_id = self.next_vertex_id;
        self.next_vertex_id += 1;

        let prev_gt_pose = self
            .ground_truth
            .vertices
            .get(&prev_pose_id)
            .unwrap()
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap()
            .data;
        let new_gt_pose = prev_gt_pose * x_true;

        self.ground_truth
            .add_vertex(LieVertex::new(new_gt_pose, true));
        self.pose_ids.push(self.current_pose_id);

        let x_meas = x_true * LieType::rand_tangent(0.0, 0.0, 0.1, 0.05).eexp();
        let new_vertex = LieVertex::new(prev_gt_pose * x_meas, true);

        let sigma_t = 0.1;
        let sigma_r = 0.05;
        let information = LieType::info(sigma_t, sigma_r);
        let edge = BinaryLieEdgeBetween::<LieType>::new(
            x_meas,
            [prev_pose_id, self.current_pose_id],
            information,
        );

        let mut edges = vec![(
            self.next_edge_id,
            Box::new(edge) as Box<dyn crate::edges::edge::EdgeTrait>,
        )];
        self.next_edge_id += 1;

        // Check if we should add a loop closure (every 20-40 steps)
        let mut loop_closure_edge = None;
        if self.step_count >= self.next_loop_closure_step {
            // Select a random previous pose to close the loop with
            // Avoid closing to the immediately previous poses
            let min_lookback = 5;
            if self.pose_ids.len() > min_lookback {
                let mut rng = rand::rng();
                let lookback_range = self.pose_ids.len() - min_lookback;
                let idx = rng.random_range(0..lookback_range);
                let target_pose_id = self.pose_ids[idx];

                // Generate loop closure edge (very small noise)
                let sigma_t = 0.4;
                let sigma_r = 0.04;

                let pose_a = self
                    .ground_truth
                    .vertices
                    .get(&target_pose_id)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<LieVertex<LieType>>()
                    .unwrap()
                    .data;
                let pose_b = self
                    .ground_truth
                    .vertices
                    .get(&self.current_pose_id)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<LieVertex<LieType>>()
                    .unwrap()
                    .data;

                let relative_pose_true = pose_a.inverse() * pose_b;
                let noise_exp = LieType::rand_tangent_0(sigma_t, sigma_r).eexp();
                let measurement = relative_pose_true * noise_exp;
                let loop_info = LieType::info(sigma_t, sigma_r);

                let loop_edge = BinaryLieEdgeBetween::<LieType>::new(
                    measurement,
                    [target_pose_id, self.current_pose_id],
                    loop_info,
                );

                loop_closure_edge = Some((
                    self.next_edge_id,
                    Box::new(loop_edge) as Box<dyn crate::edges::edge::EdgeTrait>,
                ));
                self.next_edge_id += 1;

                println!(
                    "Step {}: Adding loop closure to pose {}",
                    self.step_count, target_pose_id
                );

                // Schedule next loop closure in 20-40 steps
                let mut rng = rand::rng();
                self.next_loop_closure_step = self.step_count + rng.random_range(20..40);
            }
        }

        if let Some((eid, e)) = loop_closure_edge {
            edges.push((eid, e));
        }

        let vertex_box: Box<dyn crate::vertices::vertex::VertexTrait> = Box::new(new_vertex);

        StepResult {
            new_vertices: vec![(self.current_pose_id, vertex_box)],
            new_edges: edges,
        }
    }

    pub fn add_loop_closure(&mut self, target_pose_id: usize) -> Option<StepResult> {
        if target_pose_id >= self.current_pose_id || target_pose_id < 1 {
            return None;
        }

        let scale = 4.0;
        let sigma_t = scale * 1e-1;
        let sigma_r = scale * 1e-2;

        let pose_a = self
            .ground_truth
            .vertices
            .get(&target_pose_id)
            .unwrap()
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap()
            .data;
        let pose_b = self
            .ground_truth
            .vertices
            .get(&self.current_pose_id)
            .unwrap()
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap()
            .data;

        let relative_pose_true = pose_a.inverse() * pose_b;
        let noise_exp = LieType::rand_tangent_0(sigma_t, sigma_r).eexp();
        let measurement = relative_pose_true * noise_exp;
        let information = LieType::info(sigma_t, sigma_r);

        let _edge_id = self.next_edge_id;
        self.next_edge_id += 1;

        let edge = BinaryLieEdgeBetween::new(
            measurement,
            [target_pose_id, self.current_pose_id],
            information,
        );

        Some(StepResult {
            new_vertices: vec![],
            new_edges: vec![(self.next_edge_id - 1, Box::new(edge))],
        })
    }

    pub fn add_landmark_observation(&mut self, sigma_t: f64, sigma_r: f64) -> StepResult {
        let mut rng = rand::rng();
        let rand_i = rng.random_range(0..self.pose_ids.len());
        let observing_pose_id = self.pose_ids[rand_i];

        let pt = LieType::rand_pt(10.0, 0.01);
        let pose = self
            .ground_truth
            .vertices
            .get(&observing_pose_id)
            .unwrap()
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap()
            .data;
        let pt_global = pose * pt;

        let pt_global_meas = pt_global + LieType::rand_pt(sigma_t, sigma_r);

        let landmark_id = self.next_vertex_id;
        self.next_vertex_id += 1;
        self.observed_landmarks.insert(landmark_id);

        self.ground_truth
            .add_vertex(PointLieVertex::new(pt_global, true));

        let pt_local = pose.inverse() * pt_global;
        let pt_local_meas = pt_local + LieType::rand_pt(sigma_t, sigma_r);
        let information = LieType::info_pt(sigma_t, sigma_r);

        let edge = PointLieEdge::<LieType>::new(
            pt_local_meas,
            [observing_pose_id, landmark_id],
            information,
        );

        StepResult {
            new_vertices: vec![(
                landmark_id,
                Box::new(PointLieVertex::new(pt_global_meas, true)),
            )],
            new_edges: vec![(self.next_edge_id, Box::new(edge))],
        }
    }

    pub fn add_unary_prior(
        &mut self,
        pose_id: usize,
        sigma_t: f64,
        sigma_r: f64,
    ) -> Option<StepResult> {
        let true_pose = self
            .ground_truth
            .vertices
            .get(&pose_id)
            .unwrap()
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap()
            .data;

        let noise_exp = LieType::rand_tangent_0(sigma_t, sigma_r).eexp();
        let measurement = true_pose * noise_exp;
        let information = LieType::info(sigma_t, sigma_r);

        let _edge_id = self.next_edge_id;
        self.next_edge_id += 1;

        let edge = UnaryLieEdge::new(measurement, [pose_id], information);

        Some(StepResult {
            new_vertices: vec![],
            new_edges: vec![(self.next_edge_id - 1, Box::new(edge))],
        })
    }

    pub fn get_ground_truth(&self) -> &Graph {
        &self.ground_truth
    }

    pub fn get_current_pose_id(&self) -> usize {
        self.current_pose_id
    }

    pub fn get_pose_ids(&self) -> &[usize] {
        &self.pose_ids
    }
}

impl<LieType> Default for RobotSimInc<LieType>
where
    LieType: LieTrait,
    LieType: RandTangentProvider<LieType>,
    ManifoldW<LieType>: FromDMatrix,
    PointW<LieType>: FromDMatrix,
    TangentW<LieType>: FromDMatrix,
{
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::solvers::bayes_solver::BayesSolver;
    use crate::solvers::solver_traits::{LM, SolverTraits, SolverTraitsInterface};
    use crate::solvers::sparse_solver::SparseSolver;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn test_incremental_steps() {
        let mut sim: RobotSimInc<SE2> = RobotSimInc::new();

        for _ in 0..10 {
            let _ = sim.step();
        }

        let gt = sim.get_ground_truth();
        println!(
            "Ground truth vertices after 10 steps: {}",
            gt.vertices.len()
        );
        assert!(gt.vertices.len() == 11);
    }

    #[test]
    fn test_incremental_solve() {
        let mut sim: RobotSimInc<SE2> = RobotSimInc::new();

        let graph = Rc::new(RefCell::new(Graph::default()));
        graph
            .borrow_mut()
            .add_vertex(LieVertex::new(ManifoldW::<SE2>::identity(), false));

        // Add unary prior to first pose for gauge fixing
        let unary = sim.add_unary_prior(1, 1e-4, 1e-4);
        if let Some(result) = unary {
            for (eid, edge) in result.new_edges {
                graph.borrow_mut().add_edge_i(eid, edge);
            }
        }

        let gauge_min = *graph.borrow().vertices.keys().min().unwrap();
        graph
            .borrow_mut()
            .vertices
            .get_mut(&gauge_min)
            .unwrap()
            .optimizable(false);

        // Save original graph before solver modifies it with marginal edges
        let original_graph = graph.borrow().clone();

        // Create persistent solver
        let mut bayes_solver = BayesSolver::new(graph);

        // Check gauge before any solving
        let gt = sim.get_ground_truth();
        if let Some(opt_v) = bayes_solver.base.borrow().vertices.get(&1)
            && let Some(gt_v) = gt.vertices.get(&1)
        {
            println!(
                "BEFORE SOLVING - Vertex 1 comparison (opt vs GT): {}",
                opt_v.cmp(gt_v.as_ref())
            );
            println!(
                "BEFORE SOLVING - Vertex 1 comparison (opt vs opt): {}",
                opt_v.cmp(opt_v.as_ref())
            );
        }

        println!(
            "After initial build: chi2 = {}",
            bayes_solver.base.borrow().get_chi2()
        );

        // Now add remaining steps
        for i in 0..500 {
            let result = sim.step();
            for (id, v) in result.new_vertices {
                bayes_solver.base.borrow_mut().add_vertex_i(id, v);
            }
            for (_, e) in result.new_edges {
                let edge_id = bayes_solver.base.borrow().get_edge_id();
                bayes_solver.base.borrow_mut().add_edge_i(edge_id, e);
            }

            if i % 100 == 0 {
                println!(
                    "Step {}: chi2 = {}",
                    i,
                    bayes_solver.base.borrow().get_chi2()
                );
            }
        }

        bayes_solver.solve(50, 1e-10);

        let final_chi2 = bayes_solver.base.borrow().get_chi2();
        println!("Final chi2 after incremental: {}", final_chi2);

        // Save incremental result BEFORE restoring edges
        let graph_incremental = bayes_solver.base.borrow().clone();

        // Create a fresh graph with ONLY original edges and CURRENT vertices for SparseSolver
        let mut graph_for_sparse = Graph::default();
        for (id, v) in &bayes_solver.base.borrow().vertices {
            graph_for_sparse.add_vertex_i(*id, v.clone());
        }
        for (id, e) in &original_graph.edges {
            graph_for_sparse.add_edge_i(*id, e.clone_as_box_edge());
        }
        graph_for_sparse
            .vertices
            .get_mut(&gauge_min)
            .unwrap()
            .optimizable(false);

        println!(
            "graph_incremental: {} vertices, {} edges",
            graph_incremental.vertices.len(),
            graph_incremental.edges.len()
        );
        println!(
            "graph_for_sparse: {} vertices, {} edges",
            graph_for_sparse.vertices.len(),
            graph_for_sparse.edges.len()
        );
        println!(
            "Chi2 of original edges (before SparseSolver): {}",
            graph_for_sparse.get_chi2()
        );

        let sparse_result = <SparseSolver as SolverTraits<LM>>::solve_default(
            &mut SparseSolver::new(&mut graph_for_sparse),
        );
        println!("Final chi2 after SparseSolver: {}", sparse_result.chi);

        // Compare with ground truth - incremental result (uses marginal edges)
        let gt = sim.get_ground_truth();
        let mut total_vertex_diff = 0.0;
        let mut max_vertex_diff = 0.0;
        let mut max_vertex_id = 0;

        for (&id, vertex) in &graph_incremental.vertices {
            if let Some(gt_vertex) = gt.vertices.get(&id) {
                let diff = gt_vertex.cmp(vertex.as_ref());
                total_vertex_diff += diff;
                if diff > max_vertex_diff {
                    max_vertex_diff = diff;
                    max_vertex_id = id;
                }
            }
        }
        println!("\n=== Ground Truth Comparison (Incremental) ===");
        println!("Total vertex diff from GT: {}", total_vertex_diff);
        println!(
            "Max vertex diff from GT: {} at vertex {}",
            max_vertex_diff, max_vertex_id
        );

        // Compare with ground truth - sparse solver result
        let mut total_vertex_diff_sparse = 0.0;
        let mut max_vertex_diff_sparse = 0.0;
        let mut max_vertex_id_sparse = 0;

        for (&id, vertex) in &graph_for_sparse.vertices {
            if let Some(gt_vertex) = gt.vertices.get(&id) {
                let diff = gt_vertex.cmp(vertex.as_ref());
                total_vertex_diff_sparse += diff;
                if diff > max_vertex_diff_sparse {
                    max_vertex_diff_sparse = diff;
                    max_vertex_id_sparse = id;
                }
            }
        }
        println!("\n=== Ground Truth Comparison (SparseSolver) ===");
        println!("Total vertex diff from GT: {}", total_vertex_diff_sparse);
        println!(
            "Max vertex diff from GT: {} at vertex {}",
            max_vertex_diff_sparse, max_vertex_id_sparse
        );
    }

    #[test]
    fn test_loop_closure() {
        let mut sim: RobotSimInc<SE2> = RobotSimInc::new();

        let graph = Rc::new(RefCell::new(Graph::default()));
        graph
            .borrow_mut()
            .add_vertex(LieVertex::new(ManifoldW::<SE2>::identity(), false));
        let gauge_min = *graph.borrow().vertices.keys().min().unwrap();
        graph
            .borrow_mut()
            .vertices
            .get_mut(&gauge_min)
            .unwrap()
            .optimizable(false);

        // Create persistent solver
        let mut bayes_solver = BayesSolver::new(graph);

        // Build initial tree
        for _ in 0..5 {
            let result = sim.step();
            let vertices: Vec<_> = result.new_vertices;
            let edges: Vec<_> = result.new_edges.into_iter().map(|(_, e)| e).collect();
            bayes_solver.update(vertices, edges);
        }
        bayes_solver.solve(50, 1e-10);

        // Add remaining steps with incremental updates
        for _ in 0..15 {
            let result = sim.step();
            let vertices: Vec<_> = result.new_vertices;
            let edges: Vec<_> = result.new_edges.into_iter().map(|(_, e)| e).collect();
            bayes_solver.update(vertices, edges);
        }

        // Add loop closure
        if let Some(result) = sim.add_loop_closure(1) {
            let vertices: Vec<_> = result.new_vertices;
            let edges: Vec<_> = result.new_edges.into_iter().map(|(_, e)| e).collect();
            bayes_solver.update(vertices, edges);
        }

        let gt = sim.get_ground_truth();
        println!(
            "After loop closure: {} edges in gt, {} vertices, chi2 = {}",
            gt.edges.len(),
            gt.vertices.len(),
            bayes_solver.base.borrow().get_chi2()
        );
    }

    #[test]
    fn test_landmark_observation() {
        let mut sim: RobotSimInc<SE2> = RobotSimInc::new();

        for _ in 0..5 {
            let _ = sim.step();
        }

        let result = sim.add_landmark_observation(1e-1, 1e-2);
        println!(
            "Landmark observation: {} vertices, {} edges",
            result.new_vertices.len(),
            result.new_edges.len()
        );
    }
}
