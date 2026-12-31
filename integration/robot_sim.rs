// Shared test fixture module; not all helpers are used by every test target.
#![allow(dead_code)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use core::f64;
use std::marker::PhantomData;

use rand::Rng;
use rand_distr::num_traits::Inv;

use rsophus::edges::binary_lie_between::BetweenEdgeAnalytic;
use rsophus::edges::pt_lie::*;
use rsophus::edges::unary_lie::*;
use rsophus::lie_types::lie::*;
use rsophus::lie_types::matrix::*;
use rsophus::lie_types::se2::SE2;
use rsophus::lie_types::se3::SE3;
use rsophus::lie_types::so3::SO3;
use rsophus::na::types::*;
use rsophus::solvers::graph::Graph;
use rsophus::solvers::noise::try_sample_normal;
use rsophus::vertices::vertex::{EdgeId, LieVertex, PointLieVertex, VertexId};

pub trait RandTangentProvider<T: LieTrait> {
    #[must_use]
    fn rand_tangent_0(sigma_t: f64, sigma_r: f64) -> TangentW<T> {
        Self::rand_tangent(0.0, 0.0, sigma_t, sigma_r)
    }
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<T>;
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<T>;
    fn info(mean_t: f64, sigma_t: f64) -> <T as LieTrait>::JacobianT;
    fn info_pt(mean_t: f64, sigma_t: f64) -> ActJacobianPointW<T>;
}
impl RandTangentProvider<Self> for SE3 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        TangentW::<Self>::new(OMatrixf::<f64, 6, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
        ))
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        PointW::<Self>::new(OMatrixf::<f64, 3, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
        ))
    }

    fn info(sigma_t: f64, sigma_r: f64) -> <Self as LieTrait>::JacobianT {
        let diagonal_elements = OVectorf::<f64, 6>::new(
            sigma_t.inv(),
            sigma_t.inv(),
            sigma_t.inv(),
            sigma_r.inv(),
            sigma_r.inv(),
            sigma_r.inv(),
        );
        OMatrixf::<f64, 6, 6>::from_diagonal(&diagonal_elements)
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_t.inv(), sigma_t.inv(), sigma_t.inv());
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        ActJacobianPointW::<Self>::new(diagonal_matrix)
    }
}

impl RandTangentProvider<Self> for SE2 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        TangentW::<Self>::new(OMatrixf::<f64, 3, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
        ))
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        PointW::<Self>::new(OMatrixf::<f64, 2, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
        ))
    }
    fn info(sigma_t: f64, sigma_r: f64) -> <Self as LieTrait>::JacobianT {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_t.inv(), sigma_t.inv(), sigma_r.inv());
        OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements)
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let diagonal_elements = OVectorf::<f64, 2>::new(sigma_t.inv(), sigma_t.inv());
        let diagonal_matrix = OMatrixf::<f64, 2, 2>::from_diagonal(&diagonal_elements);
        ActJacobianPointW::<Self>::new(diagonal_matrix)
    }
}

impl RandTangentProvider<Self> for SO3 {
    fn rand_tangent(_mean_t: f64, mean_r: f64, _sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        TangentW::<Self>::new(OMatrixf::<f64, 3, 1>::new(
            try_sample_normal(mean_r, sigma_r).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
        ))
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        PointW::<Self>::new(OMatrixf::<f64, 4, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            1.0,
        ))
    }
    fn info(_sigma_t: f64, sigma_r: f64) -> <Self as LieTrait>::JacobianT {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_r.inv(), sigma_r.inv(), sigma_r.inv());
        OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements)
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_t.inv(), sigma_t.inv(), sigma_t.inv());
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        ActJacobianPointW::<Self>::new(diagonal_matrix)
    }
}

struct SolverContainer {
    s: Graph,
    sbr: Graph,
}

struct SolverFactory<T: LieTrait> {
    sc: SolverContainer,
    _ph: PhantomData<T>,
}

impl<LieType> SolverFactory<LieType>
where
    LieType: LieTrait + RandTangentProvider<LieType> + Send + Sync + 'static,
    ManifoldW<LieType>: FromDMatrix + Send + Sync,
    PointW<LieType>: FromDMatrix + Send + Sync,
    TangentW<LieType>: FromDMatrix + Send + Sync,
    <LieType as LieTrait>::ManifoldT: SqMatrixTrait + Send + Sync + 'static,
    <LieType as LieTrait>::TangentT: Send + Sync + 'static,
    <LieType as LieTrait>::AlgebraT: Send + Sync + 'static,
    <LieType as LieTrait>::PointT: Send + Sync + 'static,
    <LieType as LieTrait>::JacobianT: ToDMatrix + Send + Sync + 'static,
    <LieType as LieTrait>::ActJacobianManifoldT: ToDMatrix + Send + Sync + 'static,
    <LieType as LieTrait>::ActJacobianPointT: ToDMatrix + Send + Sync + 'static,
    rsophus::vertices::vertex::LieVertex<LieType>:
        rsophus::edges::edge::VertexSpec + Clone + Send + Sync + 'static,
    rsophus::vertices::vertex::PointLieVertex<LieType>:
        rsophus::edges::edge::VertexSpec + Clone + Send + Sync + 'static,
    BetweenEdgeAnalytic<LieType>: rsophus::edges::edge::EdgeTrait + Clone + Send + Sync + 'static,
    rsophus::edges::unary_lie::UnaryEdgeAnalytic<LieType>:
        rsophus::edges::edge::EdgeTrait + Clone + Send + Sync + 'static,
    rsophus::edges::pt_lie::PointLieEdgeAnalytic<LieType>:
        rsophus::edges::edge::EdgeTrait + Clone + Send + Sync + 'static,
{
    fn new_trajectory(num_poses: usize) -> Self {
        // type LieVertex<U> = BaseVertex<ManifoldW<U>, U>;
        let mut s = Graph::default();
        // Base reference
        let mut sbr = Graph::default();

        let x0 = ManifoldW::<LieType>::identity();

        let mut state_s = x0;
        // Base reference
        let mut state_sbr = x0;
        let start = s.add_vertex(LieVertex::new(x0, false)).unwrap().as_usize() + 1;
        sbr.add_vertex(LieVertex::new(x0, false)).unwrap();
        for i in start..(num_poses + start) {
            //Produce a random step in the robot.
            //x_meas will be the true pose of the robot.
            //x its SE3 representation in step
            //we update state_sbr
            let x_true = LieType::rand_tangent_0(1.4, 1e-1).eexp();
            state_sbr *= x_true;
            sbr.add_vertex(LieVertex::new(state_sbr, true)).unwrap();

            //We add noise to the noised measurement
            let x_meas = x_true * LieType::rand_tangent_0(1e-10, 1e-10).eexp();

            state_s *= x_meas;
            s.add_vertex(LieVertex::new(state_s, true)).unwrap();
            let be = BetweenEdgeAnalytic::<LieType>::try_new(
                x_meas,
                (VertexId::from_raw(i - 1), VertexId::from_raw(i)),
                LieType::JacobianT::identity(),
            )
            .unwrap();
            s.add_edge(be).unwrap();
        }

        Self {
            sc: SolverContainer { s, sbr },
            _ph: PhantomData::<LieType>,
        }
    }

    /// Add `num_loop_closures` of loop closure events
    fn add_random_loop_closures(&mut self, num_loop_closures: usize) {
        let scale = 4.0;
        let sigma_t = scale * 1e-1;
        let sigma_r = scale * 1e-2;

        let mut rng = rand::rng();

        let vertex_ids: Vec<usize> = self
            .sc
            .sbr
            .vertices()
            .map(|(id, _)| id.as_usize())
            .collect();
        let n_vertices = vertex_ids.len();

        assert!(n_vertices > 2 * num_loop_closures);

        let mut inserted_lp_edges = 0;
        let max_attempts = num_loop_closures * 10;

        for _ in 0..max_attempts {
            if inserted_lp_edges >= num_loop_closures {
                break;
            }

            let idx_a = vertex_ids[rng.random_range(0..n_vertices)];
            let idx_b = vertex_ids[rng.random_range(0..n_vertices)];

            if idx_a.abs_diff(idx_b) < 5 {
                continue;
            }

            let pose_a = self
                .sc
                .sbr
                .vertex(VertexId::<LieVertex<LieType>>::from_raw(idx_a))
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("Failed to cast lie vertex")
                .data;
            let pose_b = self
                .sc
                .sbr
                .vertex(VertexId::<LieVertex<LieType>>::from_raw(idx_b))
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("Failed to cast lie vertex")
                .data;

            let relative_pose_true = pose_a.inverse() * pose_b;

            let noise_exp = LieType::rand_tangent_0(sigma_t, sigma_r).eexp();
            let measurement = relative_pose_true * noise_exp;
            let information = LieType::info(sigma_t, sigma_r);

            let edge = BetweenEdgeAnalytic::try_new(
                measurement,
                (VertexId::from_raw(idx_a), VertexId::from_raw(idx_b)),
                information,
            )
            .unwrap();

            self.sc.s.add_edge(edge).unwrap();
            inserted_lp_edges += 1;
        }
    }
    /// Add a INS measurement for all vertices in our trajetory.
    fn add_unary_for_all(&mut self) {
        let scale = 4.0;
        let sigma_t = scale * 1e-1;
        let sigma_r = scale * 1e-2;

        let vertex_ids: Vec<usize> = self
            .sc
            .sbr
            .vertices()
            .map(|(id, _)| id.as_usize())
            .collect();

        for idx in vertex_ids {
            let true_pose = self
                .sc
                .sbr
                .vertex(VertexId::<LieVertex<LieType>>::from_raw(idx))
                .expect("Vertex ID from keys must exist")
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("Failed to downcast vertex to SE3 type")
                .data;

            let noise_exp = LieType::rand_tangent_0(sigma_t, sigma_r).eexp();

            let measurement = true_pose * noise_exp;

            let information = LieType::info(sigma_t, sigma_r);
            let edge =
                UnaryEdgeAnalytic::try_new(measurement, (VertexId::from_raw(idx),), information)
                    .unwrap();

            self.sc.s.add_edge(edge).unwrap();
        }
    }
    fn get_pose_vertices(&self) -> Vec<usize> {
        let all_vertices: Vec<usize> = self
            .sc
            .sbr
            .vertices()
            .map(|(id, _)| id.as_usize())
            .collect();
        let mut pose_vertices = Vec::<usize>::default();
        for idx in all_vertices {
            let v = self
                .sc
                .sbr
                .vertex(VertexId::<LieVertex<LieType>>::from_raw(idx))
                .expect("Vertex ID from keys must exist")
                .as_any()
                .downcast_ref::<LieVertex<LieType>>();

            if v.is_some() {
                pose_vertices.push(idx);
            }
        }
        pose_vertices
    }
    fn get_manifold(&self, id: usize) -> ManifoldW<LieType> {
        self.sc
            .sbr
            .vertex(VertexId::<LieVertex<LieType>>::from_raw(id))
            .expect("Vertex ID from keys must exist")
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .expect("Failed to downcast vertex to SE3 type")
            .data
    }
    fn add_vertex_observations(&mut self, n_landmarks: usize) {
        let sigma_t = 1e-1;
        let sigma_r = 1e-2;

        let pose_vertices = self.get_pose_vertices();
        let mut rng = rand::rng();

        for _ in 0..n_landmarks {
            let rand_i = rng.random_range(0..pose_vertices.len());
            let idx = pose_vertices[rand_i];

            let pt = LieType::rand_pt(10.0, 0.01);
            let pose = self.get_manifold(idx);
            let pt_global = pose * pt;

            // We insert the point as if we observed it
            let pt_global_meas = pt_global + LieType::rand_pt(sigma_t, sigma_r);

            // Insert ground truth to solver base reference
            self.sc
                .sbr
                .add_vertex(PointLieVertex::new(pt_global, true))
                .unwrap();
            // Insert simulated value in solver
            let vertex_id = self
                .sc
                .s
                .add_vertex(PointLieVertex::new(pt_global_meas, true))
                .unwrap();

            #[allow(clippy::needless_range_loop)] // I am not doing iterator magic for this
            for j in rand_i.saturating_sub(5)..(rand_i + 5).min(pose_vertices.len()) {
                let local_idx = pose_vertices[j];

                let pose_neighbor = self.get_manifold(local_idx);
                //TODO insert local measurement to base reference
                let pt_local = pose_neighbor.inverse() * pt_global;
                // We insert the point as if we observed it
                let pt_local_meas = pt_local + LieType::rand_pt(sigma_t, sigma_r);
                let information = LieType::info_pt(sigma_t, sigma_r);

                let be = PointLieEdgeAnalytic::<LieType>::try_new(
                    pt_local_meas,
                    (VertexId::from_raw(local_idx), vertex_id),
                    information,
                )
                .unwrap();

                self.sc.s.add_edge(be).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]

    use super::*;
    use rsophus::edges::edge::EdgeTrait;
    use rsophus::solvers::bayes_solver::BayesSolver;
    use rsophus::solvers::solver_traits::{GN, GNOpts, LM, SolverTraits};
    use rsophus::solvers::sparse_solver::SparseSolver;
    use rsophus::vertices::vertex::VertexTrait;

    #[test]
    fn robot_se3() {
        let mut sf = SolverFactory::<SE3>::new_trajectory(500);
        sf.add_random_loop_closures(10);
        sf.add_unary_for_all();
        sf.add_vertex_observations(10);
        let gauge_vertex = sf.sc.s.vertices().map(|(id, _)| id).min().unwrap();

        println!("init noise is: {}", sf.sc.s.chi2().unwrap());

        // -------------------------------------------------------------------------
        // SPARSE SOLVER
        // -------------------------------------------------------------------------
        let (chi2_sparse, graph_sparse) = {
            let mut graph = sf.sc.s.clone();
            graph.vertex_mut(gauge_vertex).unwrap().optimizable(false);
            let opt_res = <SparseSolver as SolverTraits<LM>>::solve_default(
                &mut SparseSolver::new(&mut graph).unwrap(),
            )
            .unwrap();
            (opt_res.chi, graph)
        };

        // -------------------------------------------------------------------------
        // BAYES SOLVER
        // -------------------------------------------------------------------------
        let (chi2_bayes, graph_bayes) = {
            let mut graph = sf.sc.s.clone();
            graph.vertex_mut(gauge_vertex).unwrap().optimizable(false);
            let mut bayes_solver = BayesSolver::new(&mut graph).unwrap();
            <BayesSolver as SolverTraits<GN>>::solve(
                &mut bayes_solver,
                GNOpts {
                    chi2_tol: 1e-10,
                    ..GNOpts::default()
                },
            )
            .unwrap();
            let chi2 = bayes_solver.graph().chi2().unwrap();
            let out = bayes_solver.graph().clone();
            drop(bayes_solver);
            (chi2, out)
        };

        println!("\n=== SE3 Results ===");
        println!("SparseSolver chi2: {chi2_sparse}");
        println!("BayesSolver chi2:  {chi2_bayes}");

        // Compare with ground truth
        let gt = &sf.sc.sbr;
        let compare_graph = |name: &str, g: &Graph| {
            let mut total = 0.0;
            let mut max = 0.0;
            let mut max_id = 0usize;
            for (id, v) in g.vertices() {
                let id_usize = id.as_usize();
                if let Some(gt_v) = gt.vertex(id) {
                    let diff = gt_v.cmp(v);
                    total += diff;
                    if diff > max {
                        max = diff;
                        max_id = id_usize;
                    }
                }
            }
            println!("{name} GT diff: total={total}, max={max} at {max_id}");
        };

        compare_graph("SparseSolver", &graph_sparse);
        compare_graph("BayesSolver", &graph_bayes);
    }
    #[test]
    fn robot_se2() {
        let mut sf = SolverFactory::<SE2>::new_trajectory(5000);
        sf.add_random_loop_closures(50);
        sf.add_unary_for_all();
        sf.add_vertex_observations(20);
        println!("init noise is: {}", sf.sc.s.chi2().unwrap());
        let opt_res = <SparseSolver as SolverTraits<LM>>::solve_default(
            &mut SparseSolver::new(&mut sf.sc.s).unwrap(),
        )
        .unwrap();
    }
    #[test]
    #[allow(clippy::too_many_lines)] // Integration scenario test keeps setup/assertions in one flow.
    fn incremental_update_vs_full_solve() {
        let mut sf = SolverFactory::<SE2>::new_trajectory(200);
        sf.add_random_loop_closures(20);
        sf.add_unary_for_all();

        let split_threshold: usize = 100;
        let gauge_vertex = sf.sc.s.vertices().map(|(id, _)| id).min().unwrap();

        // -------------------------------------------------------------------------
        // FULL BAYES SOLVE
        // -------------------------------------------------------------------------
        let (chi2_full_bayes, graph_full_bayes) = {
            let mut graph = sf.sc.s.clone();
            graph.vertex_mut(gauge_vertex).unwrap().optimizable(false);

            let chi2 = {
                let mut bayes_solver = BayesSolver::new(&mut graph).unwrap();
                for _ in 0..20 {
                    let _ = <BayesSolver as SolverTraits<GN>>::solve(
                        &mut bayes_solver,
                        GNOpts {
                            chi2_tol: 1e-10,
                            ..GNOpts::default()
                        },
                    );
                }
                bayes_solver.graph().chi2().unwrap()
            };
            (chi2, graph)
        };

        // -------------------------------------------------------------------------
        // FULL SPARSE SOLVE
        // -------------------------------------------------------------------------
        let (chi2_full_sparse, graph_full_sparse) = {
            let mut graph = sf.sc.s.clone();
            graph.vertex_mut(gauge_vertex).unwrap().optimizable(false);

            let result = <SparseSolver as SolverTraits<LM>>::solve_default(
                &mut SparseSolver::new(&mut graph).unwrap(),
            )
            .unwrap();
            (result.chi, graph)
        };

        let chi2_full_sparse = {
            let mut graph_full_sparse = sf.sc.s.clone();
            graph_full_sparse
                .vertex_mut(gauge_vertex)
                .unwrap()
                .optimizable(false);

            <SparseSolver as SolverTraits<LM>>::solve_default(
                &mut SparseSolver::new(&mut graph_full_sparse).unwrap(),
            )
            .unwrap()
            .chi
        };

        // -------------------------------------------------------------------------
        // INCREMENTAL BAYES SOLVE
        // -------------------------------------------------------------------------
        let (chi2_incremental_bayes, graph_incremental_bayes) = {
            let mut graph_split = sf.sc.s.clone();
            graph_split
                .vertex_mut(VertexId::<LieVertex<SE2>>::from_raw(
                    gauge_vertex.as_usize(),
                ))
                .unwrap()
                .optimizable(false);

            let below_edges: Vec<(usize, rsophus::edges::edge::BoxedEdge)> = graph_split
                .factors()
                .filter(|(_, e)| e.get_vertices().iter().all(|&v| v <= split_threshold))
                .map(|(id, e)| (id.as_usize(), e.clone_as_box_edge()))
                .collect();

            let above_edges: Vec<rsophus::edges::edge::BoxedEdge> = graph_split
                .factors()
                .filter(|(_, e)| e.get_vertices().iter().any(|&v| v > split_threshold))
                .map(|(_, e)| e.clone_as_box_edge())
                .collect();

            let below_vertices: Vec<(usize, rsophus::vertices::vertex::BoxedVertex)> = graph_split
                .vertices()
                .filter(|&(id, _)| id.as_usize() <= split_threshold)
                .map(|(id, v)| (id.as_usize(), v.clone_as_box()))
                .collect();

            let above_vertices: Vec<(usize, rsophus::vertices::vertex::BoxedVertex)> = graph_split
                .vertices()
                .filter(|&(id, _)| id.as_usize() > split_threshold)
                .map(|(id, v)| (id.as_usize(), v.clone_as_box()))
                .collect();

            let mut graph_first_half = Graph::default();
            for (id, v) in below_vertices {
                graph_first_half
                    .insert_vertex(VertexId::<LieVertex<SE2>>::from_raw(id), v)
                    .unwrap();
            }
            for (id, e) in below_edges {
                graph_first_half
                    .insert_edge(EdgeId::<()>::from_raw(id), e)
                    .unwrap();
            }
            graph_first_half
                .vertex_mut(VertexId::<LieVertex<SE2>>::from_raw(
                    gauge_vertex.as_usize(),
                ))
                .unwrap()
                .optimizable(false);

            let solved_vertices = {
                let mut bayes_solver = BayesSolver::new(&mut graph_first_half).unwrap();
                for _ in 0..10 {
                    let _ = <BayesSolver as SolverTraits<GN>>::solve(
                        &mut bayes_solver,
                        GNOpts {
                            chi2_tol: 1e-10,
                            ..GNOpts::default()
                        },
                    );
                }

                let _ = bayes_solver.update(above_vertices, above_edges);

                bayes_solver.graph().snapshot()
            };

            let mut graph_rebuilt = Graph::default();
            for (id, v) in graph_split.vertices() {
                let id_usize = id.as_usize();
                let mut new_v = solved_vertices
                    .get(&id_usize)
                    .map_or_else(|| v.clone_as_box(), |solved| (*solved).clone());
                if id_usize == gauge_vertex {
                    new_v.optimizable(false);
                }
                graph_rebuilt.insert_vertex(id, new_v).unwrap();
            }
            for (id, e) in graph_split.factors() {
                graph_rebuilt
                    .insert_edge(id, e.clone_as_box_edge())
                    .unwrap();
            }

            let mut bayes_solver = BayesSolver::new(&mut graph_rebuilt).unwrap();
            <BayesSolver as SolverTraits<GN>>::solve(
                &mut bayes_solver,
                GNOpts {
                    chi2_tol: 1e-10,
                    ..GNOpts::default()
                },
            )
            .unwrap();

            let chi2 = bayes_solver.graph().chi2().unwrap();
            let graph = bayes_solver.graph().clone();
            drop(bayes_solver);
            (chi2, graph)
        };

        // -------------------------------------------------------------------------
        // PRINT RESULTS
        // -------------------------------------------------------------------------
        println!("chi2 results ===");
        println!("full bayes:            {chi2_full_bayes}");
        println!("full sparse:           {chi2_full_sparse}");
        println!("incremental bayes:     {chi2_incremental_bayes}");

        let chi2_diff_bayes_vs_sparse = (chi2_full_bayes - chi2_full_sparse).abs();
        println!("\nchi2 diff -- full bayes vs full sparse -- : {chi2_diff_bayes_vs_sparse}");

        let chi2_diff_full_vs_incremental_bayes = (chi2_full_bayes - chi2_incremental_bayes).abs();
        println!(
            "-- chi2 diff (full bayes vs incremental bayes) -- : {chi2_diff_full_vs_incremental_bayes}"
        );

        let chi2_diff_full_sparse_vs_incremental_bayes =
            (chi2_full_sparse - chi2_incremental_bayes).abs();
        println!(
            "chi2 diff -- full sparse vs incremental bayes --: {chi2_diff_full_sparse_vs_incremental_bayes}"
        );

        // -------------------------------------------------------------------------
        // VERTEX COMPARISONS
        // -------------------------------------------------------------------------
        let graph_vertex_cmp = |a: &Graph, b: &Graph| -> Option<f64> {
            if a.vertices().count() != b.vertices().count() {
                return None;
            }
            let mut total_diff = 0.0;
            for (id, vertex) in a.vertices() {
                let other = b.vertex(id)?;
                if !vertex.is_same_type(other) {
                    return None;
                }
                total_diff += vertex.cmp(other);
            }
            Some(total_diff)
        };
        let vertex_diff_full_sparse_vs_incremental =
            graph_vertex_cmp(&graph_full_sparse, &graph_incremental_bayes);
        println!(
            "\nsparse vertex cmp (full sparse vs incremental bayes): {vertex_diff_full_sparse_vs_incremental:?}"
        );

        let vertex_diff_full_bayes_vs_incremental =
            graph_vertex_cmp(&graph_full_bayes, &graph_incremental_bayes);
        println!(
            "graph vertex cmp (full bayes vs incremental bayes): {vertex_diff_full_bayes_vs_incremental:?}"
        );

        let mut max_vertex_diff = 0.0;
        let mut max_vertex_id = 0;
        let mut total_vertex_diff = 0.0;
        for (id, vertex) in graph_incremental_bayes.vertices() {
            if let Some(other) = graph_full_bayes.vertex(id) {
                let diff = other.cmp(vertex);
                total_vertex_diff += diff;
                if diff > max_vertex_diff {
                    max_vertex_diff = diff;
                    max_vertex_id = id.as_usize();
                }
            }
        }
        println!(
            "total vertex diff: {total_vertex_diff}, max vertex diff: {max_vertex_diff} at vertex {max_vertex_id}"
        );

        assert!(
            chi2_diff_full_vs_incremental_bayes < 1.0,
            "chi diverge: full={chi2_full_bayes}, incremental={chi2_incremental_bayes}"
        );
    }
}
