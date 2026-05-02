#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]

use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::EdgeTrait;
use crate::edges::marginal_edge::{GaussianConditional, MarginalEdge};
use crate::solvers::solver_traits::SolverTraitsInterface;
use crate::vertices::vertex::VertexTrait;

use crate::solvers::{
    graph::Graph,
    solver_traits::{GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason},
};

pub type BayesNet = Vec<Option<GaussianConditional>>;

pub struct BayesSolver<'a> {
    pub base: &'a mut Graph,
    pub net: BayesNet,
    original_edges: HashMap<usize, Box<dyn EdgeTrait>>,
}

impl<'a> BayesSolver<'a> {
    pub fn new(g: &'a mut Graph) -> Self {
        BayesSolver {
            base: g,
            net: BayesNet::default(),
            original_edges: HashMap::new(),
        }
    }

    pub fn save_original_edges(&mut self) {
        self.original_edges = self.base.edges.clone();
    }

    pub fn restore_original_edges(&mut self) {
        for (id, edge) in self.original_edges.drain() {
            self.base.edges.insert(id, edge);
        }
    }

    pub fn has_original_edges(&self) -> bool {
        !self.original_edges.is_empty()
    }

    pub fn create_graph_with_original_edges(&self) -> Graph {
        let mut g = Graph::default();
        for (id, v) in &self.base.vertices {
            g.add_vertex_i(*id, v.clone());
        }
        for (id, edge) in &self.original_edges {
            g.add_edge_i(*id, edge.clone());
        }
        g
    }
}

impl BayesSolver<'_> {
    //     Algorithm 5.1 Updating the Bayes tree by recalculating a new Bayes
    // tree from all affected cliques.
    // 1: function UpdateBayesTree(Bayes tree T , new factor f (J ))
    // 2:
    // For each affected variable in J :
    // 3:
    // Remove corresponding clique and all parent cliques up to root.
    // 4:
    // Store orphaned sub-trees Torph of removed cliques.
    // 5:
    // Convert removed cliques to factor graph and add factor f (J ).
    // 6:
    // Eliminate the factor graph into a chordal Bayes net (using any
    // convenient ordering).
    // 7:
    // Create a new Bayes tree T ' from this new chordal Bayes net.
    // 8:
    // Insert the orphans Torph back into the new Bayes tree T '.
    // 9:
    // return the updated Bayes Tree T '.
    pub fn update_bayes_tree(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        mut new_factors: Vec<Box<dyn EdgeTrait>>,
    ) {
        // Add new vertices to the graph
        for (vid, v) in new_vertices.iter().cloned() {
            self.base.add_vertex_i(vid, v);
        }

        // Compute jacobians for the new data
        self.base.compute_vertex_map();
        self.base.compute_edge_map();

        // Check if any new factor is a loop closure (connects two existing vertices)
        let has_loop_closure = new_factors.iter().any(|f| {
            let verts = f.get_vertices();
            verts.len() >= 2 && new_vertices.iter().all(|(vid, _)| !verts.contains(vid))
        });

        // Add new factors to the graph
        for f in new_factors.drain(..) {
            let _eid = self.base.add_edge_i(self.base.get_edge_id(), f);
        }

        // Save ALL current edges ONCE, before any elimination replaces them with marginals
        if !self.has_original_edges() {
            self.save_original_edges();
        }

        // Relinearize ALL edges at current state
        self.base.compute_all_jacobians();

        let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();

        if has_loop_closure {
            // Use LM-style iteration for loop closures
            let mut lambda = 1e-3;
            let mut prev_chi2 = self.base.get_chi2();

            for _iter in 0..20 {
                let saved_state = self.base.save_state();

                self.base.compute_all_jacobians();
                let mut graph_clone = self.base.clone();
                let net = BayesSolver::<'_>::eliminate_all(&mut graph_clone, Some(lambda));
                self.net = net.clone();
                self.back_substitute_and_update(net, &vertex_ids);

                let trial_chi2 = self.base.get_chi2();

                if trial_chi2 < prev_chi2 {
                    lambda = (lambda / 2.0).max(1e-8);
                    prev_chi2 = trial_chi2;
                    if (prev_chi2 - trial_chi2).abs() < 1e-4 {
                        break;
                    }
                } else {
                    self.base.restore_from_state(&saved_state);
                    lambda *= 4.0;
                    if lambda > 1e6 {
                        break;
                    }
                }
            }
        } else {
            // Single pass for odometry-only steps
            let mut graph_clone = self.base.clone();
            let net = BayesSolver::<'_>::eliminate_all(&mut graph_clone, None);
            self.net = net.clone();
            self.back_substitute_and_update(net, &vertex_ids);
        }
    }

    fn perform_variable_elimination_impl(
        &self,
        factors: Vec<Box<dyn EdgeTrait>>,
        curr_id: usize,
        lambda: Option<f64>,
    ) -> (MarginalEdge, GaussianConditional) {
        let mut variables = HashSet::new();
        variables.insert(curr_id);
        for f in &factors {
            for v_id in f.get_vertices() {
                variables.insert(v_id);
            }
        }

        let mut sorted_vars: Vec<usize> = variables.into_iter().collect();
        sorted_vars.sort_unstable();

        if let Some(pos) = sorted_vars.iter().position(|&x| x == curr_id) {
            sorted_vars.swap(0, pos);
        }

        let mut offsets = HashMap::new();
        let mut total_dim = 0;
        for &v_id in &sorted_vars {
            let dim = self.base.vertices[&v_id].get_optim_size();
            offsets.insert(v_id, (total_dim, dim));
            total_dim += dim;
        }

        let target_dim = offsets[&curr_id].1;
        let separator_dim = total_dim - target_dim;

        let mut big_h = na::DMatrix::zeros(total_dim, total_dim);
        let mut big_b = na::DVector::zeros(total_dim);

        for f in &factors {
            let f_vars = f.get_vertices();
            let f_h = f.get_hessian();

            let expected_dim: usize = f_vars
                .iter()
                .map(|v_id| self.base.vertices[v_id].get_optim_size())
                .sum();

            assert!(
                f_h.is_square(),
                "Factor Hessian must be square! Got {}x{}",
                f_h.nrows(),
                f_h.ncols()
            );

            assert_eq!(
                f_h.nrows(),
                expected_dim,
                "Dimension mismatch in factor assembly"
            );

            let vvec = self.base.query_vertices(&f_vars);
            let f_b = f.get_b_vec(&vvec);

            let mut local_row_offset = 0;
            for &v_row in &f_vars {
                let (global_row, row_dim) = offsets[&v_row];
                let mut local_col_offset = 0;
                for &v_col in &f_vars {
                    let (global_col, col_dim) = offsets[&v_col];

                    let block = f_h.view((local_row_offset, local_col_offset), (row_dim, col_dim));
                    let mut v = big_h.view_mut((global_row, global_col), (row_dim, col_dim));
                    v += &block;

                    local_col_offset += col_dim;
                }
                let b_block = f_b.rows(local_row_offset, row_dim);
                let mut v = big_b.rows_mut(global_row, row_dim);
                v += &b_block;
                local_row_offset += row_dim;
            }
        }

        if let Some(lam) = lambda {
            for i in 0..target_dim {
                big_h[(i, i)] += lam;
            }
        }

        let h_tt = big_h.view((0, 0), (target_dim, target_dim));
        let h_ts = big_h.view((0, target_dim), (target_dim, separator_dim));
        let h_st = big_h.view((target_dim, 0), (separator_dim, target_dim));
        let h_ss = big_h.view((target_dim, target_dim), (separator_dim, separator_dim));

        let b_t = big_b.rows(0, target_dim);
        let b_s = big_b.rows(target_dim, separator_dim);

        let chol = h_tt.clone_owned().cholesky().unwrap_or_else(|| {
            let diag_max = h_tt.diagonal().amax();
            for scale in [1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0] {
                let mut h_tt_reg = h_tt.clone_owned();
                let eps = scale * diag_max.max(1.0);
                for i in 0..h_tt_reg.nrows() {
                    h_tt_reg[(i, i)] += eps;
                }
                if let Some(c) = h_tt_reg.cholesky() {
                    return c;
                }
            }
            panic!("Htt not PSD even after aggressive regularization")
        });

        let g = chol.solve(&b_t);
        let gg = chol.solve(&h_ts);

        let mut h_marginal = h_ss.into_owned() - (h_st * &gg);
        h_marginal = (&h_marginal + h_marginal.transpose()) * 0.5;

        let b_marginal = b_s.into_owned() - (h_st * &g);

        let neighbor_ids: Vec<usize> = sorted_vars.into_iter().skip(1).collect();

        (
            MarginalEdge {
                neighbor_ids: neighbor_ids.clone(),
                h_marginal,
                b_marginal,
                jac: na::DMatrix::identity(separator_dim, separator_dim),
                delta: na::DVector::zeros(separator_dim),
            },
            GaussianConditional {
                target_id: curr_id,
                neighbor_ids,
                g,
                gg,
            },
        )
    }

    fn eliminate_one(
        &mut self,
        curr_id: usize,
        lambda: Option<f64>,
    ) -> Option<GaussianConditional> {
        let (adj_edges_ids, _adj_vertices_ids) = self.base.find_adjacent(curr_id);

        let mut factors_to_combine = Vec::new();
        for key in &adj_edges_ids {
            if let Some(f) = self.base.edges.remove(key) {
                factors_to_combine.push(f);
            }
        }

        assert!(adj_edges_ids.len() == factors_to_combine.len());

        if !factors_to_combine.is_empty() {
            let (new_factor, conditional) =
                self.perform_variable_elimination_impl(factors_to_combine, curr_id, lambda);
            self.base.add_edge(new_factor);
            self.base.vertices.remove(&curr_id);
            return Some(conditional);
        }
        None
    }

    fn eliminate_all(graph: &mut Graph, lambda: Option<f64>) -> BayesNet {
        let v_ids: Vec<usize> = graph.compute_order().into_iter().collect();

        let mut net = BayesNet::default();

        //TODO: Cheap cast but I dont like this interface
        //or at least that its not consitent wtih graphsolver
        let mut bayes_solver = BayesSolver::new(graph);

        for j in &v_ids {
            let sep = bayes_solver.eliminate_one(*j, lambda);
            net.push(sep);
        }
        net
    }

    fn back_substitute_and_update(&mut self, net: BayesNet, vertex_ids: &[usize]) {
        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
        for cond in net.into_iter().rev() {
            let cond = match cond {
                Some(c) => c,
                None => continue,
            };

            let mut separator_delta = na::DVector::zeros(cond.gg.ncols());
            let mut cursor = 0;

            for n_id in &cond.neighbor_ids {
                let dim = self.base.vertices[n_id].get_optim_size();
                if let Some(d_neighbor) = deltas.get(n_id) {
                    separator_delta.rows_mut(cursor, dim).copy_from(d_neighbor);
                }
                cursor += dim;
            }

            let delta_j = &cond.g - (&cond.gg * &separator_delta);
            deltas.insert(cond.target_id, delta_j);
        }

        for key in vertex_ids {
            let Some(d) = deltas.get(key) else { continue };
            if let Some(vertex) = self.base.vertices.get_mut(key) {
                if vertex.is_optimizable() {
                    vertex.delta_update(d);
                }
            }
        }
    }

    pub fn build_tree(&mut self) {
        self.base.compute_all_jacobians();
        let mut graph_clone = self.base.clone();
        self.net = BayesSolver::<'_>::eliminate_all(&mut graph_clone, None);
    }

    pub fn solve_with_damping(&mut self, lambda: f64) -> f64 {
        let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
        let net_clone = self.net.clone();
        self.back_substitute_with_damping(lambda, &net_clone, &vertex_ids);
        self.base.get_chi2()
    }

    fn back_substitute_with_damping(&mut self, lambda: f64, net: &BayesNet, vertex_ids: &[usize]) {
        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
        for cond in net.into_iter().rev() {
            let cond = match cond {
                Some(c) => c,
                None => continue,
            };

            let mut separator_delta = na::DVector::zeros(cond.gg.ncols());
            let mut cursor = 0;

            for n_id in &cond.neighbor_ids {
                let dim = self.base.vertices[n_id].get_optim_size();
                if let Some(d_neighbor) = deltas.get(n_id) {
                    separator_delta.rows_mut(cursor, dim).copy_from(d_neighbor);
                }
                cursor += dim;
            }

            let target_dim = cond.gg.nrows();
            let mut gg_lambda = cond.gg.clone();
            for i in 0..target_dim {
                gg_lambda[(i, i)] += lambda;
            }
            let g_lambda = cond.g.clone();

            let delta_j = &g_lambda - (&gg_lambda * &separator_delta);

            let chol = gg_lambda.cholesky().unwrap_or_else(|| {
                let mut gg_reg = cond.gg.clone();
                for i in 0..target_dim {
                    gg_reg[(i, i)] += lambda;
                }
                let eps = 1e-4 * gg_reg.diagonal().amax().max(1.0);
                for i in 0..gg_reg.nrows() {
                    gg_reg[(i, i)] += eps;
                }
                gg_reg
                    .cholesky()
                    .expect("GG not PSD even after regularization")
            });
            let delta_t = chol.solve(&delta_j);
            deltas.insert(cond.target_id, delta_t);
        }

        for key in vertex_ids {
            let Some(d) = deltas.get(key) else { continue };
            if let Some(vertex) = self.base.vertices.get_mut(key) {
                if vertex.is_optimizable() {
                    vertex.delta_update(d);
                }
            }
        }
    }

    pub fn solve_bayes(&mut self, lambda: Option<f64>) -> f64 {
        self.base.compute_all_jacobians();

        let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
        let mut graph_clone = self.base.clone();
        self.net = BayesSolver::<'_>::eliminate_all(&mut graph_clone, lambda);

        self.back_substitute_and_update(self.net.clone(), &vertex_ids);
        self.base.get_chi2()
    }

    pub fn solve_bayes_incremental(&mut self) -> f64 {
        self.base.compute_all_jacobians();

        let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
        let mut graph_clone = self.base.clone();
        self.net = BayesSolver::<'_>::eliminate_all(&mut graph_clone, None);

        self.back_substitute_and_update(self.net.clone(), &vertex_ids);
        self.base.get_chi2()
    }
}

// ---------------------------------------------------------------------------
// Gauss-Newton solver
// ---------------------------------------------------------------------------
//

impl SolverTraits<GN> for BayesSolver<'_> {
    fn solve(&mut self, opts: GNOpts) -> SolveResult {
        let initial_chi = self.base.get_chi2();

        for _i in 0..opts.max_iter {
            let curr_chi = self.solve_bayes(None);
            println!("Bayes net GM step: chi2 = {curr_chi}");
        }

        let final_chi = self.base.get_chi2();

        println!("GN: initial={}, final={}", initial_chi, final_chi);

        SolveResult {
            chi: final_chi,
            err: self.base.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

// ---------------------------------------------------------------------------
// Levenberg–Marquardt solver
// ---------------------------------------------------------------------------

impl SolverTraits<LM> for BayesSolver<'_> {
    fn solve(&mut self, opts: LMOpts) -> SolveResult {
        let mut lambda = opts.lambda_init;
        let mut prev_chi2 = self.base.get_chi2();
        let mut stop_reason = StopReason::IterReached;

        for _iter in 0..opts.max_iter {
            let saved_state = self.base.save_state();

            self.base.compute_all_jacobians();
            let mut graph_clone = self.base.clone();
            let net = BayesSolver::<'_>::eliminate_all(&mut graph_clone, Some(lambda));

            let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
            self.back_substitute_and_update(net.clone(), &vertex_ids);

            let trial_chi2 = self.base.get_chi2();
            let actual = prev_chi2 - trial_chi2;

            if actual > 0.0 {
                self.net = net;
                lambda = (lambda / opts.lambda_factor).max(opts.lambda_min);
                prev_chi2 = trial_chi2;

                println!("LM iter accepted: chi2={trial_chi2:.6e} lambda={lambda:.3e}");

                if actual.abs() < opts.chi2_tol {
                    stop_reason = StopReason::ChiThresh;
                    break;
                }
            } else {
                self.base.restore_from_state(&saved_state);
                lambda *= opts.lambda_factor;

                println!("LM iter rejected: chi2={trial_chi2:.6e} lambda={lambda:.3e}");

                if lambda > opts.lambda_max {
                    stop_reason = StopReason::MaxLambda;
                    break;
                }
            }
        }

        let final_chi = self.base.get_chi2();
        self.base.compute_edge_map();
        SolveResult {
            chi: final_chi,
            err: self.base.get_residual().norm(),
            stop_reason,
        }
    }
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]
    use crate::io::parse_to_solver;
    use crate::solvers::bayes_solver::BayesSolver;
    use crate::solvers::solver_traits::{LM, LMOpts, SolverTraits, SolverTraitsInterface};

    #[test]
    fn mit_bayes() {
        let mut s = parse_to_solver("./src/io/data/MIT.g2o".to_string()).unwrap();
        let gauge = *s.vertices.keys().max().unwrap();
        let gauge_min = *s.vertices.keys().min().unwrap();

        let v = s.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let initial_chi2 = s.get_chi2();
        println!("initial chi2 = {}", initial_chi2);

        let mut bayes_solver = BayesSolver::new(&mut s);
        for i in 0..5 {
            let chi2 = bayes_solver.solve_bayes(None);
            println!("{} , {}", i, chi2);
        }

        let final_chi2 = s.get_chi2();
        println!("Bayes after 5 iterations: chi2 = {}", final_chi2);

        assert!(
            final_chi2 < initial_chi2,
            "Bayes should improve chi2: initial={}, final={}",
            initial_chi2,
            final_chi2
        );
    }

    #[test]
    fn sphere_bayes() {
        let mut s = parse_to_solver("./src/io/data/sphere.g2o".to_string()).unwrap();
        let gauge = *s.vertices.keys().max().unwrap();
        let gauge_min = *s.vertices.keys().min().unwrap();

        let v = s.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let initial_chi2 = s.get_chi2();
        println!("initial chi2 = {}", initial_chi2);

        let mut bayes_solver = BayesSolver::new(&mut s);
        for i in 0..20 {
            let chi2 = bayes_solver.solve_bayes(None);
            println!("{} , {}", i, chi2);
        }

        let final_chi2 = s.get_chi2();
        println!("Bayes after 20 iterations: chi2 = {}", final_chi2);

        assert!(
            final_chi2 < initial_chi2,
            "Bayes should improve chi2: initial={}, final={}",
            initial_chi2,
            final_chi2
        );
    }

    #[test]
    fn mit_lm() {
        let mut s = parse_to_solver("./src/io/data/MIT.g2o".to_string()).unwrap();
        let gauge = *s.vertices.keys().max().unwrap();
        let gauge_min = *s.vertices.keys().min().unwrap();

        let v = s.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let initial_chi2 = s.get_chi2();
        println!("LM initial chi2 = {}", initial_chi2);

        let mut solver = BayesSolver::new(&mut s);
        let opts = LMOpts {
            max_iter: 20,
            chi2_tol: 1e-2,
            step_tol: 1e-2,
            ..Default::default()
        };
        let result = SolverTraits::<LM>::solve(&mut solver, opts);

        println!("LM final chi2 = {}", result.chi);
        assert!(
            result.chi < initial_chi2,
            "LM should improve chi2: initial={}, final={}",
            initial_chi2,
            result.chi
        );
    }

    #[test]
    fn sphere_lm() {
        let mut s = parse_to_solver("./src/io/data/sphere.g2o".to_string()).unwrap();
        let gauge = *s.vertices.keys().max().unwrap();
        let gauge_min = *s.vertices.keys().min().unwrap();

        let v = s.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let initial_chi2 = s.get_chi2();
        println!("LM initial chi2 = {}", initial_chi2);

        let mut solver = BayesSolver::new(&mut s);
        let result = SolverTraits::<LM>::solve(&mut solver, LMOpts::default());

        println!("LM final chi2 = {}", result.chi);
        assert!(
            result.chi < initial_chi2,
            "LM should improve chi2: initial={}, final={}",
            initial_chi2,
            result.chi
        );
    }
}
