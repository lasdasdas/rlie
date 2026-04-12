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
}

impl<'a> BayesSolver<'a> {
    pub fn new(g: &'a mut Graph) -> Self {
        BayesSolver {
            base: g,
            net: BayesNet::default(),
        }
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
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) {
        // Step 1-2: Identify affected variables J from new factors
        let mut affected_vars: HashSet<usize> = HashSet::new();
        for f in &new_factors {
            for v_id in f.get_vertices() {
                affected_vars.insert(v_id);
            }
        }

        // Build parent-child relationships from the existing net.
        // Map: target_id -> index in self.net
        let mut target_to_idx: HashMap<usize, usize> = HashMap::new();
        for (i, cond) in self.net.iter().enumerate() {
            if let Some(c) = cond {
                target_to_idx.insert(c.target_id, i);
            }
        }

        // Build children map: target_id -> Vec of child target_ids
        let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
        for cond in self.net.iter().flatten() {
            for &n_id in &cond.neighbor_ids {
                if let Some(&parent_idx) = target_to_idx.get(&n_id) {
                    if let Some(parent_cond) = &self.net[parent_idx] {
                        children
                            .entry(parent_cond.target_id)
                            .or_default()
                            .push(cond.target_id);
                    }
                }
            }
        }

        // Step 3: Find affected cliques and all ancestors up to root.
        // A clique is affected if its variables (target + neighbors) intersect J.
        let mut removed_targets: HashSet<usize> = HashSet::new();

        // Find initially affected cliques
        let mut initial_affected: Vec<usize> = Vec::new();
        for cond in self.net.iter().flatten() {
            let mut clique_vars: HashSet<usize> = HashSet::from_iter([cond.target_id]);
            clique_vars.extend(cond.neighbor_ids.iter().copied());
            if clique_vars.iter().any(|v| affected_vars.contains(v)) {
                initial_affected.push(cond.target_id);
            }
        }

        // Walk up from each affected clique to root
        for &target in &initial_affected {
            let mut current = target;
            loop {
                removed_targets.insert(current);
                // Find parent: the conditional whose target is one of current's neighbors
                let Some(current_cond) = target_to_idx
                    .get(&current)
                    .and_then(|&i| self.net[i].as_ref())
                else {
                    break;
                };
                let parent = current_cond
                    .neighbor_ids
                    .iter()
                    .find(|&&n| target_to_idx.contains_key(&n));
                match parent {
                    Some(&p) => current = p,
                    None => break,
                }
            }
        }

        // Step 4: Store orphaned sub-trees.
        // Orphans are children of removed nodes that are NOT themselves removed.
        let mut orphans: Vec<GaussianConditional> = Vec::new();
        for &removed_target in &removed_targets {
            if let Some(child_list) = children.get(&removed_target) {
                for &child_target in child_list {
                    if !removed_targets.contains(&child_target) {
                        if let Some(&idx) = target_to_idx.get(&child_target) {
                            if let Some(c) = &self.net[idx] {
                                orphans.push(c.clone());
                            }
                        }
                    }
                }
            }
        }

        // Step 5: Convert removed cliques to factor graph and add new factors.
        // Collect all variables in the removed subgraph
        let mut subgraph = Graph::default();

        // Add removed vertices to subgraph
        for &target in &removed_targets {
            if let Some(v) = self.base.vertices.remove(&target) {
                subgraph.add_vertex_i(target, v);
            }
        }

        // Add new vertices to subgraph
        for (id, vertex) in new_vertices {
            subgraph.add_vertex_i(id, vertex);
        }

        // Add new factors to subgraph
        for f in new_factors {
            let newid = subgraph.get_edge_id();
            subgraph.add_edge_i(newid, f);
        }

        // Ensure all vertices referenced by new factors exist in the subgraph
        let missing_vertices: HashSet<_> = subgraph
            .edges
            .values()
            .flat_map(|edge| edge.get_vertices())
            .filter(|v_id| !subgraph.vertices.contains_key(v_id))
            .collect();
        for v_id in missing_vertices {
            if let Some(v) = self.base.vertices.get(&v_id) {
                let mut v_clone = v.clone();
                v_clone.optimizable(false);
                subgraph.add_vertex_i(v_id, v_clone);
            }
        }

        // Also collect separator vertices (neighbors of removed targets not in removed_targets)
        // These are needed for jacobian computation but should not be eliminated.
        let mut separator_vars: HashSet<usize> = HashSet::new();
        let mut edge_id_mapping: HashMap<usize, usize> = HashMap::new();
        let edge_ids_to_remove: Vec<usize> = self
            .base
            .edges
            .keys()
            .copied()
            .filter(|&edge_id| {
                if let Some(edge) = self.base.edges.get(&edge_id) {
                    let has_affected = edge
                        .get_vertices()
                        .iter()
                        .any(|v| removed_targets.contains(v));
                    if has_affected {
                        for v in edge.get_vertices() {
                            if !removed_targets.contains(&v) {
                                separator_vars.insert(v);
                            }
                        }
                    }
                    has_affected
                } else {
                    false
                }
            })
            .collect();

        // Add separator vertices to subgraph (as non-optimizable)
        for &v_id in &separator_vars {
            if !subgraph.vertices.contains_key(&v_id) {
                if let Some(v) = self.base.vertices.get(&v_id) {
                    let mut v_clone = v.clone();
                    v_clone.optimizable(false);
                    subgraph.add_vertex_i(v_id, v_clone);
                }
            }
        }

        for edge_id in edge_ids_to_remove {
            if let Some(edge) = self.base.edges.remove(&edge_id) {
                let newid = subgraph.get_edge_id();
                subgraph.add_edge_i(newid, edge);
                edge_id_mapping.insert(newid, edge_id);
            }
        }

        // Remove affected conditionals from the net
        for cond in self.net.iter_mut() {
            if let Some(c) = cond {
                if removed_targets.contains(&c.target_id) {
                    *cond = None;
                }
            }
        }

        // Compute jacobians before elimination
        subgraph.compute_vertex_map();
        subgraph.compute_edge_map();
        subgraph.compute_all_jacobians();

        // Step 6: Eliminate a clone of the subgraph into a chordal Bayes net
        // (eliminate_all mutates the graph by removing vertices)
        let mut subgraph_for_elim = subgraph.clone();
        let subgraph_net = BayesSolver::eliminate_all(&mut subgraph_for_elim, None);

        // Step 7: Create new Bayes tree from the new chordal Bayes net.
        // Step 8: Insert orphans back into the new Bayes tree.
        // Re-add eliminated vertices and marginal edges back to the main graph
        for (v_id, vertex) in subgraph.vertices {
            if !self.base.vertices.contains_key(&v_id) {
                self.base.add_vertex_i(v_id, vertex);
            }
        }
        for (edge_id, edge) in subgraph.edges {
            if !self.base.edges.contains_key(&edge_id) {
                self.base.add_edge_i(edge_id, edge);
            }
        }

        // Build set of eliminated vertex IDs for lookup
        let eliminated_ids: HashSet<usize> =
            subgraph_net.iter().flatten().map(|c| c.target_id).collect();

        // Remove old conditionals for eliminated vertices from the net
        let mut new_net: BayesNet = self
            .net
            .iter()
            .filter_map(|c| {
                if let Some(cond) = c {
                    if eliminated_ids.contains(&cond.target_id) {
                        None
                    } else {
                        Some(Some(cond.clone()))
                    }
                } else {
                    Some(None)
                }
            })
            .collect();

        // Add new conditionals from subgraph elimination
        for cond in subgraph_net {
            if let Some(c) = cond {
                new_net.push(Some(c));
            }
        }

        // Add orphaned conditionals back (these are for vertices that were NOT re-eliminated)
        for orphan in orphans {
            new_net.push(Some(orphan));
        }

        // Update the net with the merged result
        self.net = new_net;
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
            let mut h_tt_reg = h_tt.clone_owned();
            let eps = 1e-4 * h_tt_reg.diagonal().amax().max(1.0);
            for i in 0..h_tt_reg.nrows() {
                h_tt_reg[(i, i)] += eps;
            }
            h_tt_reg
                .cholesky()
                .expect("Htt not PSD even after regularization")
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

        // Only do back-substitution on existing net - don't rebuild!
        let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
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
        let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();

        self.base.compute_all_jacobians();
        let mut graph_clone = self.base.clone();
        self.net = BayesSolver::<'_>::eliminate_all(&mut graph_clone, None);
        let net_cache = self.net.clone();

        let mut stop_reason = StopReason::IterReached;

        for _iter in 0..opts.max_iter {
            let saved_state = self.base.save_state();
            self.back_substitute_with_damping(lambda, &net_cache, &vertex_ids);
            let trial_chi2 = self.base.get_chi2();

            let actual = prev_chi2 - trial_chi2;

            if actual > 0.0 {
                lambda = (lambda / opts.lambda_factor).max(opts.lambda_min);
                let chi2_reduction = actual.abs();
                prev_chi2 = trial_chi2;

                println!("LM iter accepted: chi2={trial_chi2:.6e} lambda={lambda:.3e}");

                if chi2_reduction < opts.chi2_tol {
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
