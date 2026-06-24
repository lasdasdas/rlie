#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]

use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::EdgeTrait;
use crate::edges::edge::EdgeTraitBase;
use crate::edges::marginal_edge::{GaussianConditional, MarginalEdge};
use crate::solvers::solver_traits::SolverTraitsInterface;
use crate::vertices::vertex::VertexTrait;

use crate::solvers::{
    graph::Graph,
    solver_traits::{GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason},
};

pub type BayesNet = Vec<Option<GaussianConditional>>;

// ---------------------------------------------------------------------------
// Bayes tree data structures
// ---------------------------------------------------------------------------

/// One node in the Bayes tree.  Each clique owns the conditional for its
/// *front* variable (the one eliminated to create this clique) plus the set
/// of separator variables it shares with its parent.
#[derive(Clone)]
pub struct Clique {
    pub id: usize,
    /// The variable eliminated to create this clique.
    pub front: usize,
    /// Separator: variables shared with the parent clique.
    pub separator: Vec<usize>,
    /// Gaussian conditional P(front | separator) from elimination.
    pub conditional: GaussianConditional,
    /// The marginal factor left in the graph after elimination.
    /// Stored so it can be re-inserted as a prior when this clique is removed.
    pub marginal: MarginalEdge,
}

#[derive(Clone, Default)]
pub struct BayesTree {
    pub cliques: HashMap<usize, Clique>,
    /// child_id → parent_id
    pub parent: HashMap<usize, usize>,
    /// parent_id → [child_ids]
    pub children: HashMap<usize, Vec<usize>>,
    /// variable id → clique id whose *front* is that variable
    pub var_to_clique: HashMap<usize, usize>,
    next_id: usize,
}

impl BayesTree {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a new clique and wire up parent/child links via the separator.
    pub fn add_clique(&mut self, clique: Clique) -> usize {
        let id = clique.id;
        let front = clique.front;
        let separator = clique.separator.clone();

        self.cliques.insert(id, clique);
        self.var_to_clique.insert(front, id);

        // Parent is the first separator variable whose front-owner already exists
        for &sep_var in &separator {
            if let Some(&parent_id) = self.var_to_clique.get(&sep_var) {
                self.parent.insert(id, parent_id);
                self.children.entry(parent_id).or_default().push(id);
                break;
            }
        }
        id
    }

    pub fn find_clique(&self, var: usize) -> Option<usize> {
        self.var_to_clique.get(&var).copied()
    }

    /// Walk from `clique_id` to the root, returning every clique id on the
    /// path (inclusive of both endpoints).
    pub fn path_to_root(&self, clique_id: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = clique_id;
        loop {
            path.push(cur);
            match self.parent.get(&cur) {
                Some(&p) => cur = p,
                None => break,
            }
        }
        path
    }

    /// Remove the given clique ids.  Returns the ids of children whose own
    /// parent was removed (orphans that need re-attaching later).
    pub fn remove_cliques(&mut self, to_remove: &HashSet<usize>) -> Vec<usize> {
        let mut orphans = Vec::new();

        for &id in to_remove {
            if let Some(&parent_id) = self.parent.get(&id) {
                if let Some(siblings) = self.children.get_mut(&parent_id) {
                    siblings.retain(|&c| c != id);
                }
            }
            if let Some(kids) = self.children.remove(&id) {
                for kid in kids {
                    if !to_remove.contains(&kid) {
                        orphans.push(kid);
                        self.parent.remove(&kid);
                    }
                }
            }
            if let Some(c) = self.cliques.remove(&id) {
                self.var_to_clique.remove(&c.front);
            }
            self.parent.remove(&id);
        }
        orphans
    }

    /// Re-attach orphan cliques to the updated tree by finding which new
    /// clique owns their first separator variable.
    pub fn reattach_orphans(&mut self, orphan_ids: &[usize]) {
        for &oid in orphan_ids {
            let separator = match self.cliques.get(&oid) {
                Some(c) => c.separator.clone(),
                None => continue,
            };
            for sep_var in &separator {
                if let Some(&new_parent) = self.var_to_clique.get(sep_var) {
                    self.parent.insert(oid, new_parent);
                    self.children.entry(new_parent).or_default().push(oid);
                    break;
                }
            }
        }
    }

    pub fn next_clique_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
}

// ---------------------------------------------------------------------------
// BayesSolver
// ---------------------------------------------------------------------------

pub struct BayesSolver<'a> {
    pub base: &'a mut Graph,
    pub net: BayesNet,
    pub bayes_tree: BayesTree,
    /// Snapshot of all measurement factors before elimination replaces them
    /// with marginals.  Kept for SparseSolver comparison.
    original_edges: HashMap<usize, Box<dyn EdgeTrait>>,
}

impl<'a> BayesSolver<'a> {
    pub fn new(g: &'a mut Graph) -> Self {
        BayesSolver {
            base: g,
            net: BayesNet::default(),
            bayes_tree: BayesTree::new(),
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

// ---------------------------------------------------------------------------
// Core variable elimination
// ---------------------------------------------------------------------------

impl BayesSolver<'_> {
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
                    let mut b_view = big_h.view_mut((global_row, global_col), (row_dim, col_dim));
                    b_view += &block;
                    local_col_offset += col_dim;
                }
                let b_block = f_b.rows(local_row_offset, row_dim);
                let mut v = big_b.rows_mut(global_row, row_dim);
                v += &b_block;
                local_row_offset += row_dim;
            }
        }

        // LM damping on target block only — correct placement before Schur complement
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
            // Check for NaN/Inf
            let has_nan = h_tt.iter().any(|x| x.is_nan());
            let has_inf = h_tt.iter().any(|x| x.is_infinite());
            if has_nan || has_inf {
                panic!("H_tt contains NaN or Inf: nan={has_nan}, inf={has_inf}");
            }

            let diag_max = h_tt.diagonal().amax();

            for scale in [1e-4_f64, 1e-2, 1e-1, 1.0, 10.0, 100.0] {
                let mut h_reg = h_tt.clone_owned();
                let eps = scale * diag_max.max(1.0);
                for i in 0..h_reg.nrows() {
                    h_reg[(i, i)] += eps;
                }
                if let Some(c) = h_reg.cholesky() {
                    return c;
                }
            }

            // Print more debug info
            println!("H_tt not PSD. diag_max={diag_max:.6e}");
            println!("H_tt matrix:\n{h_tt:.6e}");

            // Debug: print the factors
            println!("Debug: factors for curr_id={curr_id}:");
            for (idx, f) in factors.iter().enumerate() {
                let info = f.get_info();
                let j0 = f.get_jacobian(0);
                let j1 = f.get_jacobian(1);
                println!("  Factor {idx}: info diagonal = {:?}", info.diagonal());
                println!("    j0 = {j0:.3e}");
                println!("    j1 = {j1:.3e}");
            }

            panic!("H_tt not PSD even after aggressive regularisation")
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
                l: chol.l().into_owned(),
            },
        )
    }

    fn eliminate_one(
        &mut self,
        curr_id: usize,
        lambda: Option<f64>,
    ) -> Option<GaussianConditional> {
        let (adj_edge_ids, _) = self.base.find_adjacent(curr_id);
        let mut factors = Vec::new();
        for key in &adj_edge_ids {
            if let Some(f) = self.base.edges.remove(key) {
                factors.push(f);
            }
        }
        assert_eq!(adj_edge_ids.len(), factors.len());
        if factors.is_empty() {
            return None;
        }
        let (marginal, cond) = self.perform_variable_elimination_impl(factors, curr_id, lambda);
        if !marginal.neighbor_ids.is_empty() {
            self.base.add_edge(marginal);
        }
        self.base.vertices.remove(&curr_id);
        Some(cond)
    }

    /// Eliminate one variable and also return the `MarginalEdge` for storage
    /// in the Bayes tree clique record.
    fn eliminate_one_with_marginal(
        &mut self,
        curr_id: usize,
        lambda: Option<f64>,
    ) -> Option<(GaussianConditional, MarginalEdge)> {
        let (adj_edge_ids, _) = self.base.find_adjacent(curr_id);
        let mut factors = Vec::new();
        for key in &adj_edge_ids {
            if let Some(f) = self.base.edges.remove(key) {
                factors.push(f);
            }
        }
        assert_eq!(adj_edge_ids.len(), factors.len());
        if factors.is_empty() {
            return None;
        }
        let (marginal, cond) = self.perform_variable_elimination_impl(factors, curr_id, lambda);
        if !marginal.neighbor_ids.is_empty() {
            self.base.add_edge(marginal.clone());
        }
        self.base.vertices.remove(&curr_id);
        Some((cond, marginal))
    }

    /// Full elimination returning only a Bayes net.
    fn eliminate_all(graph: &mut Graph, lambda: Option<f64>) -> BayesNet {
        let v_ids = graph.compute_order();
        let mut net = BayesNet::default();
        let mut solver = BayesSolver::new(graph);
        for j in &v_ids {
            net.push(solver.eliminate_one(*j, lambda));
        }
        net
    }

    /// Full elimination returning a Bayes net *and* a populated `BayesTree`.
    /// The Bayes tree is built in reverse elimination order so that parent
    /// relationships are correctly established (later-eliminated variables
    /// become rootward cliques, and earlier-eliminated ones become children).
    fn eliminate_all_with_tree(graph: &mut Graph, lambda: Option<f64>) -> (BayesNet, BayesTree) {
        let v_ids = graph.compute_order();
        let mut net = BayesNet::default();
        let mut pairs: Vec<Option<(GaussianConditional, MarginalEdge)>> = Vec::new();
        let mut tree = BayesTree::new();
        let mut solver = BayesSolver::new(graph);

        for _j in &v_ids {
            pairs.push(None);
        }

        for (idx, j) in v_ids.iter().enumerate() {
            if let Some(pair) = solver.eliminate_one_with_marginal(*j, lambda) {
                let (ref cond, _) = pair;
                net.push(Some(cond.clone()));
                pairs[idx] = Some(pair);
            } else {
                net.push(None);
            }
        }

        // Build Bayes tree in reverse elimination order so parent
        // relationships based on separator variable front-owners are correct.
        for (i, j) in v_ids.iter().enumerate().rev() {
            if let Some((cond, marginal)) = &pairs[i] {
                let cid = tree.next_clique_id();
                tree.add_clique(Clique {
                    id: cid,
                    front: *j,
                    separator: cond.neighbor_ids.clone(),
                    conditional: cond.clone(),
                    marginal: marginal.clone(),
                });
            }
        }

        (net, tree)
    }

    fn back_substitute_and_update(&mut self, net: BayesNet, vertex_ids: &[usize]) {
        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();

        for cond in net.into_iter().rev() {
            let cond = match cond {
                Some(c) => c,
                None => continue,
            };
            let mut sep_delta = na::DVector::zeros(cond.gg.ncols());
            let mut cursor = 0;
            for n_id in &cond.neighbor_ids {
                let dim = self.base.vertices[n_id].get_optim_size();
                if let Some(d) = deltas.get(n_id) {
                    sep_delta.rows_mut(cursor, dim).copy_from(d);
                }
                cursor += dim;
            }
            deltas.insert(cond.target_id, &cond.g - (&cond.gg * &sep_delta));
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
}

// ---------------------------------------------------------------------------
// iSAM incremental update  (Algorithm 5.1, Kaess et al.)
// ---------------------------------------------------------------------------

impl BayesSolver<'_> {
    /// iSAM incremental update.
    ///
    /// Algorithm 5.1:
    /// 1. Identify affected variables: all variables in new edges that already
    ///    have a clique in the tree, plus any brand-new variables.
    /// 2. For each affected variable walk to the root; collect all cliques on
    ///    those paths as "to remove".
    /// 3. Extract the sub-factor-graph: measurement factors touching the
    ///    affected region, plus the MarginalEdges stored in the removed cliques
    ///    (which encode the information from the rest of the graph).
    /// 4. Remove affected cliques; save orphaned sub-trees.
    /// 5. Re-eliminate the sub-factor-graph, producing new cliques.
    /// 6. Merge new cliques into the tree; re-attach orphans.
    /// 7. Back-substitute the re-eliminated variables.
    pub fn update_bayes_tree(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        mut new_factors: Vec<Box<dyn EdgeTrait>>,
    ) {
        // --- 0. Add new data ------------------------------------------------
        for (vid, v) in new_vertices {
            self.base.add_vertex_i(vid, v);
        }

        // Compute affected existing variables from new factors
        // BEFORE draining them into the graph.
        let mut affected_vars: HashSet<usize> = HashSet::new();
        for f in &new_factors {
            for v in f.get_vertices() {
                if self.bayes_tree.var_to_clique.contains_key(&v) {
                    affected_vars.insert(v);
                }
            }
        }

        // Now add new factors to the graph
        for f in new_factors.drain(..) {
            self.base.add_edge_i(self.base.get_edge_id(), f);
        }

        // Snapshot before any elimination
        self.save_original_edges();

        self.base.compute_vertex_map();
        self.base.compute_edge_map();
        self.base.compute_all_jacobians();

        // First call: full batch build
        if self.bayes_tree.cliques.is_empty() {
            let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
            let mut g = self.base.clone();
            let (net, tree) = BayesSolver::eliminate_all_with_tree(&mut g, None);
            self.net = net.clone();
            self.bayes_tree = tree;
            self.back_substitute_and_update(net, &vertex_ids);
            return;
        }

        // Brand-new variables (no clique yet) are also affected
        for &v in self.base.vertices.keys() {
            if !self.bayes_tree.var_to_clique.contains_key(&v) {
                affected_vars.insert(v);
            }
        }

        // --- 2. Cliques to remove -------------------------------------------
        let mut cliques_to_remove: HashSet<usize> = HashSet::new();
        for &var in &affected_vars {
            if let Some(cid) = self.bayes_tree.find_clique(var) {
                for ancestor in self.bayes_tree.path_to_root(cid) {
                    cliques_to_remove.insert(ancestor);
                }
            }
        }

        // --- 3. Build the sub-factor-graph ----------------------------------
        // Variables: fronts and separators of removed cliques + new variables
        let mut sub_vars: HashSet<usize> = HashSet::new();
        for &cid in &cliques_to_remove {
            if let Some(c) = self.bayes_tree.cliques.get(&cid) {
                sub_vars.insert(c.front);
                sub_vars.extend(c.separator.iter().copied());
            }
        }
        for &v in &affected_vars {
            sub_vars.insert(v);
        }

        let mut sub_graph = Graph::default();
        for &vid in &sub_vars {
            if let Some(v) = self.base.vertices.get(&vid) {
                sub_graph.add_vertex_i(vid, v.clone());
            }
        }

        // Measurement edges that connect only to sub_graph vertices
        for (&eid, edge) in &self.base.edges {
            let verts = edge.get_vertices();
            if verts.iter().all(|v| sub_graph.vertices.contains_key(v))
                && !sub_graph.edges.contains_key(&eid)
            {
                sub_graph.add_edge_i(eid, edge.clone());
            }
        }

        // MarginalEdges from removed cliques — they encode information from
        // the rest of the graph and act as priors on the separator variables.
        // Skip marginals with no neighbors (root clique with zero separator).
        for &cid in &cliques_to_remove {
            if let Some(c) = self.bayes_tree.cliques.get(&cid) {
                if c.marginal.neighbor_ids.is_empty() {
                    continue;
                }
                let verts = c.marginal.get_vertices();
                if verts.iter().all(|v| sub_graph.vertices.contains_key(v)) {
                    let new_eid = sub_graph.get_edge_id();
                    sub_graph.add_edge_i(new_eid, Box::new(c.marginal.clone()));
                }
            }
        }

        sub_graph.compute_vertex_map();
        sub_graph.compute_edge_map();
        sub_graph.compute_all_jacobians();

        // --- 4. Remove cliques; save orphans --------------------------------
        let orphan_clique_ids = self.bayes_tree.remove_cliques(&cliques_to_remove);

        // --- 5. Re-eliminate the sub-graph ----------------------------------
        let id_offset = self.bayes_tree.next_id;
        let (sub_net, mut sub_tree) = BayesSolver::eliminate_all_with_tree(&mut sub_graph, None);

        // --- 6. Merge new cliques; re-attach orphans ------------------------
        // Shift clique IDs to avoid collisions with the existing tree
        let remapped: Vec<Clique> = sub_tree
            .cliques
            .drain()
            .map(|(_, mut c)| {
                c.id += id_offset;
                c
            })
            .collect();

        for clique in remapped {
            self.bayes_tree.next_id = self.bayes_tree.next_id.max(clique.id + 1);
            self.bayes_tree.add_clique(clique);
        }

        self.bayes_tree.reattach_orphans(&orphan_clique_ids);

        // --- 7. Back-substitute re-eliminated variables ---------------------
        let re_elim_vars: Vec<usize> = sub_net
            .iter()
            .filter_map(|c| c.as_ref().map(|c| c.target_id))
            .collect();

        self.back_substitute_and_update(sub_net.clone(), &re_elim_vars);

        // Merge conditionals from the sub-graph re-elimination into self.net,
        // replacing stale entries for the affected variables while preserving
        // the original elimination order for untouched variables.
        for new_cond in &sub_net {
            if let Some(c) = new_cond {
                if let Some(old_pos) = self
                    .net
                    .iter()
                    .position(|oc| matches!(oc, Some(oc) if oc.target_id == c.target_id))
                {
                    self.net[old_pos] = Some(c.clone());
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public batch API
// ---------------------------------------------------------------------------

impl BayesSolver<'_> {
    pub fn build_tree(&mut self) {
        self.base.compute_all_jacobians();
        let mut g = self.base.clone();
        let (net, tree) = BayesSolver::eliminate_all_with_tree(&mut g, None);
        self.net = net;
        self.bayes_tree = tree;
    }

    /// Alias kept for call-site compatibility.
    pub fn solve_bayes_incremental(&mut self) -> f64 {
        self.solve_bayes(None)
    }

    /// One full Gauss-Newton step: relinearize → eliminate → back-substitute.
    pub fn solve_bayes(&mut self, lambda: Option<f64>) -> f64 {
        self.base.compute_all_jacobians();
        let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
        let mut g = self.base.clone();
        self.net = BayesSolver::eliminate_all(&mut g, lambda);
        self.back_substitute_and_update(self.net.clone(), &vertex_ids);
        self.base.get_chi2()
    }
}

// ---------------------------------------------------------------------------
// Gauss-Newton
// ---------------------------------------------------------------------------

impl SolverTraits<GN> for BayesSolver<'_> {
    fn solve(&mut self, opts: GNOpts) -> SolveResult {
        let initial_chi = self.base.get_chi2();
        let mut prev_chi2 = initial_chi;
        for _i in 0..opts.max_iter {
            let chi2 = self.solve_bayes(None);
            println!("GN step: chi2 = {chi2:.6e}");
            if (prev_chi2 - chi2).abs() < opts.chi2_tol {
                println!("GN converged: chi2 = {chi2:.6e}");
                return SolveResult {
                    chi: chi2,
                    err: self.base.get_residual().norm(),
                    stop_reason: StopReason::ChiThresh,
                };
            }
            prev_chi2 = chi2;
        }
        let final_chi = self.base.get_chi2();
        println!("GN: initial={initial_chi:.6e}  final={final_chi:.6e}");
        SolveResult {
            chi: final_chi,
            err: self.base.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

// ---------------------------------------------------------------------------
// Levenberg-Marquardt
// ---------------------------------------------------------------------------

impl SolverTraits<LM> for BayesSolver<'_> {
    fn solve(&mut self, opts: LMOpts) -> SolveResult {
        let mut lambda = opts.lambda_init;
        let mut prev_chi2 = self.base.get_chi2();
        let mut stop_reason = StopReason::IterReached;

        for _iter in 0..opts.max_iter {
            let saved_state = self.base.save_state();
            let saved_net = self.net.clone();

            self.base.compute_all_jacobians();
            let mut g = self.base.clone();
            let net = BayesSolver::eliminate_all(&mut g, Some(lambda));
            let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
            self.back_substitute_and_update(net.clone(), &vertex_ids);

            let trial_chi2 = self.base.get_chi2();
            let improvement = prev_chi2 - trial_chi2;

            if improvement > 0.0 {
                self.net = net;
                lambda = (lambda / opts.lambda_factor).max(opts.lambda_min);
                prev_chi2 = trial_chi2;
                println!("LM accepted: chi2={trial_chi2:.6e}  lambda={lambda:.3e}");
                if improvement.abs() < opts.chi2_tol {
                    stop_reason = StopReason::ChiThresh;
                    break;
                }
            } else {
                self.base.restore_from_state(&saved_state);
                self.net = saved_net;
                lambda *= opts.lambda_factor;
                println!("LM rejected: chi2={trial_chi2:.6e}  lambda={lambda:.3e}");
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod test_io {
    #![allow(unused_variables)]
    use crate::io::parse_to_solver;
    use crate::solvers::bayes_solver::BayesSolver;
    use crate::solvers::solver_traits::{LM, LMOpts, SolverTraits, SolverTraitsInterface};
    use crate::solvers::sparse_solver::SparseSolver;

    fn fix_gauge(s: &mut crate::solvers::graph::Graph) {
        let max = *s.vertices.keys().max().unwrap();
        let min = *s.vertices.keys().min().unwrap();
        s.vertices.get_mut(&max).unwrap().optimizable(false);
        s.vertices.get_mut(&min).unwrap().optimizable(false);
    }

    #[test]
    fn mit_bayes() {
        let mut s = parse_to_solver("./src/io/data/MIT.g2o".to_string()).unwrap();
        fix_gauge(&mut s);
        let initial_chi2 = s.get_chi2();
        println!("initial chi2 = {initial_chi2}");
        let mut solver = BayesSolver::new(&mut s);
        for i in 0..5 {
            println!("{i} , {}", solver.solve_bayes(None));
        }
        let final_chi2 = s.get_chi2();
        println!("Bayes after 5 iterations: chi2 = {final_chi2}");
        assert!(
            final_chi2 < initial_chi2,
            "Bayes should improve chi2: initial={initial_chi2}, final={final_chi2}"
        );
    }

    #[test]
    fn sphere_bayes() {
        let mut s = parse_to_solver("./src/io/data/sphere.g2o".to_string()).unwrap();
        fix_gauge(&mut s);
        let initial_chi2 = s.get_chi2();
        println!("initial chi2 = {initial_chi2}");
        let mut solver = BayesSolver::new(&mut s);
        for i in 0..20 {
            println!("{i} , {}", solver.solve_bayes(None));
        }
        let final_chi2 = s.get_chi2();
        println!("Bayes after 20 iterations: chi2 = {final_chi2}");
        assert!(
            final_chi2 < initial_chi2,
            "Bayes should improve chi2: initial={initial_chi2}, final={final_chi2}"
        );
    }

    #[test]
    fn mit_lm() {
        let mut s = parse_to_solver("./src/io/data/MIT.g2o".to_string()).unwrap();
        fix_gauge(&mut s);
        let initial_chi2 = s.get_chi2();
        println!("LM initial chi2 = {initial_chi2}");
        let mut solver = BayesSolver::new(&mut s);
        let result = SolverTraits::<LM>::solve(
            &mut solver,
            LMOpts {
                max_iter: 20,
                chi2_tol: 1e-2,
                step_tol: 1e-2,
                ..Default::default()
            },
        );
        println!("LM final chi2 = {}", result.chi);
        assert!(
            result.chi < initial_chi2,
            "LM should improve chi2: initial={initial_chi2}, final={}",
            result.chi
        );
    }

    #[test]
    fn sphere_lm() {
        let mut s = parse_to_solver("./src/io/data/sphere.g2o".to_string()).unwrap();
        fix_gauge(&mut s);
        let initial_chi2 = s.get_chi2();
        println!("LM initial chi2 = {initial_chi2}");
        let mut solver = BayesSolver::new(&mut s);
        let result = SolverTraits::<LM>::solve_default(&mut solver);
        println!("LM final chi2 = {}", result.chi);
        assert!(
            result.chi < initial_chi2,
            "LM should improve chi2: initial={initial_chi2}, final={}",
            result.chi
        );
    }

    #[ignore = "slow parse: venice has 3.3M lines"]
    #[test]
    fn venice_sparse() {
        let mut graph = parse_to_solver("./src/io/data/venice_inc_sorted.txt".to_string()).unwrap();
        let n_verts = graph.vertices.len();
        let n_edges = graph.edges.len();
        println!("venice: {n_verts} vertices, {n_edges} edges");

        let max = *graph.vertices.keys().max().unwrap();
        let min = *graph.vertices.keys().min().unwrap();
        graph.vertices.get_mut(&max).unwrap().optimizable(false);
        graph.vertices.get_mut(&min).unwrap().optimizable(false);
        println!("gauge fix: vertex {min} and vertex {max} fixed");

        let initial_chi2 = graph.get_chi2();
        println!("initial chi2 = {initial_chi2:.6e}");
        let mut solver = SparseSolver::new(&mut graph);
        let result = SolverTraits::<LM>::solve(
            &mut solver,
            LMOpts {
                lambda_init: 1e2,
                lambda_max: 1e12,
                max_iter: 50,
                chi2_tol: 1e-4,
                ..Default::default()
            },
        );
        println!("sparse final chi2 = {:.6e}", result.chi);
        assert!(
            result.chi < initial_chi2,
            "Sparse solver should improve chi2: initial={initial_chi2:.6e}, final={:.6e}",
            result.chi
        );
    }

    #[test]
    fn cathedral_sparse() {
        let mut graph =
            parse_to_solver("./src/io/data/cathedral_inc_sorted.txt".to_string()).unwrap();
        let n_verts = graph.vertices.len();
        let n_edges = graph.edges.len();
        println!("cathedral: {n_verts} vertices, {n_edges} edges");

        let max = *graph.vertices.keys().max().unwrap();
        let min = *graph.vertices.keys().min().unwrap();
        graph.vertices.get_mut(&max).unwrap().optimizable(false);
        graph.vertices.get_mut(&min).unwrap().optimizable(false);
        println!("gauge fix: vertex {min} and vertex {max} fixed");

        let initial_chi2 = graph.get_chi2();
        println!("initial chi2 = {initial_chi2:.6e}");
        let mut solver = SparseSolver::new(&mut graph);
        let result = SolverTraits::<LM>::solve(
            &mut solver,
            LMOpts {
                lambda_init: 1e2,
                lambda_max: 1e12,
                max_iter: 50,
                chi2_tol: 1e-4,
                ..Default::default()
            },
        );
        println!("sparse final chi2 = {:.6e}", result.chi);
        assert!(
            result.chi < initial_chi2,
            "Sparse solver should improve chi2: initial={initial_chi2:.6e}, final={:.6e}",
            result.chi
        );
    }
}
