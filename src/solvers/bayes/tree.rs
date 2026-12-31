// Targeted allows: math-variable names and crate-internal visibility are intentional.
#![allow(clippy::similar_names, clippy::redundant_pub_crate)]

//! Bayes-tree container: clique bookkeeping, variable elimination and
//! back-substitution over a [`Graph`].

use std::collections::{HashMap, HashSet};

use nalgebra as na;

use crate::vertices::vertex::VertexTrait;

use super::separator::{GaussianConditional, MarginalEdge};
use crate::solvers::graph::Graph;

#[derive(Clone, Default)]
struct Clique {
    target: usize,
    parent: Option<usize>,
    children: Vec<usize>,
    conditional: GaussianConditional,
    /// Edge id of the separator factor spanning this clique, if it is stored.
    marginal_edge_id: Option<usize>,
}

#[derive(Default)]
struct EliminationScratch {
    sorted_vars: Vec<usize>,
    absorbed: Vec<usize>,
    block_offsets: Vec<usize>,
    optimized: Vec<bool>,
    big_h: na::DMatrix<f64>,
    big_b: na::DVector<f64>,
    h_tt: na::DMatrix<f64>,
    h_ts: na::DMatrix<f64>,
    h_st: na::DMatrix<f64>,
    h_ss: na::DMatrix<f64>,
    b_t: na::DVector<f64>,
    b_s: na::DVector<f64>,
    h_damped: na::DMatrix<f64>,
    h_marginal_tmp: na::DMatrix<f64>,
    b_marginal_tmp: na::DVector<f64>,
    /// Workspace for `info * J_j` blocks (P4).
    omega: na::DMatrix<f64>,
    /// Workspace for `info * residual` (P4).
    info_r: na::DVector<f64>,
}

impl EliminationScratch {
    fn clear_small(&mut self) {
        self.sorted_vars.clear();
        self.absorbed.clear();
        self.block_offsets.clear();
        self.optimized.clear();
    }

    fn ensure_big(&mut self, total_dim: usize) {
        if self.big_h.nrows() != total_dim || self.big_h.ncols() != total_dim {
            self.big_h = na::DMatrix::zeros(total_dim, total_dim);
        } else {
            self.big_h.fill(0.0);
        }
        if self.big_b.nrows() == total_dim {
            self.big_b.fill(0.0);
        } else {
            self.big_b = na::DVector::zeros(total_dim);
        }
    }

    fn ensure_mat(m: &mut na::DMatrix<f64>, rows: usize, cols: usize) {
        if m.nrows() != rows || m.ncols() != cols {
            *m = na::DMatrix::zeros(rows, cols);
        }
    }

    fn ensure_vec(v: &mut na::DVector<f64>, rows: usize) {
        if v.nrows() != rows {
            *v = na::DVector::zeros(rows);
        }
    }
}

#[derive(Default)]
pub(crate) struct BayesTree {
    cliques: HashMap<usize, Clique>,
    var_to_clique: HashMap<usize, usize>,
    order: Vec<usize>,
    conditionals: Vec<GaussianConditional>,
    linpoint: HashMap<usize, Box<dyn VertexTrait>>,
    relinearize_threshold: f64,
    pending_linpoint_vars: HashSet<usize>,
    elim_scratch: EliminationScratch,
}

impl BayesTree {
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Swaps elimination scratch buffers with `other`, allowing scratch reuse
    /// across independent elimination runs (e.g. LM iterations).
    pub(crate) const fn swap_elim_scratch(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.elim_scratch, &mut other.elim_scratch);
    }

    /// Clears logical tree state while keeping allocated elimination scratch.
    pub(crate) fn clear_logical_state(&mut self) {
        self.cliques.clear();
        self.var_to_clique.clear();
        self.order.clear();
        self.conditionals.clear();
        self.linpoint.clear();
        self.pending_linpoint_vars.clear();
    }

    /// Commits pending linearization-point refresh for variables affected by the
    /// last accepted relinearization.
    pub(crate) fn commit_pending_linpoint(&mut self, graph: &Graph) {
        for v in self.pending_linpoint_vars.drain() {
            if let Some(vertex) = graph.vertex_raw(v) {
                self.linpoint.insert(v, vertex.clone_as_box());
            }
        }
    }

    /// Discards pending linearization-point refresh after a rejected step.
    pub(crate) fn discard_pending_linpoint(&mut self) {
        self.pending_linpoint_vars.clear();
    }

    #[cfg(test)]
    pub(crate) fn linpoint_contains(&self, id: usize) -> bool {
        self.linpoint.contains_key(&id)
    }

    /// Sets the relinearization threshold.
    ///
    /// Invalid values (`NaN`, infinite, or negative) are clamped to `0.0`.
    /// Use [`Self::try_set_relinearize_threshold`] for strict validation.
    pub(crate) fn set_relinearize_threshold(&mut self, threshold: f64) {
        if self.try_set_relinearize_threshold(threshold).is_err() {
            self.relinearize_threshold = 0.0;
        }
    }

    /// Strictly validates and sets the relinearization threshold.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::Invariant`] when `threshold` is not finite or is negative.
    pub(crate) fn try_set_relinearize_threshold(
        &mut self,
        threshold: f64,
    ) -> Result<(), crate::solvers::graph::GraphError> {
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(crate::solvers::graph::GraphError::Invariant {
                message: format!(
                    "invalid relinearize_threshold {threshold}: must be finite and >= 0"
                ),
            });
        }
        self.relinearize_threshold = threshold;
        Ok(())
    }

    #[must_use]
    pub(crate) const fn relinearize_threshold(&self) -> f64 {
        self.relinearize_threshold
    }

    // ============================================================ linearization

    /// Variables whose linearization is stale: touched by a new factor, or
    /// drifted past `relinearize_threshold` since the last elimination.
    #[must_use]
    pub(crate) fn relinearized_vars(
        &self,
        graph: &Graph,
        new_factor_vars: &HashSet<usize>,
    ) -> HashSet<usize> {
        let mut relinearized = HashSet::new();
        for id in graph.variable_ids() {
            let Some(vertex) = graph.vertex_raw(id) else {
                continue;
            };
            if !vertex.is_optimizable() {
                continue;
            }
            if new_factor_vars.contains(&id) {
                relinearized.insert(id);
                continue;
            }
            match self.linpoint.get(&id) {
                Some(lp) => {
                    if vertex.cmp(lp.as_ref()) > self.relinearize_threshold {
                        relinearized.insert(id);
                    }
                }
                None => {
                    relinearized.insert(id);
                }
            }
        }
        relinearized
    }

    // ============================================================ topology

    /// Cliques holding `changed`, plus all of their ancestors.
    fn affected_cliques(&self, changed: &HashSet<usize>) -> HashSet<usize> {
        let mut affected = HashSet::new();
        for v in changed {
            if let Some(&c) = self.var_to_clique.get(v) {
                let mut cur = Some(c);
                while let Some(ci) = cur {
                    affected.insert(ci);
                    cur = self.cliques[&ci].parent;
                }
            }
        }
        affected
    }

    /// Affected cliques with no affected parent: the re-linearization roots.
    fn top_affected_cliques(&self, affected: &HashSet<usize>) -> Vec<usize> {
        let mut tops: Vec<usize> = affected
            .iter()
            .copied()
            .filter(|&c| {
                self.cliques[&c]
                    .parent
                    .is_none_or(|p| !affected.contains(&p))
            })
            .collect();
        tops.sort_unstable();
        tops
    }

    fn ancestors_of(&self, clique: usize) -> Vec<usize> {
        let mut out = vec![clique];
        let mut cur = clique;
        while let Some(p) = self.cliques[&cur].parent {
            out.push(p);
            cur = p;
        }
        out
    }

    /// Lowest common ancestor of a set of cliques, if there is one.
    fn lca_of_cliques(&self, cliques: &[usize]) -> Option<usize> {
        let first = cliques.first()?;
        let mut common = self.ancestors_of(*first);
        for c in &cliques[1..] {
            let ancestors = self.ancestors_of(*c);
            common.retain(|x| ancestors.contains(x));
        }
        common.first().copied()
    }

    fn subtree_cliques(&self, top: usize) -> HashSet<usize> {
        let mut subtree = HashSet::new();
        let mut stack = vec![top];
        while let Some(c) = stack.pop() {
            if !subtree.insert(c) {
                continue;
            }
            stack.extend(self.cliques[&c].children.iter().copied());
        }
        subtree
    }

    /// Elimination targets inside the subtree rooted at `top`, in tree order.
    fn subtree_targets(&self, top: usize) -> Vec<usize> {
        let subtree = self.subtree_cliques(top);
        self.order
            .iter()
            .copied()
            .filter(|x| {
                self.var_to_clique
                    .get(x)
                    .is_some_and(|c| subtree.contains(c))
            })
            .collect()
    }

    /// Appends one clique per new variable and attaches it to the adjacent
    /// cliques that are not its own descendants.
    fn add_new_cliques(&mut self, graph: &Graph, new_vars: &[usize]) {
        for &nv in new_vars {
            let idx = self.order.len();
            self.order.push(nv);
            self.var_to_clique.insert(nv, idx);
            self.cliques.insert(
                idx,
                Clique {
                    target: nv,
                    parent: None,
                    children: Vec::new(),
                    conditional: GaussianConditional::default(),
                    marginal_edge_id: None,
                },
            );
            self.conditionals.push(GaussianConditional::default());
        }

        for &nv in new_vars {
            let my_idx = self.var_to_clique[&nv];
            let mut adjacent: Vec<usize> = Vec::new();
            for fid in graph.factor_ids_touching_raw(nv) {
                let Some(factor) = graph.factor_raw(fid) else {
                    continue;
                };
                if factor.is_linear_factor() {
                    continue;
                }
                for v in factor.get_vertices() {
                    if v == nv {
                        continue;
                    }
                    if let Some(&c) = self.var_to_clique.get(&v) {
                        adjacent.push(c);
                    }
                }
            }
            adjacent.sort_unstable();
            adjacent.dedup();

            for &a in &adjacent {
                let is_descendant = adjacent
                    .iter()
                    .any(|&b| b != a && self.ancestors_of(a).contains(&b));
                if !is_descendant {
                    if let Some(oldp) = self.cliques[&a].parent {
                        self.cliques
                            .get_mut(&oldp)
                            .unwrap()
                            .children
                            .retain(|&x| x != a);
                    }
                    self.cliques.get_mut(&a).unwrap().parent = Some(my_idx);
                    self.cliques.get_mut(&my_idx).unwrap().children.push(a);
                }
            }
        }

        let mut linpoint = HashMap::new();
        for &nv in new_vars {
            if let Some(v) = graph.vertex_raw(nv) {
                linpoint.insert(nv, v.clone_as_box());
            }
        }
        self.linpoint.extend(linpoint);
    }

    // ============================================================ tree building

    /// Eliminates the whole graph and lays out the clique forest.
    ///
    /// # Panics
    /// If the graph has no optimized variable to eliminate.
    pub(crate) fn build(
        &mut self,
        graph: &mut Graph,
        lambda: f64,
    ) -> Result<(), crate::solvers::graph::GraphError> {
        let order = graph.elimination_order();
        let mut sub = graph.clone();
        sub.compute_all_jacobians()?;
        let marginals = self.eliminate_all(&mut sub, &order, lambda)?;

        let mut cliques: HashMap<usize, Clique> = HashMap::with_capacity(order.len());
        let mut var_to_clique: HashMap<usize, usize> = HashMap::with_capacity(order.len());
        for (i, &target) in order.iter().enumerate() {
            cliques.insert(
                i,
                Clique {
                    target,
                    parent: None,
                    children: Vec::new(),
                    conditional: self.conditionals[i].clone(),
                    marginal_edge_id: None,
                },
            );
            var_to_clique.insert(target, i);
        }

        // A clique's parent is the earliest-eliminated separator variable
        // (smallest clique index > i among separator variables).
        for (i, cond) in self.conditionals.iter().enumerate() {
            let mut parent: Option<usize> = None;
            for &s in &cond.neighbor_ids {
                if let Some(&c) = var_to_clique.get(&s)
                    && c > i
                {
                    parent = Some(parent.map_or(c, |p| p.min(c)));
                }
            }
            cliques.get_mut(&i).unwrap().parent = parent;
        }
        for i in 0..order.len() {
            if let Some(p) = cliques[&i].parent {
                cliques.get_mut(&p).unwrap().children.push(i);
            }
        }

        // Only cliques with a parent are represented by a separator factor in
        // the graph; the root ones have nothing above them.
        for (i, marginal) in marginals.iter().enumerate() {
            if let Some(marg) = marginal
                && cliques[&i].parent.is_some()
            {
                let id = graph.insert_edge_boxed(Box::new(marg.clone()))?;
                cliques.get_mut(&i).unwrap().marginal_edge_id = Some(id.as_usize());
            }
        }

        self.cliques = cliques;
        self.var_to_clique = var_to_clique;
        self.order = order;
        self.linpoint = graph
            .variable_ids()
            .into_iter()
            .filter_map(|id| graph.vertex_raw(id).map(|v| (id, v.clone_as_box())))
            .collect();
        self.debug_verify_invariants(graph)?;
        Ok(())
    }

    /// Adds cliques for newly inserted variables and re-linearizes the lowest
    /// clique that sees all of them.
    pub(crate) fn extend(
        &mut self,
        graph: &mut Graph,
        new_vars: &[usize],
        lambda: f64,
    ) -> Result<(), crate::solvers::graph::GraphError> {
        self.add_new_cliques(graph, new_vars);

        let mut attachment: HashSet<usize> = HashSet::new();
        for &nv in new_vars {
            for fid in graph.factor_ids_touching_raw(nv) {
                let Some(factor) = graph.factor_raw(fid) else {
                    continue;
                };
                if factor.is_linear_factor() {
                    continue;
                }
                for v in factor.get_vertices() {
                    if let Some(&c) = self.var_to_clique.get(&v) {
                        attachment.insert(c);
                    }
                }
            }
        }
        let mut cliques: Vec<usize> = attachment.into_iter().collect();
        cliques.sort_unstable();
        if let Some(top) = self.lca_of_cliques(&cliques) {
            self.reeliminate_subtree(graph, top, lambda)?;
        }
        self.debug_verify_invariants(graph)?;
        Ok(())
    }

    /// Re-eliminates the subtree rooted at `top`, refreshing its conditionals,
    /// separator factors and linearization points.
    ///
    /// # Panics
    /// If `top` is not a clique of this tree.
    fn reeliminate_subtree(
        &mut self,
        graph: &mut Graph,
        top: usize,
        lambda: f64,
    ) -> Result<(), crate::solvers::graph::GraphError> {
        let affected_targets = self.subtree_targets(top);
        // Boundary factor for subtree rooted at `top` is `top`'s own marginal
        // (separator to its parent), not the parent's marginal.
        let top_m_id = self.cliques[&top].marginal_edge_id;

        let subtree_vars: HashSet<usize> = affected_targets.iter().copied().collect();
        let extra: Vec<usize> = top_m_id.into_iter().collect();
        let mut sub = graph.subgraph(&subtree_vars, &extra)?;
        sub.compute_all_jacobians()?;
        let mut new_conds: Vec<GaussianConditional> = Vec::with_capacity(affected_targets.len());
        let mut scratch = std::mem::take(&mut self.elim_scratch);
        let marginals = Self::eliminate_all_into(
            &mut scratch,
            &mut new_conds,
            &mut sub,
            &affected_targets,
            lambda,
        )?;
        self.elim_scratch = scratch;

        for (i, &target) in affected_targets.iter().enumerate() {
            let pos = self
                .order
                .iter()
                .position(|&x| x == target)
                .expect("target is in the tree order");
            let cond = new_conds[i].clone();
            self.conditionals[pos] = cond.clone();
            self.cliques
                .get_mut(&self.var_to_clique[&target])
                .expect("target has a clique")
                .conditional = cond;
        }

        let top_target = self.cliques[&top].target;
        for (i, &target) in affected_targets.iter().enumerate() {
            if target == top_target {
                continue;
            }
            let idx = self.var_to_clique[&target];
            let Some(marg) = &marginals[i] else { continue };
            if self.cliques[&idx].parent.is_none() {
                continue;
            }
            if let Some(old) = self.cliques[&idx].marginal_edge_id {
                graph.remove_edge_raw(old)?;
            }
            let id = graph.insert_edge_boxed(Box::new(marg.clone()))?;
            self.cliques.get_mut(&idx).unwrap().marginal_edge_id = Some(id.as_usize());
        }

        let top_pos = affected_targets
            .iter()
            .position(|&x| x == top_target)
            .expect("top target is in the affected set");
        if top_m_id.is_some()
            && let Some(marg) = &marginals[top_pos]
        {
            if let Some(old) = top_m_id {
                graph.remove_edge_raw(old)?;
            }
            let id = graph.insert_edge_boxed(Box::new(marg.clone()))?;
            self.cliques.get_mut(&top).unwrap().marginal_edge_id = Some(id.as_usize());
        }

        let mut vars: HashSet<usize> = HashSet::new();
        for c in self.subtree_cliques(top) {
            vars.insert(self.cliques[&c].target);
            vars.extend(self.cliques[&c].conditional.neighbor_ids.iter().copied());
        }
        self.pending_linpoint_vars.extend(vars);
        Ok(())
    }

    /// Re-linearizes every subtree touched by `new_factor_vars` or by drift.
    ///
    /// Returns the number of affected cliques; zero means nothing moved.
    #[allow(clippy::needless_range_loop)] // Indexes multiple parallel scratch arrays (vars/offsets/optimized).
    pub(crate) fn relinearize(
        &mut self,
        graph: &mut Graph,
        new_factor_vars: &HashSet<usize>,
        lambda: f64,
    ) -> Result<usize, crate::solvers::graph::GraphError> {
        let changed = self.relinearized_vars(graph, new_factor_vars);
        let affected = self.affected_cliques(&changed);
        let tops = self.top_affected_cliques(&affected);
        for top in tops {
            self.reeliminate_subtree(graph, top, lambda)?;
        }
        Ok(affected.len())
    }

    /// Variables of the graph that the tree has never seen.
    #[must_use]
    pub(crate) fn new_variables(&self, graph: &Graph) -> Vec<usize> {
        let known: HashSet<usize> = self.order.iter().copied().collect();
        let mut vars: Vec<usize> = graph
            .vertices()
            .filter(|(id, vertex)| vertex.is_optimizable() && !known.contains(&id.as_usize()))
            .map(|(id, _)| id.as_usize())
            .collect();
        vars.sort_unstable();
        vars
    }

    /// Computes per-variable deltas from current conditionals (without applying).
    pub(crate) fn compute_deltas(
        &self,
        graph: &Graph,
    ) -> Result<HashMap<usize, na::DVector<f64>>, crate::solvers::graph::GraphError> {
        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
        let mut dims: Vec<usize> = Vec::new();
        for cond in self.conditionals.iter().rev() {
            dims.clear();
            dims.reserve(cond.neighbor_ids.len());
            for n in &cond.neighbor_ids {
                let dim = graph
                    .vertex_raw(*n)
                    .ok_or(crate::solvers::graph::GraphError::UnknownVertex { id: *n })?
                    .get_optim_size();
                dims.push(dim);
            }
            let delta = cond.delta(&dims, &deltas);
            deltas.insert(cond.target_id, delta);
        }
        Ok(deltas)
    }

    /// Applies the current conditionals to the graph.
    pub(crate) fn apply_conditionals(
        &self,
        graph: &mut Graph,
    ) -> Result<f64, crate::solvers::graph::GraphError> {
        let deltas = self.compute_deltas(graph)?;
        Ok(graph.apply_deltas(&deltas))
    }

    /// Debug-only invariant check.
    ///
    /// # Errors
    ///
    /// Returns `GraphError::Invariant` when tree structure is inconsistent.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn debug_verify_invariants(
        &self,
        graph: &Graph,
    ) -> Result<(), crate::solvers::graph::GraphError> {
        #[cfg(not(debug_assertions))]
        {
            let _ = graph;
            return Ok(());
        }

        #[cfg(debug_assertions)]
        {
            use crate::solvers::graph::GraphError;
            if self.order.len() != self.cliques.len() {
                return Err(GraphError::Invariant {
                    message: format!(
                        "bayes tree order/cliques size mismatch: order={} cliques={}",
                        self.order.len(),
                        self.cliques.len()
                    ),
                });
            }
            if self.order.len() != self.conditionals.len() {
                return Err(GraphError::Invariant {
                    message: format!(
                        "bayes tree order/conditionals size mismatch: order={} conditionals={}",
                        self.order.len(),
                        self.conditionals.len()
                    ),
                });
            }

            let mut seen_targets = HashSet::new();
            for (idx, &target) in self.order.iter().enumerate() {
                if !seen_targets.insert(target) {
                    return Err(GraphError::Invariant {
                        message: format!("bayes tree order contains duplicate target {target}"),
                    });
                }
                let Some(clique) = self.cliques.get(&idx) else {
                    return Err(GraphError::Invariant {
                        message: format!("bayes tree missing clique index {idx} (target {target})"),
                    });
                };
                if clique.target != target {
                    return Err(GraphError::Invariant {
                        message: format!(
                            "bayes tree clique target mismatch: idx={idx} target={target} clique.target={}",
                            clique.target
                        ),
                    });
                }
                if self.var_to_clique.get(&target).copied() != Some(idx) {
                    return Err(GraphError::Invariant {
                        message: format!(
                            "bayes tree var_to_clique mismatch for target {target}: got {:?} expected {idx}",
                            self.var_to_clique.get(&target)
                        ),
                    });
                }
                if let Some(parent) = clique.parent {
                    let Some(p) = self.cliques.get(&parent) else {
                        return Err(GraphError::Invariant {
                            message: format!("bayes tree clique {idx} has missing parent {parent}"),
                        });
                    };
                    if !p.children.contains(&idx) {
                        return Err(GraphError::Invariant {
                            message: format!(
                                "bayes tree parent/child link missing for {idx}<-{parent}"
                            ),
                        });
                    }
                }
                for &child in &clique.children {
                    let Some(c) = self.cliques.get(&child) else {
                        return Err(GraphError::Invariant {
                            message: format!("bayes tree clique {idx} has missing child {child}"),
                        });
                    };
                    if c.parent != Some(idx) {
                        return Err(GraphError::Invariant {
                            message: format!(
                                "bayes tree child/parent link missing for {idx}->{child}"
                            ),
                        });
                    }
                }
                if let Some(edge_id) = clique.marginal_edge_id
                    && graph.factor_raw(edge_id).is_none()
                {
                    return Err(GraphError::Invariant {
                        message: format!(
                            "bayes tree clique {idx} references missing marginal edge {edge_id}"
                        ),
                    });
                }
            }

            // cycle check
            for idx in self.cliques.keys().copied() {
                let mut cur = self.cliques.get(&idx).and_then(|c| c.parent);
                let mut seen_chain = HashSet::new();
                seen_chain.insert(idx);
                while let Some(p) = cur {
                    if !seen_chain.insert(p) {
                        return Err(GraphError::Invariant {
                            message: format!("bayes tree cycle detected at clique {p}"),
                        });
                    }
                    cur = self.cliques.get(&p).and_then(|c| c.parent);
                }
            }
            Ok(())
        }
    }

    /// Eliminates `curr_id` from `graph`, returning its separator factor and
    /// the touched factor ids (for stale-edge removal), and appending its
    /// conditional to `conditionals`.
    ///
    /// Reuses dense scratch buffers to avoid per-elimination allocations.
    #[allow(clippy::too_many_lines, clippy::needless_range_loop)] // Indexes multiple parallel scratch arrays.
    fn eliminate_one(
        scratch: &mut EliminationScratch,
        conditionals: &mut Vec<GaussianConditional>,
        graph: &Graph,
        curr_id: usize,
        lambda: f64,
    ) -> Result<(Option<MarginalEdge>, Vec<usize>), crate::solvers::graph::GraphError> {
        let factor_ids = graph.factor_ids_touching_raw(curr_id);
        scratch.clear_small();
        scratch.sorted_vars.push(curr_id);
        for fid in &factor_ids {
            let Some(factor) = graph.factor_raw(*fid) else {
                continue;
            };
            if !factor.is_linear_factor() {
                scratch.absorbed.push(*fid);
            }
            for v in factor.get_vertices() {
                if let Some(vertex) = graph.vertex_raw(v)
                    && vertex.is_optimizable()
                {
                    scratch.sorted_vars.push(v);
                }
            }
        }
        scratch.sorted_vars.sort_unstable();
        scratch.sorted_vars.dedup();
        if let Some(pos) = scratch.sorted_vars.iter().position(|&x| x == curr_id) {
            scratch.sorted_vars.swap(0, pos);
        }

        let layout = graph.layout_for_ids(scratch.sorted_vars.iter().copied())?;
        let total_dim = layout.total_dof;
        let target_dim = layout
            .dim(curr_id)
            .ok_or(crate::solvers::graph::GraphError::UnknownVertex { id: curr_id })?;
        let separator_dim = total_dim - target_dim;

        scratch.ensure_big(total_dim);

        for fid in &factor_ids {
            let factor = graph
                .factor_raw(*fid)
                .ok_or(crate::solvers::graph::GraphError::UnknownEdge { id: *fid })?;
            let f_vars = factor.get_vertices();
            let linear = factor.is_linear_factor();
            let info_view = factor.get_info();
            let n = f_vars.len();
            scratch.block_offsets.clear();
            scratch.block_offsets.reserve(n);
            scratch.optimized.clear();
            scratch.optimized.reserve(n);

            let mut acc = 0usize;
            for (i, &vid) in f_vars.iter().enumerate() {
                let vertex = graph
                    .vertex_raw(vid)
                    .ok_or(crate::solvers::graph::GraphError::UnknownVertex { id: vid })?;
                let dim = if linear {
                    vertex.get_optim_size()
                } else {
                    factor
                        .try_get_jacobian(i)
                        .map_err(|source| crate::solvers::graph::GraphError::EdgeEvaluation {
                            edge: *fid,
                            source,
                        })?
                        .ncols()
                };
                scratch.block_offsets.push(acc);
                scratch.optimized.push(vertex.is_optimizable());
                acc += dim;
            }

            // For linear separator factors, use the stored Hessian/gradient
            // directly (P4: avoid residual eval/weighting work).
            if linear {
                let vvec = graph.query_vertices(&f_vars)?;
                let (_residual, gradient) = factor
                    .try_get_residual_and_linear_term(vvec.as_slice())
                    .map_err(
                        |source| crate::solvers::graph::GraphError::EdgeVertexTuple {
                            edge: *fid,
                            source,
                        },
                    )?;
                let hessian = factor.try_get_hessian().map_err(|source| {
                    crate::solvers::graph::GraphError::EdgeEvaluation { edge: *fid, source }
                })?;
                if !hessian.is_square() || hessian.nrows() != acc || gradient.nrows() != acc {
                    return Err(crate::solvers::graph::GraphError::Invariant {
                        message: format!(
                            "linear factor {fid} dimension mismatch: hessian {}x{}, gradient {}, expected {}",
                            hessian.nrows(),
                            hessian.ncols(),
                            gradient.nrows(),
                            acc
                        ),
                    });
                }
                for i in 0..n {
                    if !scratch.optimized[i] {
                        continue;
                    }
                    let global_row = layout.offset(f_vars[i]).ok_or(
                        crate::solvers::graph::GraphError::UnknownVertex { id: f_vars[i] },
                    )?;
                    let row_dim = layout.dim(f_vars[i]).ok_or(
                        crate::solvers::graph::GraphError::UnknownVertex { id: f_vars[i] },
                    )?;
                    for j in 0..n {
                        if !scratch.optimized[j] {
                            continue;
                        }
                        let global_col = layout.offset(f_vars[j]).ok_or(
                            crate::solvers::graph::GraphError::UnknownVertex { id: f_vars[j] },
                        )?;
                        let col_dim = layout.dim(f_vars[j]).ok_or(
                            crate::solvers::graph::GraphError::UnknownVertex { id: f_vars[j] },
                        )?;
                        let mut dst = scratch
                            .big_h
                            .view_mut((global_row, global_col), (row_dim, col_dim));
                        dst += &hessian.view(
                            (scratch.block_offsets[i], scratch.block_offsets[j]),
                            (row_dim, col_dim),
                        );
                    }
                    let mut dst_b = scratch.big_b.rows_mut(global_row, row_dim);
                    dst_b += &gradient.rows(scratch.block_offsets[i], row_dim);
                }
                continue;
            }

            // Nonlinear factor: use cached residual/jacobians and accumulate
            // J^T*info*J and J^T*info*r directly into scratch (P4), scaling by
            // robust weight during accumulation.
            let residual: na::DVector<f64> = if let Some(r) = factor.cached_residual() {
                r.clone()
            } else {
                let vvec = graph.query_vertices(&f_vars)?;
                factor.try_get_residual(vvec.as_slice()).map_err(|source| {
                    crate::solvers::graph::GraphError::EdgeVertexTuple { edge: *fid, source }
                })?
            };
            let chi2_unhalved = residual.dot(&(info_view * &residual));
            let w = factor.robust_weight(chi2_unhalved);

            let m = residual.len();
            EliminationScratch::ensure_vec(&mut scratch.info_r, m);
            // info_r = info * residual
            scratch.info_r.gemv(1.0, &info_view, &residual, 0.0);

            let mut max_dim = 0usize;
            for (i, &vid) in f_vars.iter().enumerate() {
                if scratch.optimized[i] {
                    if let Some(dim) = layout.dim(vid) {
                        max_dim = max_dim.max(dim);
                    }
                }
            }
            EliminationScratch::ensure_mat(&mut scratch.omega, m, max_dim);

            // Accumulate gradient and Hessian blocks.
            for j in 0..n {
                if !scratch.optimized[j] {
                    continue;
                }
                let global_col = layout
                    .offset(f_vars[j])
                    .ok_or(crate::solvers::graph::GraphError::UnknownVertex { id: f_vars[j] })?;
                let col_dim = layout
                    .dim(f_vars[j])
                    .ok_or(crate::solvers::graph::GraphError::UnknownVertex { id: f_vars[j] })?;
                let jac_j = factor.try_get_jacobian(j).map_err(|source| {
                    crate::solvers::graph::GraphError::EdgeEvaluation { edge: *fid, source }
                })?;
                debug_assert_eq!(jac_j.nrows(), m);
                debug_assert_eq!(jac_j.ncols(), col_dim);

                // omega_j = info * J_j
                {
                    let mut omega_j = scratch.omega.view_mut((0, 0), (m, col_dim));
                    omega_j.gemm(1.0, &info_view, &jac_j, 0.0);
                }

                // b_j += -w * J_j^T * (info * r)  (matches assemble_linear_term sign)
                {
                    let mut dst_b = scratch.big_b.rows_mut(global_col, col_dim);
                    dst_b.gemv(-w, &jac_j.transpose(), &scratch.info_r, 1.0);
                }

                // H_ij += w * J_i^T * omega_j
                let omega_j = scratch.omega.view((0, 0), (m, col_dim));
                for i in 0..n {
                    if !scratch.optimized[i] {
                        continue;
                    }
                    let global_row = layout.offset(f_vars[i]).ok_or(
                        crate::solvers::graph::GraphError::UnknownVertex { id: f_vars[i] },
                    )?;
                    let row_dim = layout.dim(f_vars[i]).ok_or(
                        crate::solvers::graph::GraphError::UnknownVertex { id: f_vars[i] },
                    )?;
                    let jac_i = factor.try_get_jacobian(i).map_err(|source| {
                        crate::solvers::graph::GraphError::EdgeEvaluation { edge: *fid, source }
                    })?;
                    let mut dst = scratch
                        .big_h
                        .view_mut((global_row, global_col), (row_dim, col_dim));
                    dst.gemm(w, &jac_i.transpose(), &omega_j, 1.0);
                }
            }
        }

        EliminationScratch::ensure_mat(&mut scratch.h_tt, target_dim, target_dim);
        EliminationScratch::ensure_mat(&mut scratch.h_ts, target_dim, separator_dim);
        EliminationScratch::ensure_mat(&mut scratch.h_st, separator_dim, target_dim);
        EliminationScratch::ensure_mat(&mut scratch.h_ss, separator_dim, separator_dim);
        EliminationScratch::ensure_vec(&mut scratch.b_t, target_dim);
        EliminationScratch::ensure_vec(&mut scratch.b_s, separator_dim);
        scratch
            .h_tt
            .copy_from(&scratch.big_h.view((0, 0), (target_dim, target_dim)));
        scratch.h_ts.copy_from(
            &scratch
                .big_h
                .view((0, target_dim), (target_dim, separator_dim)),
        );
        scratch.h_st.copy_from(
            &scratch
                .big_h
                .view((target_dim, 0), (separator_dim, target_dim)),
        );
        scratch.h_ss.copy_from(
            &scratch
                .big_h
                .view((target_dim, target_dim), (separator_dim, separator_dim)),
        );
        scratch.b_t.copy_from(&scratch.big_b.rows(0, target_dim));
        scratch
            .b_s
            .copy_from(&scratch.big_b.rows(target_dim, separator_dim));

        // Marquardt-style diagonal scaling (C4): scale damping by local curvature.
        let mut damping = if lambda > 0.0 && lambda.is_finite() {
            lambda
        } else {
            let diag_max = scratch
                .h_tt
                .diagonal()
                .iter()
                .copied()
                .fold(0.0_f64, |a, b| a.max(b.abs()));
            if diag_max.is_finite() && diag_max > 0.0 {
                diag_max * 1e-12
            } else {
                1e-12
            }
        };
        EliminationScratch::ensure_mat(&mut scratch.h_damped, target_dim, target_dim);
        scratch.h_damped.copy_from(&scratch.h_tt);
        if lambda > 0.0 && lambda.is_finite() {
            for k in 0..scratch.h_damped.nrows() {
                let diag = scratch.h_tt[(k, k)].abs().max(1e-6);
                scratch.h_damped[(k, k)] += lambda * diag;
            }
        }
        // Cholesky consumes its input; clone the reusable work buffer (P5).
        let mut chol = scratch.h_damped.clone().cholesky();
        let mut attempts = 0usize;
        while chol.is_none() {
            attempts += 1;
            if attempts > 50 || !damping.is_finite() || damping <= 0.0 {
                return Err(crate::solvers::graph::GraphError::FactorizationFailed {
                    message: format!(
                        "damped Hessian factorization failed for target variable {curr_id} after {attempts} attempts (damping={damping})"
                    ),
                });
            }
            scratch.h_damped.copy_from(&scratch.h_tt);
            for k in 0..scratch.h_damped.nrows() {
                let diag = scratch.h_tt[(k, k)].abs().max(1e-6);
                scratch.h_damped[(k, k)] += damping * diag;
            }
            chol = scratch.h_damped.clone().cholesky();
            damping *= 10.0;
        }
        let chol = chol.ok_or_else(|| crate::solvers::graph::GraphError::FactorizationFailed {
            message: format!("damped Hessian factorization failed for target variable {curr_id}"),
        })?;

        let g = chol.solve(&scratch.b_t);
        let gg = chol.solve(&scratch.h_ts);

        // Compute the Schur complement in place using scratch buffers so only
        // the final owned marginals are allocated (one matrix / one vector).
        EliminationScratch::ensure_mat(&mut scratch.h_marginal_tmp, separator_dim, separator_dim);
        EliminationScratch::ensure_vec(&mut scratch.b_marginal_tmp, separator_dim);
        scratch.h_marginal_tmp.gemm(1.0, &scratch.h_st, &gg, 0.0);
        scratch.h_ss -= &scratch.h_marginal_tmp;
        for i in 0..separator_dim {
            for j in 0..i {
                let avg = 0.5 * (scratch.h_ss[(i, j)] + scratch.h_ss[(j, i)]);
                scratch.h_ss[(i, j)] = avg;
                scratch.h_ss[(j, i)] = avg;
            }
        }
        let h_marginal = scratch.h_ss.clone();
        scratch.b_marginal_tmp.gemv(1.0, &scratch.h_st, &g, 0.0);
        scratch.b_s -= &scratch.b_marginal_tmp;
        let b_marginal = scratch.b_s.clone();

        let neighbor_ids: Vec<usize> = scratch.sorted_vars[1..].to_vec();
        let neighbor_ids_for_cond = neighbor_ids.clone();
        let absorbed_cap = scratch.absorbed.capacity().max(scratch.absorbed.len());
        let absorbed = std::mem::replace(&mut scratch.absorbed, Vec::with_capacity(absorbed_cap));

        let marginal = if neighbor_ids.is_empty() {
            None
        } else {
            Some(MarginalEdge::with_absorbed(
                neighbor_ids,
                h_marginal,
                b_marginal,
                absorbed,
            ))
        };
        conditionals.push(GaussianConditional {
            target_id: curr_id,
            neighbor_ids: neighbor_ids_for_cond,
            g,
            gg,
        });
        Ok((marginal, factor_ids))
    }

    /// Eliminates every variable of `order`, feeding each separator factor back
    /// into `graph` so the next elimination can use it.
    pub(crate) fn eliminate_all(
        &mut self,
        graph: &mut Graph,
        order: &[usize],
        lambda: f64,
    ) -> Result<Vec<Option<MarginalEdge>>, crate::solvers::graph::GraphError> {
        let mut scratch = std::mem::take(&mut self.elim_scratch);
        let res =
            Self::eliminate_all_into(&mut scratch, &mut self.conditionals, graph, order, lambda);
        self.elim_scratch = scratch;
        res
    }

    fn eliminate_all_into(
        scratch: &mut EliminationScratch,
        conditionals: &mut Vec<GaussianConditional>,
        graph: &mut Graph,
        order: &[usize],
        lambda: f64,
    ) -> Result<Vec<Option<MarginalEdge>>, crate::solvers::graph::GraphError> {
        conditionals.clear();
        conditionals.reserve(order.len());
        let mut marginals = Vec::with_capacity(order.len());
        for &id in order {
            let (marginal, stale) = Self::eliminate_one(scratch, conditionals, graph, id, lambda)?;
            // P11: reuse the touched-factor list already computed by eliminate_one.
            for fid in stale {
                graph.remove_edge_raw(fid)?;
            }
            if let Some(m) = &marginal {
                graph.insert_edge_boxed(Box::new(m.clone()))?;
            }
            marginals.push(marginal);
        }
        Ok(marginals)
    }
}
