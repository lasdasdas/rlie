#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::redundant_pub_crate)]

//! Bayes-tree container: clique bookkeeping, variable elimination and
//! back-substitution over a [`Graph`].

use std::collections::{HashMap, HashSet};

use nalgebra as na;

use crate::vertices::vertex::VertexTrait;

use super::separator::{GaussianConditional, MarginalEdge};
use crate::solvers::graph::{Graph, eval, state};

#[derive(Clone, Default)]
struct Clique {
    target: usize,
    parent: Option<usize>,
    children: Vec<usize>,
    conditional: GaussianConditional,
    /// Edge id of the separator factor spanning this clique, if it is stored.
    marginal_edge_id: Option<usize>,
}

pub(crate) struct BayesTree {
    cliques: HashMap<usize, Clique>,
    var_to_clique: HashMap<usize, usize>,
    order: Vec<usize>,
    conditionals: Vec<GaussianConditional>,
    linpoint: HashMap<usize, Box<dyn VertexTrait>>,
    relinearize_threshold: f64,
}

impl BayesTree {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            cliques: HashMap::new(),
            var_to_clique: HashMap::new(),
            order: Vec::new(),
            conditionals: Vec::new(),
            linpoint: HashMap::new(),
            relinearize_threshold: 0.0,
        }
    }

    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub(crate) const fn set_relinearize_threshold(&mut self, threshold: f64) {
        self.relinearize_threshold = threshold;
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
            if !graph.is_optimizable(id) {
                continue;
            }
            if new_factor_vars.contains(&id) {
                relinearized.insert(id);
                continue;
            }
            match self.linpoint.get(&id) {
                Some(lp) => {
                    if state::drift_from(graph, id, lp.as_ref()) > self.relinearize_threshold {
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
            for fid in graph.factor_ids_touching(nv) {
                let Some(factor) = graph.factor(fid) else {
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
            if let Some(v) = graph.var_clone(nv) {
                linpoint.insert(nv, v);
            }
        }
        self.linpoint.extend(linpoint);
    }

    // ============================================================ tree building

    /// Eliminates the whole graph and lays out the clique forest.
    ///
    /// # Panics
    /// If the graph has no optimized variable to eliminate.
    pub(crate) fn build(&mut self, graph: &mut Graph, lambda: f64) {
        let order = graph.compute_order();
        let mut sub = graph.clone();
        sub.compute_all_jacobians();
        let (conds, marginals) = Self::eliminate_all(&mut sub, &order, lambda);

        let mut cliques: HashMap<usize, Clique> = HashMap::with_capacity(order.len());
        let mut var_to_clique: HashMap<usize, usize> = HashMap::with_capacity(order.len());
        for (i, &target) in order.iter().enumerate() {
            cliques.insert(
                i,
                Clique {
                    target,
                    parent: None,
                    children: Vec::new(),
                    conditional: conds[i].clone(),
                    marginal_edge_id: None,
                },
            );
            var_to_clique.insert(target, i);
        }

        // A clique's parent is the earliest-eliminated separator variable.
        for (i, cond) in conds.iter().enumerate() {
            let mut parent = None;
            for &s in &cond.neighbor_ids {
                if let Some(&c) = var_to_clique.get(&s)
                    && c > i
                {
                    parent = Some(c);
                    break;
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
                let id = graph.add_factor_boxed(Box::new(marg.clone()));
                cliques.get_mut(&i).unwrap().marginal_edge_id = Some(id);
            }
        }

        self.cliques = cliques;
        self.var_to_clique = var_to_clique;
        self.order = order;
        self.conditionals = conds;
        self.linpoint = graph
            .variable_ids()
            .into_iter()
            .filter_map(|id| graph.var_clone(id).map(|v| (id, v)))
            .collect();
    }

    /// Adds cliques for newly inserted variables and re-linearizes the lowest
    /// clique that sees all of them.
    pub(crate) fn extend(&mut self, graph: &mut Graph, new_vars: &[usize], lambda: f64) {
        self.add_new_cliques(graph, new_vars);

        let mut attachment: HashSet<usize> = HashSet::new();
        for &nv in new_vars {
            for fid in graph.factor_ids_touching(nv) {
                let Some(factor) = graph.factor(fid) else {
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
            self.reeliminate_subtree(graph, top, lambda);
        }
    }

    /// Re-eliminates the subtree rooted at `top`, refreshing its conditionals,
    /// separator factors and linearization points.
    ///
    /// # Panics
    /// If `top` is not a clique of this tree.
    fn reeliminate_subtree(&mut self, graph: &mut Graph, top: usize, lambda: f64) {
        let affected_targets = self.subtree_targets(top);
        let top_m_id = self.cliques[&top]
            .parent
            .and_then(|p| self.cliques[&p].marginal_edge_id);

        let subtree_vars: HashSet<usize> = affected_targets.iter().copied().collect();
        let extra: Vec<usize> = top_m_id.into_iter().collect();
        let mut sub = graph.subgraph(&subtree_vars, &extra);
        sub.compute_all_jacobians();
        let (new_conds, marginals) = Self::eliminate_all(&mut sub, &affected_targets, lambda);

        for (i, &target) in affected_targets.iter().enumerate() {
            let pos = self
                .order
                .iter()
                .position(|&x| x == target)
                .expect("target is in the tree order");
            self.conditionals[pos] = new_conds[i].clone();
            self.cliques
                .get_mut(&self.var_to_clique[&target])
                .expect("target has a clique")
                .conditional = new_conds[i].clone();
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
                graph.remove_edge(old);
            }
            let id = graph.add_factor_boxed(Box::new(marg.clone()));
            self.cliques.get_mut(&idx).unwrap().marginal_edge_id = Some(id);
        }

        let top_pos = affected_targets
            .iter()
            .position(|&x| x == top_target)
            .expect("top target is in the affected set");
        if top_m_id.is_some()
            && let Some(marg) = &marginals[top_pos]
        {
            if let Some(old) = top_m_id {
                graph.remove_edge(old);
            }
            let id = graph.add_factor_boxed(Box::new(marg.clone()));
            self.cliques.get_mut(&top).unwrap().marginal_edge_id = Some(id);
        }

        let mut vars: HashSet<usize> = HashSet::new();
        for c in self.subtree_cliques(top) {
            vars.insert(self.cliques[&c].target);
            vars.extend(self.cliques[&c].conditional.neighbor_ids.iter().copied());
        }
        for v in vars {
            if let Some(clone) = graph.var_clone(v) {
                self.linpoint.insert(v, clone);
            }
        }
    }

    /// Re-linearizes every subtree touched by `new_factor_vars` or by drift.
    ///
    /// Returns the number of affected cliques; zero means nothing moved.
    pub(crate) fn relinearize(
        &mut self,
        graph: &mut Graph,
        new_factor_vars: &HashSet<usize>,
        lambda: f64,
    ) -> usize {
        let changed = self.relinearized_vars(graph, new_factor_vars);
        let affected = self.affected_cliques(&changed);
        let tops = self.top_affected_cliques(&affected);
        for top in tops {
            self.reeliminate_subtree(graph, top, lambda);
        }
        affected.len()
    }

    /// Variables of the graph that the tree has never seen.
    #[must_use]
    pub(crate) fn new_variables(&self, graph: &Graph) -> Vec<usize> {
        let known: HashSet<usize> = self.order.iter().copied().collect();
        graph.variable_ids_not_in(&known)
    }

    /// Increments of every variable, from the current conditionals.
    #[must_use]
    pub(crate) fn compute_deltas(&self, graph: &Graph) -> HashMap<usize, na::DVector<f64>> {
        accumulate_deltas(graph, self.conditionals.iter().rev().cloned())
    }

    /// Applies the current conditionals to the graph.
    pub(crate) fn apply_conditionals(&self, graph: &mut Graph) -> f64 {
        let deltas = self.compute_deltas(graph);
        apply_deltas(graph, &deltas)
    }

    /// Factors absorbed by eliminating `curr_id` from `graph`: every factor in
    /// the subgraph that touches it, excluding separator (linear) factors that
    /// are re-derived rather than absorbed.
    fn absorbed_factors(graph: &Graph, curr_id: usize) -> Vec<usize> {
        let factor_ids = graph.factor_ids_touching(curr_id);
        let mut absorbed = Vec::new();
        for fid in &factor_ids {
            if graph
                .factor(*fid)
                .is_some_and(crate::edges::edge::EdgeTraitBase::is_linear_factor)
            {
                continue;
            }
            absorbed.push(*fid);
        }
        absorbed
    }

    /// Eliminates `curr_id` from `graph`, returning its separator factor and
    /// its conditional. `graph` is mutated: every factor touching `curr_id` is
    /// removed.
    #[allow(clippy::too_many_lines)]
    fn eliminate_one(
        graph: &Graph,
        curr_id: usize,
        lambda: f64,
    ) -> (Option<MarginalEdge>, GaussianConditional) {
        let mut variables: HashSet<usize> = HashSet::from([curr_id]);
        let factor_ids = graph.factor_ids_touching(curr_id);
        let absorbed = Self::absorbed_factors(graph, curr_id);
        for fid in &factor_ids {
            let Some(factor) = graph.factor(*fid) else {
                continue;
            };
            for v in factor.get_vertices() {
                if graph.is_optimizable(v) {
                    variables.insert(v);
                }
            }
        }

        let mut sorted_vars: Vec<usize> = variables.into_iter().collect();
        sorted_vars.sort_unstable();
        if let Some(pos) = sorted_vars.iter().position(|&x| x == curr_id) {
            sorted_vars.swap(0, pos);
        }

        let mut offsets = HashMap::new();
        let mut total_dim = 0usize;
        for &v in &sorted_vars {
            let dim = graph.var_dim(v);
            offsets.insert(v, (total_dim, dim));
            total_dim += dim;
        }
        let target_dim = offsets[&curr_id].1;
        let separator_dim = total_dim - target_dim;

        let mut big_h = na::DMatrix::zeros(total_dim, total_dim);
        let mut big_b = na::DVector::zeros(total_dim);

        for fid in &factor_ids {
            let Some(factor) = graph.factor(*fid) else {
                continue;
            };
            let f_vars = factor.get_vertices();
            let blocks = eval::factor_blocks(graph, *fid);
            let n = blocks.offsets.len();
            for i in 0..n {
                if !blocks.optimized[i] {
                    continue;
                }
                let (global_row, row_dim) = offsets[&f_vars[i]];
                for j in 0..n {
                    if !blocks.optimized[j] {
                        continue;
                    }
                    let (global_col, col_dim) = offsets[&f_vars[j]];
                    let block = blocks
                        .hessian
                        .view((blocks.offsets[i], blocks.offsets[j]), (row_dim, col_dim))
                        .into_owned();
                    let mut dst = big_h.view_mut((global_row, global_col), (row_dim, col_dim));
                    dst += &block;
                }
                let b_block = blocks
                    .gradient
                    .rows(blocks.offsets[i], row_dim)
                    .into_owned();
                let mut dst_b = big_b.rows_mut(global_row, row_dim);
                dst_b += &b_block;
            }
        }

        let h_tt = big_h.view((0, 0), (target_dim, target_dim)).clone_owned();
        let h_ts = big_h
            .view((0, target_dim), (target_dim, separator_dim))
            .clone_owned();
        let h_st = big_h
            .view((target_dim, 0), (separator_dim, target_dim))
            .clone_owned();
        let h_ss = big_h
            .view((target_dim, target_dim), (separator_dim, separator_dim))
            .clone_owned();
        let b_t = big_b.rows(0, target_dim).clone_owned();
        let b_s = big_b.rows(target_dim, separator_dim).clone_owned();

        let chol = damped_cholesky(&h_tt, lambda);

        let g = chol.solve(&b_t);
        let gg = chol.solve(&h_ts);

        let mut h_marginal = h_ss - (&h_st * &gg);
        h_marginal = (&h_marginal + h_marginal.transpose()) * 0.5;
        let b_marginal = b_s - (&h_st * &g);
        let neighbor_ids: Vec<usize> = sorted_vars.into_iter().skip(1).collect();
        let neighbor_ids_for_cond = neighbor_ids.clone();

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
        (
            marginal,
            GaussianConditional {
                target_id: curr_id,
                neighbor_ids: neighbor_ids_for_cond,
                g,
                gg,
            },
        )
    }

    /// Eliminates every variable of `order`, feeding each separator factor back
    /// into `graph` so the next elimination can use it.
    pub(crate) fn eliminate_all(
        graph: &mut Graph,
        order: &[usize],
        lambda: f64,
    ) -> (Vec<GaussianConditional>, Vec<Option<MarginalEdge>>) {
        let mut conds = Vec::with_capacity(order.len());
        let mut marginals = Vec::with_capacity(order.len());
        for &id in order {
            let (marginal, cond) = Self::eliminate_one(graph, id, lambda);
            let stale: Vec<usize> = graph.factor_ids_touching(id);
            for fid in stale {
                graph.remove_edge(fid);
            }
            if let Some(m) = &marginal {
                graph.add_factor_boxed(Box::new(m.clone()));
            }
            conds.push(cond);
            marginals.push(marginal);
        }
        (conds, marginals)
    }
}

/// Cholesky of `h` with Levenberg damping, escalating until it factorizes.
fn damped_cholesky(h: &na::DMatrix<f64>, lambda: f64) -> na::linalg::Cholesky<f64, na::Dyn> {
    let mut damping = if lambda > 0.0 {
        lambda
    } else {
        h.diagonal().max() * 1e-12
    };
    let mut h_damped = h.clone();
    if lambda > 0.0 {
        h_damped += na::DMatrix::identity(h.nrows(), h.ncols()) * lambda;
    }
    let mut chol = h_damped.cholesky();
    while chol.is_none() {
        damping *= 10.0;
        h_damped = h.clone() + na::DMatrix::identity(h.nrows(), h.ncols()) * damping;
        chol = h_damped.cholesky();
    }
    chol.unwrap()
}

// ============================================================ back-substitution

/// Turns a batch of conditionals into per-variable increments.
///
/// Conditionals must be ordered by elimination: later entries depend on the
/// increments of earlier ones.
pub(crate) fn accumulate_deltas(
    graph: &Graph,
    conds: impl DoubleEndedIterator<Item = GaussianConditional>,
) -> HashMap<usize, na::DVector<f64>> {
    let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
    for cond in conds.into_iter().rev() {
        let dims: HashMap<usize, usize> = cond
            .neighbor_ids
            .iter()
            .map(|n| (*n, graph.var_dim(*n)))
            .collect();
        let delta = cond.delta(&dims, &deltas);
        deltas.insert(cond.target_id, delta);
    }
    deltas
}

/// Applies the increments and returns the largest displacement.
pub(crate) fn apply_deltas<S: std::hash::BuildHasher + Default>(
    graph: &mut Graph,
    deltas: &HashMap<usize, na::DVector<f64>, S>,
) -> f64 {
    let mut maxd: f64 = 0.0;
    for (id, d) in deltas {
        maxd = maxd.max(state::apply_delta(graph, *id, d));
    }
    maxd
}
