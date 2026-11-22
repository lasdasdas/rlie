#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names)]

//! Bayes-tree container: clique bookkeeping, variable elimination and
//! back-substitution over a pluggable factor graph.

use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::EdgeTrait;
use crate::edges::marginal_edge::{GaussianConditional, MarginalEdge};
use crate::solvers::graph::Graph;
use crate::solvers::solver_traits::FactorGraph;
use crate::vertices::vertex::VertexTrait;

/// Linear contributions of one factor, assembled over its own variables.
///
/// `offsets[i]` / `dims[i]` describe where variable `i` starts in the stacked
/// representation and how wide its block is. A fixed (non-optimized) variable
/// keeps its columns in the layout but is flagged in `optimized`, so callers
/// skip copying it while offsets stay valid.
pub struct FactorBlocks {
    pub hessian: na::DMatrix<f64>,
    pub gradient: na::DVector<f64>,
    pub offsets: Vec<usize>,
    pub dims: Vec<usize>,
    pub optimized: Vec<bool>,
}

/// Everything the Bayes tree needs from a factor graph.
///
/// Deliberately object safe: the tree owns a `Box<dyn TreeGraph>`, so a second
/// backend (a remote graph, a cached bundle, …) only has to implement this.
pub trait TreeGraph {
    // ---------------- variables ----------------

    fn var_dim(&self, id: usize) -> usize;
    fn is_optimizable(&self, id: usize) -> bool;
    fn var_clone(&self, id: usize) -> Option<Box<dyn VertexTrait>>;
    /// Every variable currently in the graph, optimized or not.
    fn var_ids(&self) -> Vec<usize>;
    /// Optimized variables that the graph does not know about yet.
    fn var_ids_not_in(&self, known: &HashSet<usize>) -> Vec<usize>;
    /// Applies a delta and returns how far the variable moved.
    fn apply_delta(&mut self, id: usize, delta: &na::DVector<f64>) -> f64;
    /// Distance between the current value and a stored linearization point.
    fn drift_from(&self, id: usize, linpoint: &dyn VertexTrait) -> f64;
    /// Cheap copy of the variable states, for LM rollback.
    fn snapshot_vars(&self) -> HashMap<usize, Box<dyn VertexTrait>>;
    fn restore_vars(&mut self, vars: &HashMap<usize, Box<dyn VertexTrait>>);

    // ---------------- factors ----------------

    /// Factor ids that mention `var`, in a deterministic order.
    fn factor_ids_touching(&self, var: usize) -> Vec<usize>;
    fn factor_vars(&self, fid: usize) -> Vec<usize>;
    fn factor_is_linear(&self, fid: usize) -> bool;
    /// The factor itself, when the backend can provide one. Separator factors
    /// that absorbed others keep a handle to the factors they replaced.
    fn factor_by_id(&self, _fid: usize) -> Option<Box<dyn EdgeTrait>> {
        None
    }
    fn remove_factor(&mut self, fid: usize);
    fn add_factor(&mut self, factor: Box<dyn EdgeTrait>) -> usize;
    fn add_vertex(&mut self, id: usize, v: Box<dyn VertexTrait>);
    fn has_vertex(&self, id: usize) -> bool;
    /// Recomputes the cached vertex/edge maps.
    fn refresh_maps(&mut self);
    /// Drops variables and factors below `max_id`.
    fn prune_less_than(&mut self, max_id: usize);
    /// An independent copy, used as scratch space by batch solves.
    fn snapshot(&self) -> Box<dyn TreeGraph>;

    /// A copy without separator factors, for a batch re-solve of a graph whose
    /// originals are still present.
    fn without_separator_factors(&self) -> Box<dyn TreeGraph>;
    /// Linearized contributions of one factor.
    fn factor_blocks(&self, fid: usize) -> FactorBlocks;
    fn compute_all_jacobians(&mut self);

    // ---------------- structure ----------------

    /// Elimination order over the optimized variables.
    fn elimination_order(&mut self) -> Vec<usize>;
    /// A copy holding `vars` plus every factor fully inside `vars`.
    fn subgraph(&self, vars: &HashSet<usize>, extra_factors: &[usize]) -> Box<dyn TreeGraph>;

    // ---------------- objective ----------------

    fn chi2(&self) -> f64;
    fn residual_norm(&self) -> f64;
    fn residual(&self) -> na::DVector<f64>;
    fn residual_i(&self) -> na::DVector<f64>;
    fn next_vertex_id(&self) -> usize;
    fn next_factor_id(&self) -> usize;
    /// Applies a flat delta laid out over the optimized variables.
    fn update_delta_flat(&mut self, delta: &na::DVector<f64>);

    /// Escape hatch for callers that need the concrete graph.
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

impl TreeGraph for Graph {
    fn var_dim(&self, id: usize) -> usize {
        self.vertices[&id].get_optim_size()
    }

    fn is_optimizable(&self, id: usize) -> bool {
        self.vertices[&id].is_optimizable()
    }

    fn var_clone(&self, id: usize) -> Option<Box<dyn VertexTrait>> {
        self.vertices.get(&id).map(|v| v.clone_as_box())
    }

    fn var_ids(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = self.vertices.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    fn var_ids_not_in(&self, known: &HashSet<usize>) -> Vec<usize> {
        self.vertices
            .iter()
            .filter(|(id, v)| v.is_optimizable() && !known.contains(*id))
            .map(|(id, _)| *id)
            .collect()
    }

    fn apply_delta(&mut self, id: usize, delta: &na::DVector<f64>) -> f64 {
        let Some(vertex) = self.vertices.get_mut(&id) else {
            return 0.0;
        };
        if !vertex.is_optimizable() {
            return 0.0;
        }
        let before = vertex.clone_as_box();
        vertex.delta_update(delta);
        before.as_ref().cmp(vertex.as_ref())
    }

    fn drift_from(&self, id: usize, linpoint: &dyn VertexTrait) -> f64 {
        let Some(v) = self.vertices.get(&id) else {
            return 0.0;
        };
        v.as_ref().cmp(linpoint)
    }

    fn snapshot_vars(&self) -> HashMap<usize, Box<dyn VertexTrait>> {
        self.vertices
            .iter()
            .map(|(k, v)| (*k, v.clone_as_box()))
            .collect()
    }

    fn restore_vars(&mut self, vars: &HashMap<usize, Box<dyn VertexTrait>>) {
        for (id, v) in vars {
            if let Some(slot) = self.vertices.get_mut(id) {
                *slot = v.clone_as_box();
            }
        }
    }

    fn factor_ids_touching(&self, var: usize) -> Vec<usize> {
        let mut ids = self.get_edges_by_vertex(var);
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn factor_is_linear(&self, fid: usize) -> bool {
        self.edges[&fid]
            .as_any()
            .downcast_ref::<MarginalEdge>()
            .is_some()
    }

    fn factor_by_id(&self, fid: usize) -> Option<Box<dyn EdgeTrait>> {
        self.edges.get(&fid).map(|b| (*b).clone())
    }

    fn factor_vars(&self, fid: usize) -> Vec<usize> {
        self.edges[&fid].get_vertices()
    }

    fn remove_factor(&mut self, fid: usize) {
        self.remove_edge(fid);
    }

    fn add_factor(&mut self, factor: Box<dyn EdgeTrait>) -> usize {
        let id = self.get_edge_id();
        self.add_edge_i(id, factor);
        id
    }

    fn add_vertex(&mut self, id: usize, v: Box<dyn VertexTrait>) {
        self.add_vertex_i(id, v);
        self.compute_vertex_map();
    }

    fn has_vertex(&self, id: usize) -> bool {
        self.vertices.contains_key(&id)
    }

    fn refresh_maps(&mut self) {
        self.compute_vertex_map();
        self.compute_edge_map();
    }

    fn prune_less_than(&mut self, max_id: usize) {
        FactorGraph::prune_graph_less_than(self, max_id);
    }

    /// An independent copy, used as scratch space by batch solves.
    fn snapshot(&self) -> Box<dyn TreeGraph> {
        Box::new(self.clone())
    }

    fn without_separator_factors(&self) -> Box<dyn TreeGraph> {
        let mut copy = self.clone();
        copy.edges
            .retain(|_, e| e.as_any().downcast_ref::<MarginalEdge>().is_none());
        copy.refresh_edge_map();
        Box::new(copy)
    }

    fn factor_blocks(&self, fid: usize) -> FactorBlocks {
        let f = &self.edges[&fid];
        let vars = f.get_vertices();
        let vvec = self.query_vertices(&vars);
        let hessian = f.get_hessian();
        let gradient = f.get_b_vec(vvec.as_slice());

        // Linear factors are parameterized over the whole separator, the
        // others stack one block per variable.
        let dense = f.get_jacobian(0).nrows() == hessian.nrows();

        let n = vars.len();
        let mut offsets = Vec::with_capacity(n);
        let mut dims = Vec::with_capacity(n);
        let mut optimized = Vec::with_capacity(n);
        let mut acc = 0usize;
        for (i, &vid) in vars.iter().enumerate() {
            let dim = if dense {
                self.vertices[&vid].get_optim_size()
            } else {
                f.get_jacobian(i).ncols()
            };
            offsets.push(acc);
            dims.push(dim);
            optimized.push(self.vertices[&vid].is_optimizable());
            acc += dim;
        }

        assert!(
            hessian.is_square(),
            "factor hessian must be square, got {}x{}",
            hessian.nrows(),
            hessian.ncols()
        );
        assert_eq!(hessian.nrows(), acc, "factor hessian dimension mismatch");
        assert_eq!(gradient.nrows(), acc, "factor gradient dimension mismatch");

        FactorBlocks {
            hessian,
            gradient,
            offsets,
            dims,
            optimized,
        }
    }

    fn compute_all_jacobians(&mut self) {
        FactorGraph::compute_all_jacobians(self);
    }

    fn elimination_order(&mut self) -> Vec<usize> {
        self.compute_order()
    }

    fn subgraph(&self, vars: &HashSet<usize>, extra_factors: &[usize]) -> Box<dyn TreeGraph> {
        // A factor belongs to the subgraph when every one of its *optimized*
        // variables is being eliminated; fixed ones come along for free.
        // Separator factors are left out unless explicitly asked for: they
        // already summarize the factors they replaced.
        let mut ids: Vec<usize> = extra_factors.to_vec();
        for &v in vars {
            for fid in self.factor_ids_touching(v) {
                if extra_factors.contains(&fid) || self.factor_is_linear(fid) {
                    continue;
                }
                let inside = self
                    .factor_vars(fid)
                    .iter()
                    .all(|x| !self.is_optimizable(*x) || vars.contains(x));
                if inside {
                    ids.push(fid);
                }
            }
        }
        ids.sort_unstable();
        ids.dedup();

        let mut sub = Self::default();
        let mut vertices: HashSet<usize> = vars.clone();
        for fid in &ids {
            vertices.extend(self.factor_vars(*fid));
        }
        for v in &vertices {
            if let Some(vertex) = self.vertices.get(v) {
                sub.add_vertex_i(*v, vertex.clone_as_box());
            }
        }
        for fid in ids {
            if let Some(e) = self.edges.get(&fid) {
                sub.add_edge_i(fid, e.clone_as_box_edge());
            }
        }
        Box::new(sub)
    }

    fn chi2(&self) -> f64 {
        Self::get_chi2(self)
    }

    fn residual_norm(&self) -> f64 {
        Self::get_residual(self).norm()
    }

    fn residual(&self) -> na::DVector<f64> {
        FactorGraph::get_residual(self)
    }

    fn residual_i(&self) -> na::DVector<f64> {
        FactorGraph::get_residual_i(self)
    }

    fn next_vertex_id(&self) -> usize {
        self.get_vertex_id()
    }

    fn next_factor_id(&self) -> usize {
        self.get_edge_id()
    }

    fn update_delta_flat(&mut self, delta: &na::DVector<f64>) {
        FactorGraph::update_delta(self, delta);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// A [`TreeGraph`] that shares one `Graph` with other owners.
///
/// The tree still holds the graph, but a simulation or a UI can keep reading
/// and writing the same state through the handle it already had.
pub struct SharedGraph {
    inner: std::rc::Rc<std::cell::RefCell<Graph>>,
}

impl SharedGraph {
    #[must_use]
    pub const fn new(inner: std::rc::Rc<std::cell::RefCell<Graph>>) -> Self {
        Self { inner }
    }

    /// Another handle to the same graph.
    #[must_use]
    pub fn handle(&self) -> std::rc::Rc<std::cell::RefCell<Graph>> {
        self.inner.clone()
    }
}

impl TreeGraph for SharedGraph {
    fn var_dim(&self, id: usize) -> usize {
        TreeGraph::var_dim(&*self.inner.borrow(), id)
    }
    fn is_optimizable(&self, id: usize) -> bool {
        TreeGraph::is_optimizable(&*self.inner.borrow(), id)
    }
    fn var_clone(&self, id: usize) -> Option<Box<dyn VertexTrait>> {
        TreeGraph::var_clone(&*self.inner.borrow(), id)
    }
    fn var_ids(&self) -> Vec<usize> {
        TreeGraph::var_ids(&*self.inner.borrow())
    }
    fn var_ids_not_in(&self, known: &HashSet<usize>) -> Vec<usize> {
        TreeGraph::var_ids_not_in(&*self.inner.borrow(), known)
    }
    fn apply_delta(&mut self, id: usize, delta: &na::DVector<f64>) -> f64 {
        TreeGraph::apply_delta(&mut *self.inner.borrow_mut(), id, delta)
    }
    fn drift_from(&self, id: usize, linpoint: &dyn VertexTrait) -> f64 {
        TreeGraph::drift_from(&*self.inner.borrow(), id, linpoint)
    }
    fn snapshot_vars(&self) -> HashMap<usize, Box<dyn VertexTrait>> {
        TreeGraph::snapshot_vars(&*self.inner.borrow())
    }
    fn restore_vars(&mut self, vars: &HashMap<usize, Box<dyn VertexTrait>>) {
        TreeGraph::restore_vars(&mut *self.inner.borrow_mut(), vars);
    }
    fn factor_ids_touching(&self, var: usize) -> Vec<usize> {
        TreeGraph::factor_ids_touching(&*self.inner.borrow(), var)
    }
    fn factor_vars(&self, fid: usize) -> Vec<usize> {
        TreeGraph::factor_vars(&*self.inner.borrow(), fid)
    }
    fn factor_is_linear(&self, fid: usize) -> bool {
        TreeGraph::factor_is_linear(&*self.inner.borrow(), fid)
    }
    fn factor_by_id(&self, fid: usize) -> Option<Box<dyn EdgeTrait>> {
        TreeGraph::factor_by_id(&*self.inner.borrow(), fid)
    }
    fn factor_blocks(&self, fid: usize) -> FactorBlocks {
        TreeGraph::factor_blocks(&*self.inner.borrow(), fid)
    }
    fn compute_all_jacobians(&mut self) {
        TreeGraph::compute_all_jacobians(&mut *self.inner.borrow_mut());
    }
    fn remove_factor(&mut self, fid: usize) {
        TreeGraph::remove_factor(&mut *self.inner.borrow_mut(), fid);
    }
    fn add_factor(&mut self, factor: Box<dyn EdgeTrait>) -> usize {
        TreeGraph::add_factor(&mut *self.inner.borrow_mut(), factor)
    }
    fn add_vertex(&mut self, id: usize, v: Box<dyn VertexTrait>) {
        TreeGraph::add_vertex(&mut *self.inner.borrow_mut(), id, v);
    }
    fn has_vertex(&self, id: usize) -> bool {
        TreeGraph::has_vertex(&*self.inner.borrow(), id)
    }
    fn refresh_maps(&mut self) {
        TreeGraph::refresh_maps(&mut *self.inner.borrow_mut());
    }
    fn prune_less_than(&mut self, max_id: usize) {
        TreeGraph::prune_less_than(&mut *self.inner.borrow_mut(), max_id);
    }
    fn snapshot(&self) -> Box<dyn TreeGraph> {
        Box::new(self.inner.borrow().clone())
    }
    fn without_separator_factors(&self) -> Box<dyn TreeGraph> {
        TreeGraph::without_separator_factors(&*self.inner.borrow())
    }
    fn elimination_order(&mut self) -> Vec<usize> {
        TreeGraph::elimination_order(&mut *self.inner.borrow_mut())
    }
    fn subgraph(&self, vars: &HashSet<usize>, extra_factors: &[usize]) -> Box<dyn TreeGraph> {
        TreeGraph::subgraph(&*self.inner.borrow(), vars, extra_factors)
    }
    fn chi2(&self) -> f64 {
        TreeGraph::chi2(&*self.inner.borrow())
    }
    fn residual_norm(&self) -> f64 {
        TreeGraph::residual_norm(&*self.inner.borrow())
    }
    fn residual(&self) -> na::DVector<f64> {
        TreeGraph::residual(&*self.inner.borrow())
    }
    fn residual_i(&self) -> na::DVector<f64> {
        TreeGraph::residual_i(&*self.inner.borrow())
    }
    fn next_vertex_id(&self) -> usize {
        TreeGraph::next_vertex_id(&*self.inner.borrow())
    }
    fn next_factor_id(&self) -> usize {
        TreeGraph::next_factor_id(&*self.inner.borrow())
    }
    fn update_delta_flat(&mut self, delta: &na::DVector<f64>) {
        TreeGraph::update_delta_flat(&mut *self.inner.borrow_mut(), delta);
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[derive(Clone, Default)]
pub struct Clique {
    pub target: usize,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub conditional: GaussianConditional,
    /// Edge id of the separator factor spanning this clique, if it is stored.
    pub marginal_edge_id: Option<usize>,
}

pub struct BayesTree {
    graph: Box<dyn TreeGraph>,
    cliques: HashMap<usize, Clique>,
    var_to_clique: HashMap<usize, usize>,
    order: Vec<usize>,
    conditionals: Vec<GaussianConditional>,
    linpoint: HashMap<usize, Box<dyn VertexTrait>>,
    relinearize_threshold: f64,
}

impl BayesTree {
    #[must_use]
    pub fn new(graph: Box<dyn TreeGraph>) -> Self {
        Self {
            graph,
            cliques: HashMap::new(),
            var_to_clique: HashMap::new(),
            order: Vec::new(),
            conditionals: Vec::new(),
            linpoint: HashMap::new(),
            relinearize_threshold: 0.0,
        }
    }

    #[must_use]
    pub fn with_threshold(graph: Box<dyn TreeGraph>, threshold: f64) -> Self {
        Self {
            relinearize_threshold: threshold,
            ..Self::new(graph)
        }
    }

    #[must_use]
    pub fn graph(&self) -> &dyn TreeGraph {
        self.graph.as_ref()
    }

    pub fn graph_mut(&mut self) -> &mut dyn TreeGraph {
        self.graph.as_mut()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub const fn set_relinearize_threshold(&mut self, threshold: f64) {
        self.relinearize_threshold = threshold;
    }

    #[must_use]
    pub const fn relinearize_threshold(&self) -> f64 {
        self.relinearize_threshold
    }

    // ============================================================ linearization

    /// Variables whose linearization is stale: touched by a new factor, or
    /// drifted past `relinearize_threshold` since the last elimination.
    #[must_use]
    pub fn relinearized_vars(&self, new_factor_vars: &HashSet<usize>) -> HashSet<usize> {
        let mut relinearized = HashSet::new();
        for id in self.graph.var_ids() {
            if !self.graph.is_optimizable(id) {
                continue;
            }
            if new_factor_vars.contains(&id) {
                relinearized.insert(id);
                continue;
            }
            match self.linpoint.get(&id) {
                Some(lp) => {
                    if self.graph.drift_from(id, lp.as_ref()) > self.relinearize_threshold {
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
    fn add_new_cliques(&mut self, new_vars: &[usize]) {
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
            for fid in self.graph.factor_ids_touching(nv) {
                if self.graph.factor_is_linear(fid) {
                    continue;
                }
                for v in self.graph.factor_vars(fid) {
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
            if let Some(v) = self.graph.var_clone(nv) {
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
    pub fn build(&mut self, lambda: f64) {
        let order = self.graph.elimination_order();
        let mut sub = self.graph.snapshot();
        sub.compute_all_jacobians();
        let (conds, marginals) = Self::eliminate_all(sub.as_mut(), &order, lambda);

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
                let id = self.graph.add_factor(Box::new(marg.clone()));
                cliques.get_mut(&i).unwrap().marginal_edge_id = Some(id);
            }
        }

        self.cliques = cliques;
        self.var_to_clique = var_to_clique;
        self.order = order;
        self.conditionals = conds;
        self.linpoint = self
            .graph
            .var_ids()
            .into_iter()
            .filter_map(|id| self.graph.var_clone(id).map(|v| (id, v)))
            .collect();
    }

    /// Adds cliques for newly inserted variables and re-linearizes the lowest
    /// clique that sees all of them.
    pub fn extend(&mut self, new_vars: &[usize], lambda: f64) {
        self.add_new_cliques(new_vars);

        let mut attachment: HashSet<usize> = HashSet::new();
        for &nv in new_vars {
            for fid in self.graph.factor_ids_touching(nv) {
                if self.graph.factor_is_linear(fid) {
                    continue;
                }
                for v in self.graph.factor_vars(fid) {
                    if let Some(&c) = self.var_to_clique.get(&v) {
                        attachment.insert(c);
                    }
                }
            }
        }
        let mut cliques: Vec<usize> = attachment.into_iter().collect();
        cliques.sort_unstable();
        if let Some(top) = self.lca_of_cliques(&cliques) {
            self.reeliminate_subtree(top, lambda);
        }
    }

    /// Re-eliminates the subtree rooted at `top`, refreshing its conditionals,
    /// separator factors and linearization points.
    ///
    /// # Panics
    /// If `top` is not a clique of this tree.
    pub fn reeliminate_subtree(&mut self, top: usize, lambda: f64) {
        let affected_targets = self.subtree_targets(top);
        let top_m_id = self.cliques[&top]
            .parent
            .and_then(|p| self.cliques[&p].marginal_edge_id);

        let subtree_vars: HashSet<usize> = affected_targets.iter().copied().collect();
        let extra: Vec<usize> = top_m_id.into_iter().collect();
        let mut sub = self.graph.subgraph(&subtree_vars, &extra);
        sub.compute_all_jacobians();
        let (new_conds, marginals) = Self::eliminate_all(sub.as_mut(), &affected_targets, lambda);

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
                self.graph.remove_factor(old);
            }
            let id = self.graph.add_factor(Box::new(marg.clone()));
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
                self.graph.remove_factor(old);
            }
            let id = self.graph.add_factor(Box::new(marg.clone()));
            self.cliques.get_mut(&top).unwrap().marginal_edge_id = Some(id);
        }

        let mut vars: HashSet<usize> = HashSet::new();
        for c in self.subtree_cliques(top) {
            vars.insert(self.cliques[&c].target);
            vars.extend(self.cliques[&c].conditional.neighbor_ids.iter().copied());
        }
        for v in vars {
            if let Some(clone) = self.graph.var_clone(v) {
                self.linpoint.insert(v, clone);
            }
        }
    }

    /// Increments of every variable, from the current conditionals.
    /// Increments of every variable, from the current conditionals.
    /// Re-linearizes every subtree touched by `new_factor_vars` or by drift.
    ///
    /// Returns the number of re-eliminated subtrees; zero means nothing moved.
    pub fn relinearize(&mut self, new_factor_vars: &HashSet<usize>, lambda: f64) -> usize {
        let changed = self.relinearized_vars(new_factor_vars);
        let affected = self.affected_cliques(&changed);
        let tops = self.top_affected_cliques(&affected);
        for top in tops {
            self.reeliminate_subtree(top, lambda);
        }
        affected.len()
    }

    /// Variables of the graph that the tree has never seen.
    #[must_use]
    pub fn new_variables(&self) -> Vec<usize> {
        let known: HashSet<usize> = self.order.iter().copied().collect();
        self.graph.var_ids_not_in(&known)
    }

    /// Increments of every variable, from the current conditionals.
    #[must_use]
    pub fn compute_deltas(&self) -> HashMap<usize, na::DVector<f64>> {
        accumulate_deltas(self.graph.as_ref(), self.conditionals.iter().rev().cloned())
    }

    /// Applies the current conditionals to the graph.
    pub fn apply_conditionals(&mut self) -> f64 {
        let deltas = self.compute_deltas();
        apply_deltas(self.graph.as_mut(), &deltas)
    }

    /// Factors absorbed by eliminating `curr_id` from `g`: every factor in the
    /// subgraph that touches it, excluding separator (linear) factors that are
    /// re-derived rather than absorbed.
    fn absorbed_factors(g: &dyn TreeGraph, curr_id: usize) -> Vec<usize> {
        let factor_ids = g.factor_ids_touching(curr_id);
        let mut absorbed = Vec::new();
        for fid in &factor_ids {
            if g.factor_is_linear(*fid) {
                continue;
            }
            absorbed.push(*fid);
        }
        absorbed
    }

    /// Eliminates `curr_id` from `g`, returning its separator factor and its
    /// conditional. `g` is mutated: every factor touching `curr_id` is removed.
    pub fn eliminate_one(
        g: &mut dyn TreeGraph,
        curr_id: usize,
        lambda: f64,
    ) -> (Option<MarginalEdge>, GaussianConditional) {
        let mut variables: HashSet<usize> = HashSet::from([curr_id]);
        let factor_ids = g.factor_ids_touching(curr_id);
        let absorbed = Self::absorbed_factors(g, curr_id);
        for fid in &factor_ids {
            for v in g.factor_vars(*fid) {
                if g.is_optimizable(v) {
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
            let dim = g.var_dim(v);
            offsets.insert(v, (total_dim, dim));
            total_dim += dim;
        }
        let target_dim = offsets[&curr_id].1;
        let separator_dim = total_dim - target_dim;

        let mut big_h = na::DMatrix::zeros(total_dim, total_dim);
        let mut big_b = na::DVector::zeros(total_dim);

        for fid in &factor_ids {
            let f_vars = g.factor_vars(*fid);
            let blocks = g.factor_blocks(*fid);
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
                l: chol.l().into_owned(),
            },
        )
    }

    /// Eliminates every variable of `order`, feeding each separator factor back
    /// into `g` so the next elimination can use it.
    pub fn eliminate_all(
        g: &mut dyn TreeGraph,
        order: &[usize],
        lambda: f64,
    ) -> (Vec<GaussianConditional>, Vec<Option<MarginalEdge>>) {
        let mut conds = Vec::with_capacity(order.len());
        let mut marginals = Vec::with_capacity(order.len());
        for &id in order {
            let (marginal, cond) = Self::eliminate_one(g, id, lambda);
            let stale: Vec<usize> = g.factor_ids_touching(id);
            for fid in stale {
                g.remove_factor(fid);
            }
            if let Some(m) = &marginal {
                g.add_factor(Box::new(m.clone()));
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
pub fn accumulate_deltas(
    g: &dyn TreeGraph,
    conds: impl DoubleEndedIterator<Item = GaussianConditional>,
) -> HashMap<usize, na::DVector<f64>> {
    let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
    for cond in conds.into_iter().rev() {
        let dims: HashMap<usize, usize> = cond
            .neighbor_ids
            .iter()
            .map(|n| (*n, g.var_dim(*n)))
            .collect();
        let delta = cond.delta(&dims, &deltas);
        deltas.insert(cond.target_id, delta);
    }
    deltas
}

/// Applies the increments and returns the largest displacement.
pub fn apply_deltas<S: std::hash::BuildHasher + Default>(
    g: &mut dyn TreeGraph,
    deltas: &HashMap<usize, na::DVector<f64>, S>,
) -> f64 {
    let mut maxd: f64 = 0.0;
    for (id, d) in deltas {
        maxd = maxd.max(g.apply_delta(*id, d));
    }
    maxd
}
