use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::time::Instant;

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::EdgeTrait;
use crate::edges::marginal_edge::{GaussianConditional, MarginalEdge};
use crate::vertices::vertex::VertexTrait;

use crate::solvers::graph::Graph;
use crate::solvers::solver_traits::{
    FactorGraph, GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason,
};

pub struct BayesSolver {
    pub base: Rc<RefCell<Graph>>,
    pub bayes_tree: Option<BayesTree>,
    pub relinearize_threshold: f64,
}

impl BayesSolver {
    pub fn new(base: Rc<RefCell<Graph>>) -> Self {
        Self {
            base,
            bayes_tree: None,
            relinearize_threshold: 0.0,
        }
    }

    pub fn new_with_threshold(base: Rc<RefCell<Graph>>, threshold: f64) -> Self {
        Self {
            base,
            bayes_tree: None,
            relinearize_threshold: threshold,
        }
    }
}

impl BayesSolver {
    fn eliminate_one_in(
        graph: &mut Graph,
        curr_id: usize,
        lambda: f64,
    ) -> (Option<GaussianConditional>, Option<MarginalEdge>) {
        let (marginal, cond) = BayesTree::eliminate_one_factor(graph, curr_id, lambda);
        graph
            .edges
            .retain(|_, e| !e.get_vertices().contains(&curr_id));
        graph.vertices.remove(&curr_id);
        (
            Some(cond),
            if marginal.neighbor_ids.is_empty() {
                None
            } else {
                Some(marginal)
            },
        )
    }

    fn eliminate_all_in_with_lambda(
        graph: &mut Graph,
        order: &[usize],
        lambda: f64,
    ) -> (Vec<Option<GaussianConditional>>, Vec<Option<MarginalEdge>>) {
        let mut conds = Vec::new();
        let mut marginals = Vec::new();
        for j in order {
            let (cond, m) = Self::eliminate_one_in(graph, *j, lambda);
            if let Some(marg) = &m {
                graph.add_edge(marg.clone());
            }
            conds.push(cond);
            marginals.push(m);
        }
        (conds, marginals)
    }

    fn back_substitute_and_update(
        &mut self,
        net: Vec<Option<GaussianConditional>>,
        vertex_ids: &[usize],
    ) -> f64 {
        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
        for cond in net.into_iter().rev() {
            let cond = match cond {
                Some(c) => c,
                None => continue,
            };
            let mut sep_delta = na::DVector::zeros(cond.gg.ncols());
            let mut cursor = 0;
            {
                let base = self.base.borrow();
                for n_id in &cond.neighbor_ids {
                    let dim = base.vertices[n_id].get_optim_size();
                    if let Some(d) = deltas.get(n_id) {
                        sep_delta.rows_mut(cursor, dim).copy_from(d);
                    }
                    cursor += dim;
                }
            }
            deltas.insert(cond.target_id, &cond.g - (&cond.gg * &sep_delta));
        }
        let mut base = self.base.borrow_mut();
        let mut maxd: f64 = 0.0;
        for key in vertex_ids {
            let Some(d) = deltas.get(key) else {
                continue;
            };
            if let Some(vertex) = base.vertices.get_mut(key)
                && vertex.is_optimizable()
            {
                let before = vertex.clone_as_box();
                vertex.delta_update(d);
                let dd = before.as_ref().cmp(vertex.as_ref());
                maxd = maxd.max(dd);
            }
        }
        maxd
    }

    fn solve_lm(
        &mut self,
        max_iter: usize,
        lambda_init: f64,
        lambda_factor: f64,
        lambda_max: f64,
        chi2_tol: f64,
    ) -> SolveResult {
        let mut prev_chi2 = self.base.borrow().get_chi2();
        let mut lambda = lambda_init.max(1e-6);
        for _ in 0..max_iter {
            self.base.borrow_mut().compute_all_jacobians();
            let vertex_ids: Vec<usize> = self.base.borrow().vertices.keys().copied().collect();
            let mut g = self.base.borrow().clone();
            let order = g.compute_order();
            let (net, _) = Self::eliminate_all_in_with_lambda(&mut g, &order, lambda);
            let saved_verts = self.base.borrow().vertices.clone();
            let maxd = self.back_substitute_and_update(net, &vertex_ids);
            let chi2 = self.base.borrow().get_chi2();
            if chi2 <= prev_chi2 {
                lambda = (lambda / lambda_factor).max(1e-6);
                if maxd < 1e-9 || prev_chi2 - chi2 < chi2_tol {
                    self.base.borrow_mut().compute_edge_map();
                    return SolveResult {
                        chi: chi2,
                        err: self.base.borrow().get_residual().norm(),
                        stop_reason: StopReason::ChiThresh,
                    };
                }
                prev_chi2 = chi2;
            } else {
                self.base.borrow_mut().vertices = saved_verts;
                lambda *= lambda_factor;
                if lambda > lambda_max {
                    self.base.borrow_mut().compute_edge_map();
                    return SolveResult {
                        chi: prev_chi2,
                        err: self.base.borrow().get_residual().norm(),
                        stop_reason: StopReason::MaxLambda,
                    };
                }
            }
        }
        self.base.borrow_mut().compute_edge_map();
        let final_chi = self.base.borrow().get_chi2();
        SolveResult {
            chi: final_chi,
            err: self.base.borrow().get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }

    fn is_marginal(e: &dyn EdgeTrait) -> bool {
        e.as_any().downcast_ref::<MarginalEdge>().is_some()
    }

    fn build_tree(&mut self, lambda: f64) {
        let order = self.base.borrow().compute_order();
        let mut factors_per: HashMap<usize, Vec<usize>> = HashMap::new();
        {
            let g = self.base.borrow();
            for &x in &order {
                let mut inc: Vec<usize> = g
                    .get_edges_by_vertex(x)
                    .into_iter()
                    .filter(|eid| !Self::is_marginal(g.edges[eid].as_ref()))
                    .collect();
                inc.sort();
                factors_per.insert(x, inc);
            }
        }
        let mut g = self.base.borrow().clone();
        g.compute_all_jacobians();
        let (conds, marginals) = Self::eliminate_all_in_with_lambda(&mut g, &order, lambda);

        let mut cliques: HashMap<usize, Clique> = HashMap::new();
        let mut var_to_clique: HashMap<usize, usize> = HashMap::new();
        for i in 0..order.len() {
            let x = order[i];
            let cond = conds[i].clone().expect("conditional missing");
            cliques.insert(
                i,
                Clique {
                    target: x,
                    parent: None,
                    children: Vec::new(),
                    conditional: cond,
                    marginal_edge_id: None,
                },
            );
            var_to_clique.insert(x, i);
        }
        for i in 0..order.len() {
            let separator = cliques[&i].conditional.neighbor_ids.clone();
            let mut parent = None;
            for &s in &separator {
                if let Some(pos) = order.iter().position(|&y| y == s)
                    && pos > i
                {
                    parent = Some(var_to_clique[&s]);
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

        let mut m_ids: Vec<Option<usize>> = vec![None; order.len()];
        {
            let mut g = self.base.borrow_mut();
            for i in 0..order.len() {
                if let Some(marg) = &marginals[i]
                    && cliques[&i].parent.is_some()
                {
                    let id = g.add_edge(marg.clone());
                    m_ids[i] = Some(id);
                }
            }
            g.compute_edge_map();
        }
        for (i, m_id) in m_ids.iter().enumerate() {
            cliques.get_mut(&i).unwrap().marginal_edge_id = *m_id;
        }

        let linpoint: HashMap<usize, Box<dyn VertexTrait>> = self
            .base
            .borrow()
            .vertices
            .iter()
            .map(|(k, v)| (*k, v.clone_as_box()))
            .collect();
        let conditionals: Vec<GaussianConditional> =
            conds.into_iter().map(|c| c.unwrap()).collect();
        self.bayes_tree = Some(BayesTree {
            cliques,
            var_to_clique,
            order,
            conditionals,
            linpoint,
        });
    }

    fn compute_relinearized_vars(&self, new_factor_vars: &HashSet<usize>) -> HashSet<usize> {
        let tree = self.bayes_tree.as_ref().unwrap();
        let g = self.base.borrow();
        let mut relinearized = HashSet::new();
        for (id, v) in g.vertices.iter() {
            if !v.is_optimizable() {
                continue;
            }
            if new_factor_vars.contains(id) {
                relinearized.insert(*id);
                continue;
            }
            match tree.linpoint.get(id) {
                Some(lp) => {
                    if v.as_ref().cmp(lp.as_ref()) > self.relinearize_threshold {
                        relinearized.insert(*id);
                    }
                }
                None => {
                    relinearized.insert(*id);
                }
            }
        }
        relinearized
    }

    fn affected_cliques(&self, changed: &HashSet<usize>) -> HashSet<usize> {
        let tree = self.bayes_tree.as_ref().unwrap();
        let mut affected = HashSet::new();
        for v in changed {
            if let Some(&c) = tree.var_to_clique.get(v) {
                let mut cur = Some(c);
                while let Some(ci) = cur {
                    affected.insert(ci);
                    cur = tree.cliques[&ci].parent;
                }
            }
        }
        affected
    }

    fn top_affected_cliques(&self, affected: &HashSet<usize>) -> Vec<usize> {
        let tree = self.bayes_tree.as_ref().unwrap();
        affected
            .iter()
            .copied()
            .filter(|&c| match tree.cliques[&c].parent {
                Some(p) => !affected.contains(&p),
                None => true,
            })
            .collect()
    }

    fn reeliminate_subtree(&mut self, top: usize, lambda: f64) {
        let (affected_targets, top_m_id) = {
            let tree = self.bayes_tree.as_ref().unwrap();
            let mut subtree: HashSet<usize> = HashSet::new();
            let mut stack = vec![top];
            while let Some(c) = stack.pop() {
                subtree.insert(c);
                for ch in &tree.cliques[&c].children {
                    stack.push(*ch);
                }
            }
            let affected_targets: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|x| subtree.contains(tree.var_to_clique.get(x).unwrap()))
                .collect();
            let top_m_id = tree.cliques[&top]
                .parent
                .and_then(|p| tree.cliques[&p].marginal_edge_id);
            (affected_targets, top_m_id)
        };

        let subtree_targets: HashSet<usize> = affected_targets.iter().copied().collect();
        let mut sub_g = Graph::default();
        {
            let g = self.base.borrow();
            let mut edge_ids: Vec<usize> = Vec::new();
            for &t in &affected_targets {
                for eid in g.get_edges_by_vertex(t) {
                    let e = g.edges[&eid].as_ref();
                    if Self::is_marginal(e) {
                        continue;
                    }
                    let verts = e.get_vertices();
                    let external_optim = verts
                        .iter()
                        .any(|v| g.vertices[v].is_optimizable() && !subtree_targets.contains(v));
                    if external_optim {
                        continue;
                    }
                    edge_ids.push(eid);
                }
            }
            if let Some(m_id) = top_m_id {
                edge_ids.push(m_id);
            }
            edge_ids.sort_unstable();
            edge_ids.dedup();
            for eid in &edge_ids {
                let edge = g.edges[eid].clone_as_box_edge();
                let verts = edge.get_vertices();
                for vid in &verts {
                    if !sub_g.vertices.contains_key(vid) {
                        sub_g.add_vertex_i(*vid, g.vertices[vid].clone_as_box());
                    }
                }
                sub_g.add_edge_i(*eid, edge);
            }
        }

        let (new_conds, marginals) = {
            sub_g.compute_all_jacobians();
            Self::eliminate_all_in_with_lambda(&mut sub_g, &affected_targets, lambda)
        };

        let top_target = self.bayes_tree.as_ref().unwrap().cliques[&top].target;
        let top_pos = affected_targets
            .iter()
            .position(|&x| x == top_target)
            .unwrap();
        let merged: Option<MarginalEdge> = marginals[top_pos].clone();

        {
            let tree = self.bayes_tree.as_mut().unwrap();
            for (i, &t) in affected_targets.iter().enumerate() {
                let pos = tree.order.iter().position(|&x| x == t).unwrap();
                tree.conditionals[pos] = new_conds[i].clone().expect("conditional missing");
            }
        }

        {
            let to_update: Vec<(usize, Option<usize>, MarginalEdge)> = {
                let tree = self.bayes_tree.as_ref().unwrap();
                affected_targets
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &t)| {
                        if t == top_target {
                            return None;
                        }
                        if let Some(m) = &marginals[i] {
                            let idx = tree.var_to_clique[&t];
                            if tree.cliques[&idx].parent.is_some() {
                                return Some((idx, tree.cliques[&idx].marginal_edge_id, m.clone()));
                            }
                        }
                        None
                    })
                    .collect()
            };
            let mut new_ids: Vec<(usize, usize)> = Vec::new();
            {
                let mut g = self.base.borrow_mut();
                for (idx, old_oid, m) in &to_update {
                    if let Some(oid) = old_oid {
                        g.edges.remove(oid);
                    }
                    let id = g.add_edge(m.clone());
                    g.compute_edge_map();
                    new_ids.push((*idx, id));
                }
            }
            let tree = self.bayes_tree.as_mut().unwrap();
            for (idx, id) in new_ids {
                tree.cliques.get_mut(&idx).unwrap().marginal_edge_id = Some(id);
            }
        }

        if top_m_id.is_some()
            && let Some(m) = merged
        {
            let new_id = {
                let mut g = self.base.borrow_mut();
                if let Some(oid) = top_m_id {
                    g.edges.remove(&oid);
                }
                let id = g.add_edge(m);
                g.compute_edge_map();
                id
            };
            self.bayes_tree
                .as_mut()
                .unwrap()
                .cliques
                .get_mut(&top)
                .unwrap()
                .marginal_edge_id = Some(new_id);
        }

        {
            let tree = self.bayes_tree.as_mut().unwrap();
            let g = self.base.borrow();
            let mut vars: HashSet<usize> = HashSet::new();
            let mut stack = vec![top];
            let mut seen: HashSet<usize> = HashSet::new();
            while let Some(c) = stack.pop() {
                if !seen.insert(c) {
                    continue;
                }
                vars.insert(tree.cliques[&c].target);
                for s in &tree.cliques[&c].conditional.neighbor_ids {
                    vars.insert(*s);
                }
                for ch in &tree.cliques[&c].children {
                    stack.push(*ch);
                }
            }
            for v in vars {
                if let Some(vv) = g.vertices.get(&v) {
                    tree.linpoint.insert(v, vv.clone_as_box());
                }
            }
        }
    }

    fn add_new_cliques(&mut self, new_vars: &[usize]) {
        {
            let tree = self.bayes_tree.as_mut().unwrap();
            for &nv in new_vars {
                let idx = tree.order.len();
                tree.order.push(nv);
                tree.var_to_clique.insert(nv, idx);
                tree.cliques.insert(
                    idx,
                    Clique {
                        target: nv,
                        parent: None,
                        children: Vec::new(),
                        conditional: GaussianConditional::default(),
                        marginal_edge_id: None,
                    },
                );
                tree.conditionals.push(GaussianConditional::default());
            }
        }
        {
            let tree = self.bayes_tree.as_mut().unwrap();
            let g = self.base.borrow();
            for &nv in new_vars {
                let my_idx = tree.var_to_clique[&nv];
                let mut adjacent: Vec<usize> = Vec::new();
                for eid in g.get_edges_by_vertex(nv) {
                    if Self::is_marginal(g.edges[&eid].as_ref()) {
                        continue;
                    }
                    for v in g.edges[&eid].get_vertices() {
                        if v == nv {
                            continue;
                        }
                        if let Some(&c) = tree.var_to_clique.get(&v) {
                            adjacent.push(c);
                        }
                    }
                }
                adjacent.sort_unstable();
                adjacent.dedup();
                for &a in &adjacent {
                    let mut is_descendant = false;
                    for &b in &adjacent {
                        if b == a {
                            continue;
                        }
                        let mut cur = Some(a);
                        while let Some(c) = cur {
                            if c == b {
                                is_descendant = true;
                                break;
                            }
                            cur = tree.cliques[&c].parent;
                        }
                        if is_descendant {
                            break;
                        }
                    }
                    if !is_descendant {
                        if let Some(oldp) = tree.cliques[&a].parent {
                            tree.cliques
                                .get_mut(&oldp)
                                .unwrap()
                                .children
                                .retain(|&x| x != a);
                        }
                        tree.cliques.get_mut(&a).unwrap().parent = Some(my_idx);
                        tree.cliques.get_mut(&my_idx).unwrap().children.push(a);
                    }
                }
            }
        }
        {
            let tree = self.bayes_tree.as_mut().unwrap();
            let g = self.base.borrow();
            for &nv in new_vars {
                if let Some(vv) = g.vertices.get(&nv) {
                    tree.linpoint.insert(nv, vv.clone_as_box());
                }
            }
        }
    }

    fn lca_of_cliques(&self, cliques: &[usize]) -> usize {
        let tree = self.bayes_tree.as_ref().unwrap();
        let ancestors_of = |c: usize| -> Vec<usize> {
            let mut v = vec![c];
            let mut cur = c;
            while let Some(p) = tree.cliques[&cur].parent {
                v.push(p);
                cur = p;
            }
            v
        };
        if cliques.is_empty() {
            return 0;
        }
        let mut common = ancestors_of(cliques[0]);
        for c in &cliques[1..] {
            let a = ancestors_of(*c);
            common.retain(|x| a.contains(x));
        }
        *common.last().unwrap()
    }

    fn extend_tree(&mut self, new_vars: &[usize], lambda: f64) {
        self.add_new_cliques(new_vars);
        let attachment_cliques: Vec<usize> = {
            let tree = self.bayes_tree.as_ref().unwrap();
            let g = self.base.borrow();
            let mut fids: Vec<usize> = Vec::new();
            for &nv in new_vars {
                for eid in g.get_edges_by_vertex(nv) {
                    if !Self::is_marginal(g.edges[&eid].as_ref()) {
                        fids.push(eid);
                    }
                }
            }
            fids.sort_unstable();
            fids.dedup();
            let mut set: HashSet<usize> = HashSet::new();
            for eid in &fids {
                for v in g.edges[eid].get_vertices() {
                    if let Some(&c) = tree.var_to_clique.get(&v) {
                        set.insert(c);
                    }
                }
            }
            set.into_iter().collect()
        };
        let top = self.lca_of_cliques(&attachment_cliques);
        self.reeliminate_subtree(top, lambda);
    }

    fn apply_conditionals(&mut self) -> (f64, HashMap<usize, na::DVector<f64>>) {
        let conditionals = self.bayes_tree.as_ref().unwrap().conditionals.clone();
        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
        for cond in conditionals.iter().rev() {
            let mut sep_delta = na::DVector::zeros(cond.gg.ncols());
            let mut cursor = 0;
            {
                let base = self.base.borrow();
                for n_id in &cond.neighbor_ids {
                    let dim = base.vertices[n_id].get_optim_size();
                    if let Some(d) = deltas.get(n_id) {
                        sep_delta.rows_mut(cursor, dim).copy_from(d);
                    }
                    cursor += dim;
                }
            }
            deltas.insert(cond.target_id, &cond.g - (&cond.gg * &sep_delta));
        }
        let mut base = self.base.borrow_mut();
        let mut maxd = 0.0f64;
        for (key, d) in &deltas {
            if let Some(vertex) = base.vertices.get_mut(key)
                && vertex.is_optimizable()
            {
                let before = vertex.clone_as_box();
                vertex.delta_update(d);
                let dd = before.as_ref().cmp(vertex.as_ref());
                maxd = maxd.max(dd);
            }
        }
        (maxd, deltas)
    }
}

#[derive(Clone, Default)]
pub struct Clique {
    target: usize,
    parent: Option<usize>,
    children: Vec<usize>,
    conditional: GaussianConditional,
    marginal_edge_id: Option<usize>,
}

pub struct BayesTree {
    cliques: HashMap<usize, Clique>,
    var_to_clique: HashMap<usize, usize>,
    order: Vec<usize>,
    conditionals: Vec<GaussianConditional>,
    linpoint: HashMap<usize, Box<dyn VertexTrait>>,
}

impl BayesTree {
    fn eliminate_one_factor(
        graph: &mut Graph,
        curr_id: usize,
        lambda: f64,
    ) -> (MarginalEdge, GaussianConditional) {
        let mut variables = HashSet::new();
        variables.insert(curr_id);
        let mut factors: Vec<Box<dyn EdgeTrait>> = Vec::new();
        let mut fids: Vec<usize> = graph.edges.keys().copied().collect();
        fids.sort_unstable();
        for fid in fids {
            let f = &graph.edges[&fid];
            if f.get_vertices().contains(&curr_id) {
                factors.push(f.clone());
                for v_id in f.get_vertices() {
                    if graph.vertices[&v_id].get_optim_size() > 0 {
                        variables.insert(v_id);
                    }
                }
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
            let dim = graph.vertices[&v_id].get_optim_size();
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

            let dense_block = f.get_jacobian(0).nrows() == f_h.nrows();

            if dense_block {
                let n = f_vars.len();
                let mut local_off = vec![0usize; n];
                let mut is_optim = vec![false; n];
                let mut acc = 0usize;
                for i in 0..n {
                    let os = graph.vertices[&f_vars[i]].get_optim_size();
                    if os > 0 {
                        is_optim[i] = true;
                        local_off[i] = acc;
                        acc += os;
                    }
                }
                assert_eq!(f_h.nrows(), acc, "dense block hessian size mismatch");
                let f_b = f.get_b_vec(&graph.query_vertices(&f_vars));
                assert_eq!(f_b.nrows(), acc, "dense block b size mismatch");
                for i in 0..n {
                    if !is_optim[i] {
                        continue;
                    }
                    let (gr, rd) = offsets[&f_vars[i]];
                    for j in 0..n {
                        if !is_optim[j] {
                            continue;
                        }
                        let (gc, cd) = offsets[&f_vars[j]];
                        let block = f_h.view((local_off[i], local_off[j]), (rd, cd));
                        big_h.view_mut((gr, gc), (rd, cd)).copy_from(&block);
                    }
                    let b_block = f_b.rows(local_off[i], rd);
                    big_b.rows_mut(gr, rd).copy_from(&b_block);
                }
                continue;
            }

            let vvec = graph.query_vertices(&f_vars);
            let f_b = f.get_b_vec(&vvec);

            let n = f_vars.len();
            let mut full_offsets = vec![0usize; n];
            let mut opt_offsets = vec![0usize; n];
            let mut is_optim = vec![false; n];
            let mut acc_full = 0usize;
            let mut acc_opt = 0usize;
            for i in 0..n {
                full_offsets[i] = acc_full;
                let vid = f_vars[i];
                let os = graph.vertices[&vid].get_optim_size();
                if os > 0 {
                    is_optim[i] = true;
                    opt_offsets[i] = acc_opt;
                    acc_opt += os;
                }
                acc_full += f.get_jacobian(i).ncols();
            }

            assert!(
                f_h.is_square(),
                "Factor Hessian must be square! Got {}x{}",
                f_h.nrows(),
                f_h.ncols()
            );
            assert_eq!(
                f_h.nrows(),
                acc_full,
                "Factor Hessian dimension mismatch in factor assembly"
            );
            assert_eq!(
                f_b.nrows(),
                acc_opt,
                "Factor gradient dimension mismatch in factor assembly"
            );

            for i in 0..n {
                if !is_optim[i] {
                    continue;
                }
                let vid_i = f_vars[i];
                let (global_row, row_dim) = offsets[&vid_i];
                for j in 0..n {
                    if !is_optim[j] {
                        continue;
                    }
                    let vid_j = f_vars[j];
                    let (global_col, col_dim) = offsets[&vid_j];
                    let block = f_h.view((full_offsets[i], full_offsets[j]), (row_dim, col_dim));
                    big_h
                        .view_mut((global_row, global_col), (row_dim, col_dim))
                        .copy_from(&block);
                }
                let b_block = f_b.rows(opt_offsets[i], row_dim);
                big_b.rows_mut(global_row, row_dim).copy_from(&b_block);
            }
        }

        let h_tt = big_h.view((0, 0), (target_dim, target_dim));
        let h_ts = big_h.view((0, target_dim), (target_dim, separator_dim));
        let h_st = big_h.view((target_dim, 0), (separator_dim, target_dim));
        let h_ss = big_h.view((target_dim, target_dim), (separator_dim, separator_dim));
        let b_t = big_b.rows(0, target_dim);
        let b_s = big_b.rows(target_dim, separator_dim);

        let chol = {
            let base = h_tt.clone_owned();
            let mut damping = if lambda > 0.0 {
                lambda
            } else {
                base.diagonal().max() * 1e-12
            };
            let mut h = base.clone();
            if lambda > 0.0 {
                h += na::DMatrix::identity(target_dim, target_dim) * lambda;
            }
            let mut c = h.cholesky();
            while c.is_none() {
                damping *= 10.0;
                h = base.clone();
                h += na::DMatrix::identity(target_dim, target_dim) * damping;
                c = h.cholesky();
            }
            c.unwrap()
        };

        let g = chol.solve(&b_t);
        let gg = chol.solve(&h_ts);

        let mut h_marginal = h_ss.into_owned() - (h_st * &gg);
        h_marginal = (&h_marginal + h_marginal.transpose()) * 0.5;
        let b_marginal = b_s.into_owned() - (h_st * &g);

        let neighbor_ids: Vec<usize> = sorted_vars.into_iter().skip(1).collect();
        let neighbor_ids_for_cond = neighbor_ids.clone();

        (
            MarginalEdge {
                neighbor_ids,
                h_marginal,
                b_marginal,
                jac: na::DMatrix::identity(separator_dim, separator_dim),
                delta: na::DVector::zeros(separator_dim),
            },
            GaussianConditional {
                target_id: curr_id,
                neighbor_ids: neighbor_ids_for_cond,
                g,
                gg,
                l: chol.l().into_owned(),
            },
        )
    }
}

impl SolverTraits<GN> for BayesSolver {
    fn solve(&mut self, opts: GNOpts) -> SolveResult {
        self.solve_lm(opts.max_iter, 0.0, 1.0, f64::MAX, opts.chi2_tol)
    }
}

impl SolverTraits<LM> for BayesSolver {
    fn solve(&mut self, opts: LMOpts) -> SolveResult {
        self.solve_lm(
            opts.max_iter,
            opts.lambda_init,
            opts.lambda_factor,
            opts.lambda_max,
            opts.chi2_tol,
        )
    }
}

impl BayesSolver {
    pub fn solve(&mut self, max_iter: usize, lambda_init: f64) -> SolveResult {
        self.solve_lm(max_iter, lambda_init, 1.0, f64::MAX, 1e-8)
    }
}

impl FactorGraph for BayesSolver {
    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.base.borrow().get_edges_by_vertex(vertex_id)
    }

    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        self.base.borrow_mut().add_vertex(in_)
    }

    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        self.base.borrow_mut().add_edge(in_)
    }

    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.base.borrow_mut().add_vertex_i(i, in_)
    }

    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        self.base.borrow_mut().add_edge_i(i, in_)
    }

    fn get_vertex_id(&self) -> usize {
        self.base.borrow().get_vertex_id()
    }

    fn get_edge_id(&self) -> usize {
        self.base.borrow().get_edge_id()
    }

    fn update_delta(&mut self, delta: &na::DVector<f64>) {
        self.base.borrow_mut().update_delta(delta)
    }

    fn get_residual(&self) -> na::DVector<f64> {
        self.base.borrow().get_residual()
    }

    fn get_residual_i(&self) -> na::DVector<f64> {
        self.base.borrow().get_residual_i()
    }

    fn get_chi2(&self) -> f64 {
        self.base.borrow().get_chi2()
    }

    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        self.base.borrow_mut().prune_graph_less_than(max_vertex)
    }

    fn compute_all_jacobians(&mut self) {
        self.base.borrow_mut().compute_all_jacobians()
    }

    fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) -> SolveResult {
        let new_factor_vars: HashSet<usize> =
            new_factors.iter().flat_map(|e| e.get_vertices()).collect();
        self.base.borrow_mut().update(new_vertices, new_factors);
        let new_vars: Vec<usize> = {
            let g = self.base.borrow();
            match &self.bayes_tree {
                Some(t) => g
                    .vertices
                    .iter()
                    .filter(|(k, v)| v.is_optimizable() && !t.order.contains(k))
                    .map(|(k, _)| *k)
                    .collect(),
                None => Vec::new(),
            }
        };
        let has_new_vars = !new_vars.is_empty();

        let opts = LMOpts::default();
        if self.bayes_tree.is_none() {
            self.build_tree(opts.lambda_init.max(1e-6));
        } else if has_new_vars {
            self.extend_tree(&new_vars, opts.lambda_init.max(1e-6));
        }

        let mut lambda = opts.lambda_init.max(1e-6);
        let mut prev_chi2 = self.base.borrow().get_chi2();
        let mut stop = StopReason::IterReached;
        let start = Instant::now();
        for _ in 0..opts.max_iter {
            if start.elapsed().as_secs_f64() > 10.0 {
                stop = StopReason::IterReached;
                break;
            }
            let relinearized = self.compute_relinearized_vars(&new_factor_vars);
            let affected = self.affected_cliques(&relinearized);
            if affected.is_empty() {
                stop = StopReason::ChiThresh;
                break;
            }
            let tops = self.top_affected_cliques(&affected);
            for tc in tops {
                self.reeliminate_subtree(tc, lambda);
            }
            let saved_verts = self.base.borrow().vertices.clone();
            let (maxd, _deltas) = self.apply_conditionals();
            let chi2 = self.base.borrow().get_chi2();
            if chi2 <= prev_chi2 {
                lambda = (lambda / opts.lambda_factor).max(1e-6);
                if maxd < opts.step_tol {
                    stop = StopReason::ChiThresh;
                    break;
                }
                prev_chi2 = chi2;
            } else {
                self.base.borrow_mut().vertices = saved_verts;
                lambda *= opts.lambda_factor;
                if lambda > opts.lambda_max {
                    stop = StopReason::MaxLambda;
                    break;
                }
            }
        }

        SolveResult {
            chi: self.base.borrow().get_chi2(),
            err: self.base.borrow().get_residual().norm(),
            stop_reason: stop,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::binary_lie_between::BinaryLieEdgeBetween;
    use crate::lie_types::lie::{JacobianW, ManifoldW, SqMatrixTrait, TangentW};
    use crate::lie_types::se2::SE2;
    use crate::solvers::sparse_solver::SparseSolver;

    fn inc_chi_value(graph: &Rc<RefCell<Graph>>) -> f64 {
        graph.borrow().get_chi2()
    }
    use crate::vertices::vertex::LieVertex;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn perturbed_vertices(n: usize) -> Vec<(usize, Box<dyn VertexTrait>)> {
        let mut verts = Vec::new();
        let mut truth = ManifoldW::<SE2>::identity();
        verts.push((
            0,
            Box::new(LieVertex::new(truth, false)) as Box<dyn VertexTrait>,
        ));
        for i in 1..n {
            truth *= TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
            let init = truth * TangentW::<SE2>::na_new([0.05, 0.05, 0.02]).eexp();
            verts.push((
                i,
                Box::new(LieVertex::new(init, true)) as Box<dyn VertexTrait>,
            ));
        }
        verts
    }

    fn odometry_edges(n: usize) -> Vec<Box<dyn EdgeTrait>> {
        let mut edges = Vec::new();
        for i in 1..n {
            let meas = TangentW::<SE2>::na_new([1.0 + 0.01, 0.0, 0.0]).eexp();
            let info = JacobianW::<SE2>::identity();
            edges.push(
                Box::new(BinaryLieEdgeBetween::<SE2>::new(meas, [i - 1, i], info))
                    as Box<dyn EdgeTrait>,
            );
        }
        edges
    }

    fn loop_edge(n: usize) -> Box<dyn EdgeTrait> {
        let meas = TangentW::<SE2>::na_new([(n as f64) - 1.0 + 0.02, 0.0, 0.0]).eexp();
        let info = JacobianW::<SE2>::identity();
        Box::new(BinaryLieEdgeBetween::<SE2>::new(meas, [0, n - 1], info))
    }

    fn clone_verts(v: &[(usize, Box<dyn VertexTrait>)]) -> Vec<(usize, Box<dyn VertexTrait>)> {
        v.iter().map(|(i, ve)| (*i, ve.clone_as_box())).collect()
    }

    fn clone_edges(e: &[Box<dyn EdgeTrait>]) -> Vec<Box<dyn EdgeTrait>> {
        e.iter().map(|ed| ed.clone_as_box_edge()).collect()
    }

    fn batch_opts() -> LMOpts {
        LMOpts {
            max_iter: 100,
            lambda_init: 1e-4,
            lambda_factor: 10.0,
            lambda_max: 1e10,
            lambda_min: 1e-10,
            chi2_tol: 1e-12,
            step_tol: 1e-12,
            grad_tol: 1e-12,
        }
    }

    fn incremental_matches_batch_impl(threshold: f64, n: usize) {
        let verts = perturbed_vertices(n);
        let odo = odometry_edges(n);

        let g_inc = Rc::new(RefCell::new(Graph::default()));
        let mut inc = BayesSolver::new_with_threshold(g_inc, threshold);
        let r_inc = FactorGraph::update(&mut inc, clone_verts(&verts), clone_edges(&odo));

        let g_batch = Rc::new(RefCell::new(Graph::default()));
        let mut batch = BayesSolver::new(g_batch);
        FactorGraph::update(&mut batch, clone_verts(&verts), clone_edges(&odo));
        let r_batch = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts());

        println!("inc chi {} batch chi {}", r_inc.chi, r_batch.chi);
        assert!(
            (r_inc.chi - r_batch.chi).abs() < 1e-3 * r_batch.chi.max(1.0),
            "initial incremental chi2 {} != batch chi2 {}",
            r_inc.chi,
            r_batch.chi
        );

        let lc = loop_edge(n);
        let r_inc2 = FactorGraph::update(&mut inc, vec![], vec![lc.clone_as_box_edge()]);

        let mut odo3 = clone_edges(&odo);
        odo3.push(lc);
        FactorGraph::update(&mut batch, clone_verts(&verts), odo3);
        let r_batch2 = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts());

        let near_exact = threshold <= 1e-6;
        let chi_factor = if near_exact { 1.5 } else { 25.0 };
        println!("inc2 chi {} batch2 chi {}", r_inc2.chi, r_batch2.chi);
        assert!(
            r_inc2.chi < chi_factor * r_batch2.chi.max(1e-6),
            "loop-closure incremental chi2 {} far from batch chi2 {} (threshold={})",
            r_inc2.chi,
            r_batch2.chi,
            threshold
        );
    }

    #[test]
    fn incremental_matches_batch() {
        incremental_matches_batch_impl(1e-2, 40);
    }

    #[test]
    fn incremental_matches_batch_exact() {
        incremental_matches_batch_impl(1e-9, 40);
    }

    #[test]
    fn incremental_small() {
        let n = 3;
        let verts = perturbed_vertices(n);
        let odo = odometry_edges(n);

        let g_inc = Rc::new(RefCell::new(Graph::default()));
        let mut inc = BayesSolver::new(g_inc);
        let r_inc = FactorGraph::update(&mut inc, clone_verts(&verts), clone_edges(&odo));

        let g_batch = Rc::new(RefCell::new(Graph::default()));
        let mut batch = BayesSolver::new(g_batch);
        FactorGraph::update(&mut batch, clone_verts(&verts), clone_edges(&odo));
        let r_batch = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts());

        assert!(
            (r_inc.chi - r_batch.chi).abs() < 1e-2 * r_batch.chi.max(1.0),
            "inc chi2 {} != batch chi2 {}",
            r_inc.chi,
            r_batch.chi
        );

        let lc = loop_edge(n);
        let r_inc2 = FactorGraph::update(&mut inc, vec![], vec![lc.clone_as_box_edge()]);

        let mut odo3 = clone_edges(&odo);
        odo3.push(lc);
        FactorGraph::update(&mut batch, clone_verts(&verts), odo3);
        let r_batch2 = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts());

        assert!(
            (r_inc2.chi - r_batch2.chi).abs() < 1e-2 * r_batch2.chi.max(1.0),
            "loop inc chi2 {} != batch chi2 {}",
            r_inc2.chi,
            r_batch2.chi
        );
    }

    fn noise_tangent(rng: &mut StdRng, s: f64) -> ManifoldW<SE2> {
        TangentW::<SE2>::na_new([
            rng.random_range(-s..s),
            rng.random_range(-s..s),
            rng.random_range(-s..s),
        ])
        .eexp()
    }

    fn incremental_insertion_no_penalty_impl(threshold: f64, n: usize, loop_every: usize) {
        let mut rng = StdRng::seed_from_u64(0x5EED);

        let mut truth = ManifoldW::<SE2>::identity();
        let mut truths = vec![truth];
        for _ in 1..n {
            let step = TangentW::<SE2>::na_new([
                rng.random_range(0.5..1.5),
                rng.random_range(-0.3..0.3),
                rng.random_range(-0.4..0.4),
            ])
            .eexp();
            truth *= step;
            truths.push(truth);
        }

        let graph = Rc::new(RefCell::new(Graph::default()));
        let mut solver = BayesSolver::new_with_threshold(graph.clone(), threshold);
        let info = JacobianW::<SE2>::identity();

        let mut user_vertices: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
        let mut user_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

        let gauge = LieVertex::new(truths[0], false);
        user_vertices.push((0, Box::new(gauge.clone())));
        FactorGraph::update(&mut solver, vec![(0, Box::new(gauge))], vec![]);

        let mut inc_times: Vec<f64> = Vec::new();
        let mut naive_times: Vec<f64> = Vec::new();

        for i in 1..n {
            let mut new_verts: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
            let mut new_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

            let init = truths[i] * noise_tangent(&mut rng, 0.05);
            new_verts.push((i, Box::new(LieVertex::new(init, true))));
            user_vertices.push((i, Box::new(LieVertex::new(init, true))));

            let rel = truths[i - 1].inverse() * truths[i];
            let meas = rel * noise_tangent(&mut rng, 0.02);
            let odo = Box::new(BinaryLieEdgeBetween::<SE2>::new(meas, [i - 1, i], info))
                as Box<dyn EdgeTrait>;
            new_edges.push(odo.clone_as_box_edge());
            user_edges.push(odo);

            if i % loop_every == 0 {
                let rel_l = truths[0].inverse() * truths[i];
                let meas_l = rel_l * noise_tangent(&mut rng, 0.1);
                let lc = Box::new(BinaryLieEdgeBetween::<SE2>::new(meas_l, [0, i], info))
                    as Box<dyn EdgeTrait>;
                new_edges.push(lc.clone_as_box_edge());
                user_edges.push(lc);
            }

            let t0 = Instant::now();
            FactorGraph::update(&mut solver, new_verts, new_edges);
            inc_times.push(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            let mut bg = Graph::default();
            bg.update(user_vertices.clone(), user_edges.clone());
            let gm = *bg.vertices.keys().min().unwrap();
            bg.vertices.get_mut(&gm).unwrap().optimizable(false);
            let mut sp = SparseSolver::new(&mut bg);
            let _ = <SparseSolver as SolverTraits<LM>>::solve_default(&mut sp);
            naive_times.push(t1.elapsed().as_secs_f64());
        }

        FactorGraph::update(&mut solver, vec![], vec![]);

        let g = graph.borrow();
        let mut max_err = 0.0f64;
        for (i, truth_ref) in truths.iter().enumerate().skip(1) {
            let tv = LieVertex::new(*truth_ref, false);
            max_err = max_err.max(g.vertices[&i].cmp(&tv));
        }

        let mut bg = Graph::default();
        bg.update(user_vertices.clone(), user_edges.clone());
        let gm = *bg.vertices.keys().min().unwrap();
        bg.vertices.get_mut(&gm).unwrap().optimizable(false);
        let bg_rc = Rc::new(RefCell::new(bg));
        let mut bs = BayesSolver::new(bg_rc.clone());
        let batch_res = <BayesSolver as SolverTraits<LM>>::solve(&mut bs, batch_opts());
        let inc_chi = g.get_chi2();
        let batch_err = {
            let mut m = 0.0f64;
            for (i, truth_ref) in truths.iter().enumerate().skip(1) {
                let tv = LieVertex::new(*truth_ref, false);
                m = m.max(bg_rc.borrow().vertices[&i].cmp(&tv));
            }
            m
        };
        let pose_diff = {
            let mut m = 0.0f64;
            for i in 0..n {
                m = m.max(g.vertices[&i].cmp(bg_rc.borrow().vertices[&i].as_ref()));
            }
            m
        };
        drop(g);

        let inc_mean = inc_times.iter().sum::<f64>() / inc_times.len() as f64;
        let naive_mean = naive_times.iter().sum::<f64>() / naive_times.len() as f64;
        let inc_total = inc_times.iter().sum::<f64>();
        let naive_total = naive_times.iter().sum::<f64>();
        let inc_min = inc_times.iter().cloned().fold(f64::INFINITY, f64::min);
        let inc_max = inc_times.iter().cloned().fold(0.0f64, f64::max);

        println!(
            "incremental_insertion_no_penalty: n={} inc_chi2={:.3e} batch_bayes_chi2={:.3e} pose_diff(inc-batch)={:.3e} max_err_vs_truth={:.3e} batch_err_vs_truth={:.3e}\n  inc_min={:.3e}s inc_mean={:.3e}s inc_max={:.3e}s naive_mean={:.3e}s inc_total={:.3e}s naive_total={:.3e}s ratio(inc/naive_per_step)={:.2}",
            n,
            inc_chi,
            batch_res.chi,
            pose_diff,
            max_err,
            batch_err,
            inc_min,
            inc_mean,
            inc_max,
            naive_mean,
            inc_total,
            naive_total,
            inc_mean / naive_mean
        );

        let near_exact = threshold <= 1e-6;
        let pose_tol = 1.5;
        let chi_factor = 25.0;

        assert!(
            pose_diff < pose_tol,
            "incremental estimate diverged from batch BayesSolver solve (diff={}, threshold={})",
            pose_diff,
            threshold
        );
        assert!(
            inc_chi < chi_factor * batch_res.chi.max(1e-6),
            "incremental chi2 {} far from batch BayesSolver chi2 {} (threshold={})",
            inc_chi,
            batch_res.chi,
            threshold
        );
        if !near_exact {
            assert!(
                inc_total < 30.0,
                "incremental insertion too slow (total={}s)",
                inc_total
            );
        }
    }

    #[test]
    fn incremental_insertion_no_penalty() {
        incremental_insertion_no_penalty_impl(1e-2, 10, 6);
    }

    #[test]
    fn incremental_insertion_no_penalty_exact() {
        incremental_insertion_no_penalty_impl(1e-9, 10, 6);
    }

    fn incremental_local_loop_closure_impl(threshold: f64, n: usize, k: usize) {
        let mut rng = StdRng::seed_from_u64(0x10CA);

        let mut truth = ManifoldW::<SE2>::identity();
        let mut truths = vec![truth];
        for _ in 1..n {
            let step = TangentW::<SE2>::na_new([
                rng.random_range(0.5..1.5),
                rng.random_range(-0.3..0.3),
                rng.random_range(-0.4..0.4),
            ])
            .eexp();
            truth *= step;
            truths.push(truth);
        }

        let graph = Rc::new(RefCell::new(Graph::default()));
        let mut solver = BayesSolver::new_with_threshold(graph.clone(), threshold);
        let info = JacobianW::<SE2>::identity();

        let mut user_vertices: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
        let mut user_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

        let gauge = LieVertex::new(truths[0], false);
        user_vertices.push((0, Box::new(gauge.clone())));
        FactorGraph::update(&mut solver, vec![(0, Box::new(gauge))], vec![]);

        let mut inc_times: Vec<f64> = Vec::new();
        for i in 1..n {
            let mut new_verts: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
            let mut new_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

            let init = truths[i] * noise_tangent(&mut rng, 0.05);
            new_verts.push((i, Box::new(LieVertex::new(init, true))));
            user_vertices.push((i, Box::new(LieVertex::new(init, true))));

            let rel = truths[i - 1].inverse() * truths[i];
            let meas = rel * noise_tangent(&mut rng, 0.02);
            let odo = Box::new(BinaryLieEdgeBetween::<SE2>::new(meas, [i - 1, i], info))
                as Box<dyn EdgeTrait>;
            new_edges.push(odo.clone_as_box_edge());
            user_edges.push(odo);

            if i >= k {
                let rel_l = truths[i - k].inverse() * truths[i];
                let meas_l = rel_l * noise_tangent(&mut rng, 0.05);
                let lc = Box::new(BinaryLieEdgeBetween::<SE2>::new(meas_l, [i - k, i], info))
                    as Box<dyn EdgeTrait>;
                new_edges.push(lc.clone_as_box_edge());
                user_edges.push(lc);
            }

            let t0 = Instant::now();
            FactorGraph::update(&mut solver, new_verts, new_edges);
            inc_times.push(t0.elapsed().as_secs_f64());
        }

        FactorGraph::update(&mut solver, vec![], vec![]);

        let inc_chi = inc_chi_value(&graph);

        let mut bfull_g = Graph::default();
        bfull_g.update(user_vertices.clone(), user_edges.clone());
        let gm = *bfull_g.vertices.keys().min().unwrap();
        bfull_g.vertices.get_mut(&gm).unwrap().optimizable(false);
        let mut bfull_solver = BayesSolver::new(Rc::new(RefCell::new(bfull_g)));
        let bf_res = <BayesSolver as SolverTraits<LM>>::solve(&mut bfull_solver, batch_opts());
        let bfull_chi = bf_res.chi;

        let mut bg = Graph::default();
        bg.update(user_vertices.clone(), user_edges.clone());
        let gm2 = *bg.vertices.keys().min().unwrap();
        bg.vertices.get_mut(&gm2).unwrap().optimizable(false);
        let mut sp = SparseSolver::new(&mut bg);
        let batch_chi = <SparseSolver as SolverTraits<LM>>::solve_default(&mut sp).chi;

        let pose_diff = {
            let g = graph.borrow();
            let mut m = 0.0f64;
            for i in 0..n {
                m = m.max(g.vertices[&i].cmp(bfull_solver.base.borrow().vertices[&i].as_ref()));
            }
            m
        };

        println!(
            "incremental_local_loop_closure: n={} k={} inc_chi2={:.3e} batch_chi2={:.3e} bfull_chi2={:.3e} pose_diff(inc-bfull)={:.3e}",
            n, k, inc_chi, batch_chi, bfull_chi, pose_diff
        );

        let inc_min = inc_times.iter().cloned().fold(f64::INFINITY, f64::min);
        let inc_mean = inc_times.iter().sum::<f64>() / inc_times.len() as f64;
        let inc_max = inc_times.iter().cloned().fold(0.0f64, f64::max);
        let inc_total = inc_times.iter().sum::<f64>();
        println!(
            "  inc_min={:.3e}s inc_mean={:.3e}s inc_max={:.3e}s inc_total={:.3e}s ratio(max/mean)={:.2}",
            inc_min,
            inc_mean,
            inc_max,
            inc_total,
            inc_max / inc_mean
        );

        let near_exact = threshold <= 1e-6;
        let pose_tol = 1.5;
        let chi_factor = 25.0;

        assert!(
            pose_diff < pose_tol,
            "incremental estimate diverged from batch BayesSolver solve (diff={}, threshold={})",
            pose_diff,
            threshold
        );
        assert!(
            inc_chi < chi_factor * bfull_chi.max(1e-6),
            "incremental chi2 {} far from batch BayesSolver chi2 {} (threshold={})",
            inc_chi,
            bfull_chi,
            threshold
        );
        if !near_exact {
            assert!(
                inc_max < 5.0 * inc_mean,
                "insertion time not bounded (max={} mean={})",
                inc_max,
                inc_mean
            );
            assert!(
                inc_total < 60.0,
                "incremental insertion too slow (total={})",
                inc_total
            );
        }
    }

    #[test]
    fn incremental_local_loop_closure() {
        incremental_local_loop_closure_impl(1e-2, 40, 5);
    }

    #[test]
    fn incremental_local_loop_closure_exact() {
        incremental_local_loop_closure_impl(1e-9, 40, 5);
    }
}
