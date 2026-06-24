#![allow(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]

use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{EdgeTrait, EdgeTraitBase};
use crate::edges::marginal_edge::{GaussianConditional, MarginalEdge};
use crate::vertices::vertex::VertexTrait;

use crate::solvers::graph::Graph;
use crate::solvers::solver_traits::SolverTraitsInterface;
use crate::solvers::sparse_solver::JacobianWorkspace;

pub struct BayesSolver2<'a> {
    pub base: &'a mut Graph,
    pub bayes_tree: Option<BayesTree<'a>>,
    pub jacobian_ws: JacobianWorkspace,
}

impl<'a> BayesSolver2<'a> {
    pub fn new(base: &'a mut Graph) -> Self {
        Self {
            base,
            bayes_tree: None,
            jacobian_ws: JacobianWorkspace::default(),
        }
    }

    pub fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) {
        let tree = self.bayes_tree.get_or_insert_with(|| BayesTree::new(None));
        if tree.base.is_none() {
            tree.base = Some(unsafe { &mut *(self.base as *mut Graph) });
        }
        for (id, vertex) in &new_vertices {
            if !self.base.vertices.contains_key(id) {
                self.base.add_vertex_i(*id, vertex.clone_as_box());
            }
        }
        for factor in &new_factors {
            self.base
                .add_edge_i(self.base.get_edge_id(), factor.clone_as_box_edge());
        }
        let updated = tree.algo5_1(new_vertices, new_factors);
        self.bayes_tree = Some(updated);
        self.solve_delta();
    }

    fn eliminate_one_in(graph: &mut Graph, curr_id: usize) -> Option<GaussianConditional> {
        let (adj_edge_ids, _) = graph.find_adjacent(curr_id);
        let mut factors = Vec::new();
        for key in &adj_edge_ids {
            if let Some(f) = graph.edges.remove(key) {
                factors.push(f);
            }
        }
        if factors.is_empty() {
            return None;
        }
        let (marginal, cond) =
            BayesTree::perform_variable_elimination_impl(graph, factors, curr_id);
        if !marginal.neighbor_ids.is_empty() {
            graph.add_edge(marginal);
        }
        graph.vertices.remove(&curr_id);
        Some(cond)
    }

    fn eliminate_all_in(graph: &mut Graph) -> Vec<Option<GaussianConditional>> {
        let v_ids = graph.compute_order();
        let mut net = Vec::new();
        for j in &v_ids {
            net.push(Self::eliminate_one_in(graph, *j));
        }
        net
    }

    fn back_substitute_and_update(
        &mut self,
        net: Vec<Option<GaussianConditional>>,
        vertex_ids: &[usize],
    ) {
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
            let Some(d) = deltas.get(key) else {
                continue;
            };
            if let Some(vertex) = self.base.vertices.get_mut(key) {
                if vertex.is_optimizable() {
                    vertex.delta_update(d);
                }
            }
        }
    }

    /// Back-substitute through the current Bayes tree to compute
    /// linear deltas and update vertex estimates. Prints chi² before/after.
    pub fn solve_delta(&mut self) {
        let tree = match &self.bayes_tree {
            Some(t) => t,
            None => return,
        };

        let initial_chi = self.base.get_chi2();
        println!("solve_delta: initial chi2 = {initial_chi:.6e}");

        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();

        // Roots: cliques whose parent is 0 (the default)
        let roots: Vec<usize> = tree
            .cliques
            .iter()
            .filter(|(_, c)| c.parent == 0)
            .map(|(&id, _)| id)
            .collect();

        // Pre-order traversal (parents before children)
        let mut order = Vec::new();
        let mut stack = roots;
        while let Some(id) = stack.pop() {
            order.push(id);
            if let Some(clique) = tree.cliques.get(&id) {
                for &child in clique.children.iter().rev() {
                    stack.push(child);
                }
            }
        }

        // Back-substitute in parent-first order
        for &clique_id in &order {
            let clique = &tree.cliques[&clique_id];
            let cond = &clique.conditional;

            let mut sep_delta = na::DVector::zeros(cond.gg.ncols());
            let mut cursor = 0;
            for n_id in &cond.neighbor_ids {
                let dim = self.base.vertices[n_id].get_optim_size();
                if let Some(d) = deltas.get(n_id) {
                    sep_delta.rows_mut(cursor, dim).copy_from(d);
                }
                cursor += dim;
            }

            let delta = &cond.g - (&cond.gg * &sep_delta);
            deltas.insert(cond.target_id, delta);
        }

        // Apply deltas to the base graph
        for (var_id, delta) in &deltas {
            if let Some(vertex) = self.base.vertices.get_mut(var_id) {
                if vertex.is_optimizable() {
                    vertex.delta_update(delta);
                }
            }
        }

        let final_chi = self.base.get_chi2();
        println!("solve_delta: final chi2 = {final_chi:.6e}");
    }

    /// Run Gauss-Newton iterations, printing the chi² at each step.
    /// Returns the final chi².
    pub fn solve(&mut self, max_iter: usize, chi2_tol: f64) -> f64 {
        let initial_chi = self.base.get_chi2();
        println!("solve: initial chi2 = {initial_chi:.6e}");
        let mut prev_chi2 = initial_chi;
        for i in 0..max_iter {
            self.base.compute_all_jacobians();
            let vertex_ids: Vec<usize> = self.base.vertices.keys().copied().collect();
            let mut g = self.base.clone();
            let net = Self::eliminate_all_in(&mut g);
            self.back_substitute_and_update(net, &vertex_ids);
            let chi2 = self.base.get_chi2();
            println!("iteration {i}: chi2 = {chi2:.6e}");
            if (prev_chi2 - chi2).abs() < chi2_tol {
                println!("solve converged after {i} iterations");
                return chi2;
            }
            prev_chi2 = chi2;
        }
        let final_chi = self.base.get_chi2();
        println!("solve: final chi2 = {final_chi:.6e}");
        final_chi
    }
}

#[derive(Clone, Default)]
pub struct Clique {
    pub parent: usize,
    pub children: Vec<usize>,
    pub front: usize,          // in variable space
    pub separator: Vec<usize>, //in variable space
    pub conditional: GaussianConditional,
    pub marginal: MarginalEdge,
}

pub struct BayesTree<'a> {
    pub base: Option<&'a mut Graph>,
    pub cliques: HashMap<usize, Clique>,
    pub var_to_clique: HashMap<usize, usize>,
    pub orphans: Option<Box<BayesTree<'a>>>,
    next_id: usize,
}

#[derive(Clone)]
struct ConditionalFactor {
    cond: GaussianConditional,
    front: usize,
    separator: Vec<usize>,
    h: na::DMatrix<f64>,
    b: na::DVector<f64>,
    jac: na::DMatrix<f64>,
}

impl ConditionalFactor {
    fn new(cond: GaussianConditional, front: usize, separator: Vec<usize>) -> Self {
        let h_tt = &cond.l * cond.l.transpose();
        let n_front = cond.l.nrows();
        let n_sep = cond.gg.ncols();
        let total = n_front + n_sep;
        let mut h = na::DMatrix::zeros(total, total);
        let h_ts = &h_tt * &cond.gg;
        let h_st = h_ts.transpose();
        let h_ss = &h_st * &cond.gg;
        h.view_mut((0, 0), (n_front, n_front)).copy_from(&h_tt);
        h.view_mut((0, n_front), (n_front, n_sep)).copy_from(&h_ts);
        h.view_mut((n_front, 0), (n_sep, n_front)).copy_from(&h_st);
        h.view_mut((n_front, n_front), (n_sep, n_sep))
            .copy_from(&h_ss);
        let mut b = na::DVector::zeros(total);
        b.rows_mut(0, n_front).copy_from(&(&h_tt * &cond.g));
        b.rows_mut(n_front, n_sep).copy_from(&(&h_st * &cond.g));
        Self {
            cond,
            front,
            separator,
            h,
            b,
            jac: na::DMatrix::identity(total, total),
        }
    }
}

impl EdgeTrait for ConditionalFactor {
    fn compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) {}

    fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        na::DVector::zeros(self.cond.g.len())
    }

    fn get_b_vec(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.b.clone()
    }
}

impl EdgeTraitBase for ConditionalFactor {
    fn get_hessian(&self) -> na::DMatrix<f64> {
        self.h.clone()
    }

    fn get_vertices(&self) -> Vec<usize> {
        let mut v = vec![self.front];
        v.extend(&self.separator);
        v
    }

    fn get_vertices_size(&self) -> usize {
        1 + self.separator.len()
    }

    fn get_residual_size(&self) -> usize {
        self.cond.g.len()
    }

    fn get_info(&self) -> na::DMatrixView<'_, f64> {
        self.h.as_view()
    }

    fn get_jacobian(&self, _idx: usize) -> na::DMatrixView<'_, f64> {
        self.jac.as_view()
    }

    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        let n = self.get_residual_size();
        na::DMatrix::identity(n, n)
    }
}

impl<'a> BayesTree<'a> {
    pub fn new(base: Option<&'a mut Graph>) -> Self {
        Self {
            base,
            cliques: HashMap::new(),
            var_to_clique: HashMap::new(),
            orphans: None,
            next_id: 0,
        }
    }

    pub fn add_clique(&mut self, id: usize, mut clique: Clique) -> usize {
        self.var_to_clique.insert(clique.front, id);

        for &sep_var in &clique.separator {
            if let Some(&parent_id) = self.var_to_clique.get(&sep_var) {
                clique.parent = parent_id;
                self.cliques
                    .entry(parent_id)
                    .or_insert_with(|| {
                        let mut c = Clique::default();
                        c.front = parent_id;
                        c
                    })
                    .children
                    .push(id);
                break;
            }
        }
        self.cliques.insert(id, clique);
        id
    }
    pub fn get_next_id(&mut self) -> usize {
        self.next_id += 1;
        self.next_id
    }

    pub fn elimination_order(gr: &Graph) -> Vec<usize> {
        gr.edges.iter().map(|e| *e.0).collect()
    }

    pub fn remove_affected(&mut self) -> BayesTree<'a> {
        unimplemented!();
    }

    pub fn merge_subtree(&mut self, _subtree: Graph) -> Vec<usize> {
        unimplemented!();
        // gr.edges.iter().map(|e| *e.0).collect()
    }

    fn perform_variable_elimination_impl(
        graph: &Graph,
        mut factors: Vec<Box<dyn EdgeTrait>>,
        curr_id: usize,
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
            let dim = graph.vertices[&v_id].get_optim_size();
            offsets.insert(v_id, (total_dim, dim));
            total_dim += dim;
        }

        let target_dim = offsets[&curr_id].1;
        let separator_dim = total_dim - target_dim;
        dbg!(total_dim);

        let mut big_h = na::DMatrix::zeros(total_dim, total_dim);
        let mut big_b = na::DVector::zeros(total_dim);

        for f in &mut factors {
            let f_vars = f.get_vertices();
            let vvec = graph.query_vertices(&f_vars);
            f.compute_jacobians(&vvec);
            let f_h = f.get_hessian();
            let expected_dim: usize = f_vars
                .iter()
                .map(|v_id| graph.vertices[v_id].get_optim_size())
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

        let h_tt = big_h.view((0, 0), (target_dim, target_dim));
        let h_ts = big_h.view((0, target_dim), (target_dim, separator_dim));
        let h_st = big_h.view((target_dim, 0), (separator_dim, target_dim));
        let h_ss = big_h.view((target_dim, target_dim), (separator_dim, separator_dim));
        let b_t = big_b.rows(0, target_dim);
        let b_s = big_b.rows(target_dim, separator_dim);

        let chol = h_tt.clone_owned().cholesky().expect("H_tt not PSD");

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
    pub fn extract_subtree_down(&mut self, id: usize, bt: &mut BayesTree<'a>) {
        let (id, curr_clique) = self.cliques.remove_entry(&id).unwrap();
        let front_var = curr_clique.front;
        if let Some((var_id, clique_id)) = self.var_to_clique.remove_entry(&front_var) {
            bt.var_to_clique.insert(var_id, clique_id);
        }

        for child in &curr_clique.children {
            self.extract_subtree_down(*child, bt);
        }
        bt.cliques.insert(id, curr_clique);
    }

    pub fn upwards_pass(&mut self, id_vec: Vec<usize>) -> HashSet<usize> {
        let mut v = HashSet::<usize>::default();
        for id in id_vec {
            let mut it = id;
            v.insert(it);
            while it != 0 {
                v.insert(it);
                it = self.cliques.get(&it).unwrap().parent;
            }
        }
        v
    }

    pub fn downwards_pass(&self, hs: &HashSet<usize>) -> HashSet<usize> {
        let mut v = HashSet::<usize>::default();
        let mut to_process: Vec<usize> = hs.iter().copied().collect();

        while let Some(curr_id) = to_process.pop() {
            v.insert(curr_id);
            if let Some(clique) = self.cliques.get(&curr_id) {
                to_process.extend(clique.children.iter().copied());
            }
        }

        v
    }

    pub fn extract_orphans(
        &mut self,
        removed_set: &HashSet<usize>,
        roots: &mut Vec<usize>,
    ) -> BayesTree<'a> {
        *roots = removed_set
            .iter()
            .filter_map(|cid| self.cliques.get(cid))
            .flat_map(|clique| &clique.children)
            .copied()
            .filter(|child_id| !removed_set.contains(child_id))
            .collect();

        let mut result = BayesTree::new(None);
        for &orphan_root in roots.iter() {
            self.extract_subtree_down(orphan_root, &mut result);
        }
        result
    }

    pub fn algo5_1(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) -> BayesTree<'a> {
        // 1
        let mut seen = HashSet::new();
        let mut affected_vars: Vec<usize> = Vec::new();
        for factor in &new_factors {
            for v in factor.get_vertices() {
                if seen.insert(v) {
                    affected_vars.push(v);
                }
            }
        }
        for (v_id, _) in &new_vertices {
            if seen.insert(*v_id) {
                affected_vars.push(*v_id);
            }
        }

        // 2
        let affected_cliques: Vec<usize> = affected_vars
            .iter()
            .filter_map(|var_id| self.var_to_clique.get(var_id).copied())
            .collect();
        // Gets cliques up to the root from the affected_cliques
        let removed_set: HashSet<usize> = self.upwards_pass(affected_cliques);

        // 4 — Store orphaned sub-trees Torph of removed cliques
        let mut orphan_roots = Vec::new();
        self.orphans = Some(Box::new(
            self.extract_orphans(&removed_set, &mut orphan_roots),
        ));

        // 5 — Convert removed cliques to factor graph and add factors
        let mut sub_graph = Graph::default();

        let new_vertex_ids: HashSet<usize> = new_vertices.iter().map(|(id, _)| *id).collect();

        for &var_id in &affected_vars {
            if new_vertex_ids.contains(&var_id) {
                continue;
            }
            if let Some(ref g) = self.base {
                if let Some(vertex) = g.vertices.get(&var_id) {
                    sub_graph.add_vertex_i(var_id, vertex.clone_as_box());
                }
            }
        }

        for &cid in &removed_set {
            if let Some(clique) = self.cliques.get(&cid) {
                for &v in std::iter::once(&clique.front).chain(&clique.separator) {
                    if !sub_graph.vertices.contains_key(&v) {
                        if let Some(ref g) = self.base {
                            if let Some(vertex) = g.vertices.get(&v) {
                                sub_graph.add_vertex_i(v, vertex.clone_as_box());
                            }
                        }
                    }
                }
                let factor = ConditionalFactor::new(
                    clique.conditional.clone(),
                    clique.front,
                    clique.separator.clone(),
                );
                let id = sub_graph.get_edge_id();
                sub_graph.add_edge_i(id, Box::new(factor));
            }
        }

        for factor in new_factors {
            let id = sub_graph.get_edge_id();
            sub_graph.add_edge_i(id, factor);
        }

        for (v_id, vertex) in new_vertices {
            sub_graph.add_vertex_i(v_id, vertex);
        }

        for cid in &removed_set {
            self.cliques.remove(cid);
        }

        self.var_to_clique
            .retain(|_var_id, cl_id| !removed_set.contains(cl_id));

        // 6 — Eliminate factor graph into chordal Bayes net
        let mut chordal: Vec<Clique> = Vec::new();
        let order = sub_graph.compute_order();

        for &v_id in &order {
            let e_ids = sub_graph.get_edges_by_vertex(v_id);
            let factors: Vec<_> = e_ids
                .iter()
                .filter_map(|e| sub_graph.edges.get(e))
                .map(|e| e.clone_as_box_edge())
                .collect();

            if factors.is_empty() {
                continue;
            }

            let (marg, cond) =
                BayesTree::<'a>::perform_variable_elimination_impl(&sub_graph, factors, v_id);
            let separator = cond.neighbor_ids.clone();

            chordal.push(Clique {
                front: v_id,
                separator,
                conditional: cond,
                marginal: marg.clone(),
                ..Default::default()
            });

            for e in &e_ids {
                sub_graph.edges.remove(e);
            }
            sub_graph.add_edge_i(sub_graph.get_edge_id(), Box::new(marg));
        }

        // 7 — Create a new Bayes tree T' from chordal Bayes net
        let mut new_tree = BayesTree::new(None);
        for clique in chordal.into_iter().rev() {
            let cid = new_tree.get_next_id();
            new_tree.add_clique(cid, clique);
        }

        // 8 — Insert orphans back into new Bayes tree
        if let Some(ref mut orphans) = self.orphans {
            for &root_id in &orphan_roots {
                if let Some(parent_id) = orphans.cliques.get(&root_id).and_then(|c| {
                    c.separator
                        .iter()
                        .find_map(|s| new_tree.var_to_clique.get(s))
                        .copied()
                }) {
                    if let Some(r) = orphans.cliques.get_mut(&root_id) {
                        r.parent = parent_id;
                    }
                    new_tree
                        .cliques
                        .entry(parent_id)
                        .or_insert_with(|| Clique {
                            front: parent_id,
                            ..Default::default()
                        })
                        .children
                        .push(root_id);
                }
                orphans.extract_subtree_down(root_id, &mut new_tree);
            }
        }

        // 9 — return the updated Bayes Tree T'
        new_tree
    }
}

#[cfg(test)]
mod tests {
    use crate::edges::binary_lie_between::BinaryLieEdgeBetween;
    use crate::edges::edge::EdgeTrait;
    use crate::lie_types::lie::{JacobianW, ManifoldW, SqMatrixTrait, TangentW};
    use crate::lie_types::se2::SE2;
    use crate::solvers::bayes_solver2::BayesSolver2;
    use crate::solvers::graph::Graph;
    use crate::vertices::vertex::{LieVertex, VertexTrait};
    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn add_noise(rng: &mut StdRng) -> ManifoldW<SE2> {
        TangentW::<SE2>::na_new([
            rng.random_range(-0.01..0.01),
            rng.random_range(-0.01..0.01),
            rng.random_range(-0.01..0.01),
        ])
        .eexp()
    }

    #[test]
    fn test_incremental_update_two_phases() {
        let dt = TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
        let info = JacobianW::<SE2>::identity();
        let mut rng = StdRng::seed_from_u64(42);

        let mut graph = Graph::default();
        let p0 = ManifoldW::<SE2>::identity();
        graph.add_vertex_i(0, Box::new(LieVertex::new(p0, false)));

        let mut solver = BayesSolver2::new(&mut graph);

        //  vertices 1-5, odometry 0-1..4-5, loop 0-5
        let mut poses = vec![p0];
        let mut new_vertices: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
        let mut new_factors: Vec<Box<dyn EdgeTrait>> = Vec::new();
        for i in 1..=5 {
            let pose = *poses.last().unwrap() * dt;
            new_vertices.push((i, Box::new(LieVertex::new(pose, true))));
            poses.push(pose);
            new_factors.push(Box::new(BinaryLieEdgeBetween::<SE2>::new(
                dt * add_noise(&mut rng),
                [i - 1, i],
                info,
            )));
        }
        new_factors.push(Box::new(BinaryLieEdgeBetween::<SE2>::new(
            poses[0].inverse() * poses[5] * add_noise(&mut rng),
            [0, 5],
            info,
        )));
        solver.update(new_vertices, new_factors);
        assert!(solver.bayes_tree.is_some());
        assert!(!solver.bayes_tree.as_ref().unwrap().cliques.is_empty());

        // vertices 6-10, odometry 5-6..9-10, loop 0-10
        let mut new_vertices2: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
        let mut new_factors2: Vec<Box<dyn EdgeTrait>> = Vec::new();
        for i in 6..=10 {
            let pose = *poses.last().unwrap() * dt;
            new_vertices2.push((i, Box::new(LieVertex::new(pose, true))));
            poses.push(pose);
            new_factors2.push(Box::new(BinaryLieEdgeBetween::<SE2>::new(
                dt * add_noise(&mut rng),
                [i - 1, i],
                info,
            )));
        }
        new_factors2.push(Box::new(BinaryLieEdgeBetween::<SE2>::new(
            poses[6].inverse() * poses[10] * add_noise(&mut rng),
            [6, 10],
            info,
        )));
        solver.update(new_vertices2, new_factors2);
        assert!(!solver.bayes_tree.as_ref().unwrap().cliques.is_empty());
    }
}
