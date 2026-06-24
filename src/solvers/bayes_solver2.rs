#![allow(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]

use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{EdgeTrait, EdgeTraitBase};
use crate::edges::marginal_edge::{GaussianConditional, MarginalEdge};
use crate::vertices::vertex::VertexTrait;

use crate::solvers::graph::Graph;

#[derive(Clone, Default)]
pub struct Clique {
    pub parent: usize,
    pub children: Vec<usize>,
    pub front: usize,          // in variable space
    pub separator: Vec<usize>, //in variable space
    pub conditional: GaussianConditional,
    pub marginal: MarginalEdge,
}

#[derive(Clone, Default)]
pub struct BayesTree {
    pub main_graph: Graph,
    pub cliques: HashMap<usize, Clique>,
    pub var_to_clique: HashMap<usize, usize>,
    pub orphans: Box<BayesTree>,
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

impl BayesTree {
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
    pub fn new(&mut self, gr: Graph) -> BayesTree {
        let _eo = Self::elimination_order(&gr);
        // for e in gr.edges {
        //     let n_id = self.get_next_id();
        //
        //     let cl = Clique::default();
        //     cl = self.add_clique(n_id, cl);
        // }
        unimplemented!();
    }

    pub fn remove_affected(&mut self) -> BayesTree {
        unimplemented!();
    }

    pub fn merge_subtree(&mut self, _subtree: Graph) -> Vec<usize> {
        unimplemented!();
        // gr.edges.iter().map(|e| *e.0).collect()
    }

    fn perform_variable_elimination_impl(
        graph: &Graph,
        factors: Vec<Box<dyn EdgeTrait>>,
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

        let mut big_h = na::DMatrix::zeros(total_dim, total_dim);
        let mut big_b = na::DVector::zeros(total_dim);

        for f in &factors {
            let f_vars = f.get_vertices();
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

            let vvec = graph.query_vertices(&f_vars);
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
    pub fn extract_subtree_down(&mut self, id: usize, bt: &mut BayesTree) {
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
    ) -> BayesTree {
        *roots = removed_set
            .iter()
            .filter_map(|cid| self.cliques.get(cid))
            .flat_map(|clique| &clique.children)
            .copied()
            .filter(|child_id| !removed_set.contains(child_id))
            .collect();

        let mut result = BayesTree::default();
        for &orphan_root in roots.iter() {
            self.extract_subtree_down(orphan_root, &mut result);
        }
        result
    }

    pub fn algo5_1(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) -> BayesTree {
        // 1
        let mut affected_vars: Vec<usize> = Vec::new();
        for factor in &new_factors {
            affected_vars.extend(factor.get_vertices());
        }
        for (v_id, _) in &new_vertices {
            affected_vars.push(*v_id);
        }

        // 2
        let affected_cliques: Vec<usize> = affected_vars
            .iter()
            .filter_map(|var_id| self.var_to_clique.get(var_id).copied())
            .collect();
        let removed_set: HashSet<usize> = self.upwards_pass(affected_cliques);

        // 4 — Store orphaned sub-trees Torph of removed cliques
        let mut orphan_roots = Vec::new();
        self.orphans = Box::new(self.extract_orphans(&removed_set, &mut orphan_roots));

        // 5 — Convert removed cliques to factor graph and add factors
        let mut sub_graph = Graph::default();

        for &var_id in &affected_vars {
            if let Some(vertex) = self.main_graph.vertices.get(&var_id) {
                sub_graph.add_vertex_i(var_id, vertex.clone_as_box());
            }
        }

        for &cid in &removed_set {
            if let Some(clique) = self.cliques.get(&cid) {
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
                BayesTree::perform_variable_elimination_impl(&sub_graph, factors, v_id);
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
        let mut new_tree = BayesTree::default();
        for clique in chordal.into_iter().rev() {
            let cid = new_tree.get_next_id();
            new_tree.add_clique(cid, clique);
        }

        // 8 — Insert orphans back into new Bayes tree
        for &root_id in &orphan_roots {
            if let Some(parent_id) = self.orphans.cliques.get(&root_id).and_then(|c| {
                c.separator
                    .iter()
                    .find_map(|s| new_tree.var_to_clique.get(s))
                    .copied()
            }) {
                if let Some(r) = self.orphans.cliques.get_mut(&root_id) {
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
            self.orphans.extract_subtree_down(root_id, &mut new_tree);
        }

        // 9 — return the updated Bayes Tree T'
        new_tree
    }
}
