#![allow(dead_code)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, non_snake_case, clippy::pedantic)]
#![allow(clippy::unnecessary_box_returns)]

use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::EdgeTrait;
use crate::solvers::solver_traits::SolverTraitsInterface;
use crate::vertices::vertex::VertexTrait;

use super::{
    graph_solver::{GraphSolver, MarginalEdge, SolverBase},
    solver_traits::{SolveResult, SolverAlgTrait, SolverTraits, StopReason},
};

pub struct BayesSolver<'a> {
    pub base: &'a mut SolverBase,
}

impl BayesSolver<'_> {
    fn get_vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
        self.base.get_vertex_mut(id)
    }

    ///Factor Graphs for Robot Perception Frank Dellaert equation 3_13-3_17
    fn perform_variable_elimination(
        &self,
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

        let h_tt = big_h.view((0, 0), (target_dim, target_dim));
        let h_ts = big_h.view((0, target_dim), (target_dim, separator_dim));
        let h_st = big_h.view((target_dim, 0), (separator_dim, target_dim));
        let h_ss = big_h.view((target_dim, target_dim), (separator_dim, separator_dim));

        let b_t = big_b.rows(0, target_dim);
        let b_s = big_b.rows(target_dim, separator_dim);

        let mut h_tt_reg = h_tt.clone_owned();
        let eps = 1e-4 * h_tt_reg.diagonal().amax().max(1.0);
        for i in 0..h_tt_reg.nrows() {
            h_tt_reg[(i, i)] += eps;
        }

        let chol = h_tt_reg.cholesky().expect("Htt must be PSD");

        let g = chol.solve(&b_t);
        let G = chol.solve(&h_ts);

        let h_marginal = h_ss.into_owned() - (h_st * G);
        let b_marginal = b_s.into_owned() - (h_st * g);

        let neighbor_ids: Vec<usize> = sorted_vars.into_iter().skip(1).collect();

        (
            MarginalEdge {
                neighbor_ids: neighbor_ids.clone(),
                h_marginal,
                b_marginal,
                jac: na::DMatrix::identity(separator_dim, separator_dim),
            },
            GaussianConditional {
                target_id: curr_id,
                neighbor_ids,
                h_jj_inv: chol.inverse(),
                h_js: h_ts.into_owned(),
                b_j: b_t.into_owned(),
            },
        )
    }

    ///Factor Graphs for Robot Perception Frank Dellaert equation 3_2
    fn eliminate_one_3_2(&mut self, curr_id: usize) -> Option<GaussianConditional> {
        let (adj_edges_ids, _adj_vertices_ids) = self.base.find_adjacent(curr_id);

        // let mut adj_vertices_ids = adj_vertices_ids;
        // adj_vertices_ids.remove(&curr_id);

        let mut factors_to_combine = Vec::new();
        for key in &adj_edges_ids {
            if let Some(f) = self.base.edges.remove(key) {
                factors_to_combine.push(f);
            }
        }

        assert!(adj_edges_ids.len() == factors_to_combine.len());

        if !factors_to_combine.is_empty() {
            let (new_factor, conditional) =
                self.perform_variable_elimination(factors_to_combine, curr_id);
            self.base.add_edge(new_factor);
            self.base.vertices.remove(&curr_id);
            return Some(conditional);
        }
        None
    }

    ///Factor Graphs for Robot Perception Frank Dellaert equation 3_1
    fn eliminate_all_3_1(&mut self) -> Vec<Option<GaussianConditional>> {
        let v_ids = self.base.compute_order();

        let mut net = Vec::<Option<GaussianConditional>>::default();

        for j in &v_ids {
            let sep = self.eliminate_one_3_2(*j);
            net.push(sep);
        }
        net
    }

    pub fn solve_bayes(&mut self) -> f64 {
        self.base.compute_all_jacobians();

        // Save original vertices and edges before elimination
        let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
        let vertices_original: HashMap<usize, Box<dyn VertexTrait>> = self
            .base
            .vertices
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        let edges_original: HashMap<usize, Box<dyn EdgeTrait>> = self
            .base
            .edges
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();

        let net = self.eliminate_all_3_1();

        // Restore vertices and edges after elimination
        self.base.vertices = vertices_original;
        self.base.edges = edges_original;

        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
        for cond in net.into_iter().rev() {
            let cond = match cond {
                Some(c) => c,
                None => continue,
            };

            let mut separator_delta = na::DVector::zeros(cond.h_js.ncols());
            let mut cursor = 0;

            for n_id in &cond.neighbor_ids {
                if let Some(d_neighbor) = deltas.get(n_id) {
                    let dim = d_neighbor.len();
                    separator_delta.rows_mut(cursor, dim).copy_from(d_neighbor);
                    cursor += dim;
                }
            }

            let rhs = &cond.b_j - (&cond.h_js * &separator_delta);
            let delta_j = cond.h_jj_inv * rhs;
            deltas.insert(cond.target_id, delta_j);
        }

        for key in &vertex_ids {
            let Some(d) = deltas.get(key) else { continue };
            if let Some(vertex) = self.base.vertices.get_mut(key) {
                vertex.delta_update(d);
            }
        }

        // Compute chi2 using the updated vertices in self.base
        let curr_chi2 = {
            let mut acc = 0.0;
            for edge in self.base.edges.values() {
                let ii = edge.get_vertices();
                let vvec: Vec<&dyn VertexTrait> = ii
                    .iter()
                    .map(|id| self.base.vertices.get(id).map(|v| v.as_ref()).unwrap())
                    .collect();
                let r = edge.get_residual(&vvec);
                let i = edge.get_info();
                acc += (r.transpose() * i * r)[(0, 0)];
            }
            acc / 2.0
        };

        println!("Bayes net GN step: chi2 = {curr_chi2}");
        curr_chi2
    }
}

impl SolverTraitsInterface for BayesSolver<'_> {
    fn get_chi2(&self) -> f64 {
        self.base.get_chi2()
    }

    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.base.add_vertex_i(i, in_)
    }

    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        self.base.add_edge_i(i, in_)
    }

    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        self.base.add_vertex(in_)
    }

    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        self.base.add_edge(in_)
    }

    fn query_vertices_static<'a>(
        vertices: &'a HashMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait> {
        SolverBase::query_vertices_static(vertices, indices)
    }

    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        self.base.query_vertices(indices)
    }

    fn get_vertex_id(&self) -> usize {
        self.base.get_vertex_id()
    }

    fn get_edge_id(&self) -> usize {
        self.base.get_edge_id()
    }

    fn update_delta(&mut self, delta: &na::DVector<f64>) {
        self.base.update_delta(delta)
    }

    fn get_residual_i(&self) -> na::DVector<f64> {
        self.base.get_residual_i()
    }

    fn get_residual(&self) -> na::DVector<f64> {
        self.base.get_residual()
    }

    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        self.base.prune_graph_less_than(max_vertex)
    }

    fn compute_all_jacobians(&mut self) {
        self.base.compute_all_jacobians()
    }

    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.base.get_edges_by_vertex(vertex_id)
    }
}

#[derive(Clone)]
pub struct GaussianConditional {
    pub target_id: usize,
    pub neighbor_ids: Vec<usize>,
    pub h_jj_inv: na::DMatrix<f64>,
    pub h_js: na::DMatrix<f64>,
    pub b_j: na::DVector<f64>,
}

pub struct BayesGN;

impl SolverAlgTrait for BayesGN {
    type Opts = ();
}

impl SolverTraits<BayesGN> for GraphSolver {
    fn solve(&mut self, _opts: ()) -> SolveResult {
        let initial_chi = self.base.get_chi2();
        let mut bayes_solver = BayesSolver {
            base: &mut self.base,
        };

        for i in 0..5 {
            let chi = bayes_solver.solve_bayes();
            if i == 0 {
                println!("chi2 = {}", chi);
            }
        }

        let final_chi = self.base.get_chi2();

        println!("BayesGN: initial={}, final={}", initial_chi, final_chi);

        SolveResult {
            chi: final_chi,
            err: 0.0, //TODO
            stop_reason: StopReason::IterReached,
        }
    }
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]
    use crate::io::parse_to_solver;
    use crate::solvers::bayes_solver::BayesSolver;
    use crate::solvers::solver_traits::SolverTraitsInterface;

    #[test]
    fn mit_bayes_1() {
        let mut s = parse_to_solver("./src/io/data/MIT.g2o".to_string()).unwrap();
        let gauge = *s.vertices.keys().max().unwrap();
        let gauge_min = *s.vertices.keys().min().unwrap();

        let v = s.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let initial_chi2 = s.get_chi2();
        println!("initial chi2 = {}", initial_chi2);

        let mut bayes_solver = BayesSolver { base: &mut s };
        for i in 0..5 {
            let chi2 = bayes_solver.solve_bayes();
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

        let mut bayes_solver = BayesSolver { base: &mut s };
        for i in 0..20 {
            let chi2 = bayes_solver.solve_bayes();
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
}
