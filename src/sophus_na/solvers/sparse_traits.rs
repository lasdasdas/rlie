#![allow(dead_code)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use faer::linalg::solvers::{Solve, SolveLstsq};
use faer::mat::AsMatMut;
use faer::sparse::SparseColMat;
use timed::timed;

use nalgebra as na;

use crate::sophus_na::solvers::solver_base::*;

use std::collections::HashMap;

pub fn print_sparse_mat(matrix: &SparseColMat<usize, f64>) {
    for t in matrix.triplet_iter() {
        println!("r:{} c:{} -> {}", t.row, t.col, t.val);
    }
}

pub fn faer_to_na(a0: &SparseColMat<usize, f64>) -> na::DMatrix<f64> {
    let a = a0.to_dense();
    let cols = a.ncols();
    let rows = a.nrows();

    na::DMatrix::from_fn(rows, cols, |c, r| a[(c, r)])
}

type TripElement = faer::sparse::Triplet<usize, usize, f64>;
trait TripletInsert {
    fn insert_matrix(&mut self, offset: (usize, usize), size: (usize, usize), m: &na::DMatrix<f64>);
    fn insert_vector(&mut self, offset: usize, size: usize, m: &na::DVector<f64>);
    fn to_sparse_col_map(&self, edge_acc: usize, vertex_acc: usize) -> SparseColMat<usize, f64>;
}

impl TripletInsert for HashMap<(usize, usize), f64> {
    fn insert_matrix(
        &mut self,
        offset: (usize, usize),
        size: (usize, usize),
        m: &na::DMatrix<f64>,
    ) {
        for i in 0..size.0 {
            for j in 0..size.1 {
                // println!("{} {} {} ", i + offset.0, j + offset.1, m[(i, j)]);
                self.entry((i + offset.0, j + offset.1))
                    .and_modify(|k| *k += m[(i, j)])
                    .or_insert(m[(i, j)]);
                // println!(
                //     "Map[({}, {})] after insert: {}",
                //     i + offset.0,
                //     j + offset.1,
                //     self[&(i + offset.0, j + offset.1)]
                // );
            }
        }
    }

    fn insert_vector(&mut self, offset: usize, size: usize, m: &na::DVector<f64>) {
        for i in 0..size {
            self.entry((i + offset, 0))
                .and_modify(|k| *k += m[(i, 0)])
                .or_insert(m[(i, 0)]);
        }
    }

    fn to_sparse_col_map(&self, edge_acc: usize, vertex_acc: usize) -> SparseColMat<usize, f64> {
        let mut vv = Vec::<TripElement>::default();
        // for e in self {
        // println!("--{} {} {} ", e.0.0, e.0.1, e.1);
        // vv.push(faer::sparse::Triplet::<usize, usize, f64>::new(
        //     e.0.0, e.0.1, *e.1,
        // ));
        for (key, value) in self.iter() {
            // println!("--{} {} {}", key.0, key.1, value);
            vv.push(faer::sparse::Triplet::<usize, usize, f64>::new(
                key.0, key.1, *value,
            ));
        }
        // }

        SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, vertex_acc, &vv).unwrap()
    }
}

impl TripletInsert for Vec<TripElement> {
    fn insert_matrix(
        &mut self,
        offset: (usize, usize),
        size: (usize, usize),
        m: &na::DMatrix<f64>,
    ) {
        let new_elements = (0..size.0)
            .flat_map(|i| (0..size.1).map(move |j| (i, j)))
            .map(|(i, j)| TripElement::new(offset.0 + i, offset.1 + j, m[(i, j)]));

        self.extend(new_elements);
    }
    fn insert_vector(&mut self, offset: usize, size: usize, m: &na::DVector<f64>) {
        let new_elements = (0..size).map(|i| TripElement::new(offset + i, 0, m[(i, 0)]));
        self.extend(new_elements);
    }
    fn to_sparse_col_map(&self, edge_acc: usize, vertex_acc: usize) -> SparseColMat<usize, f64> {
        SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, vertex_acc, self).unwrap()
    }
}
pub trait SolverTraitsFaer: SolverTraitsInterface {
    fn solvestep(&mut self) -> f64;
    fn linearize(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>);
}

pub trait SolverHessianTraitsFaer: SolverTraitsFaer {
    fn solve(&mut self) -> f64;
}

impl SolverHessianTraitsFaer for SolverBase {
    #[timed(duration(printer = "println!"))]

    fn solve(&mut self) -> f64 {
        let max_iter = 200; // Max number of iterations
        let grad_tol = 1e-8; // Tolerance for the gradient norm
        let step_tol = 1e-8; // Tolerance for the parameter step size
        let chi2_tol = 1e-8; // Tolerance for the change in chi-squared
        let max_lambda = 1e12;

        let mut lambda = 1e-4;
        let mut curr_chi2 = self.get_chi2();

        for n in 0..max_iter {
            // Solve for delta equation
            let (mut hessian, gradient) = Self::linearize(self);

            let mut dm = (-&gradient).to_dense();

            let max_abs_gradient = gradient
                .triplet_iter()
                .map(|t| *t.val)
                .fold(f64::NEG_INFINITY, f64::max);

            // Stop condition 1: Gradient is not fine enough
            if max_abs_gradient < grad_tol {
                println!("LM exit, contidtion 1");
                break;
            }

            for i in 0..hessian.nrows() {
                if let Some(element) = hessian.get_mut(i, i) {
                    *element += lambda;
                }
            }

            hessian
                .sp_cholesky(faer::Side::Upper)
                .unwrap()
                // .solve_in_place_with_conj(faer::Conj::No, dm.as_mat_mut());
                .solve_in_place(dm.as_mat_mut());

            let delta =
                na::DVector::<f64>::from_iterator(dm.nrows(), (0..dm.nrows()).map(|x| dm[(x, 0)]));

            // Stop condition 2: Solution found
            if delta.norm() < step_tol {
                println!("LM exit, contidtion 2");
                break;
            }

            let mut nm = self.clone();
            nm.update_delta(delta);
            let new_chi2 = nm.get_chi2();

            if new_chi2 < curr_chi2 {
                *self = nm;
                lambda /= 10.0;

                // Stop condition 3: No progress made on optimization
                if curr_chi2 - new_chi2 < chi2_tol {
                    curr_chi2 = new_chi2;
                    println!("LM exit, contidtion 3");
                    break;
                }
                curr_chi2 = new_chi2;
                println!("{n} , {curr_chi2} , {lambda}");
            } else {
                lambda *= 10.0;
                // Stop condition 4: Lambda is to high for results
                if lambda > max_lambda {
                    println!("LM exit, contidtion 4");
                    break;
                }
            }
        }
        curr_chi2
    }
}

fn hub(e: f64, v: f64) -> f64 {
    if e < v {
        0.5 * v * v
    } else {
        v * (e.abs() - 0.5 * v)
    }
}

impl SolverTraitsFaer for SolverBase {
    fn solvestep(&mut self) -> f64 {
        // Solve for delta equation
        let (jacobian, residual) = Self::linearize(self);

        let solution = jacobian.sp_qr().unwrap().solve_lstsq(-residual.to_dense());

        let delta = na::DVector::<f64>::from_iterator(
            solution.ncols(),
            (0..solution.ncols()).map(|x| solution[(x, 0)]),
        );
        self.update_delta(delta);
        self.get_residual().norm()
    }

    fn linearize(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>) {
        let (_edge_map, _edge_acc) = self.get_edge_map();
        let (vertex_map, vertex_acc) = self.get_vertex_map();

        let mut gj_v = HashMap::<(usize, usize), f64>::new();
        let mut gg_v = HashMap::<(usize, usize), f64>::new();

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            let j_vec: Vec<na::DMatrix<f64>> = edge.get_jacobians(&vvec);

            //Map to global H and R
            let info = edge.get_info();
            for i in 0..ii.len() {
                let j_at_i = &j_vec[i];
                let r = j_at_i.transpose() * &info * &residual;
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                gg_v.insert_vector(*offset_i, r.nrows(), &r);
            }

            for i in 0..ii.len() {
                let j_at_i = &j_vec[i];
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                for j in 0..ii.len() {
                    // Copy into global hessian
                    let j_at_j = &j_vec[j];
                    let h = j_at_i.transpose() * &info * j_at_j;
                    let offset_j = vertex_map.get(&ii[j]).unwrap();

                    gj_v.insert_matrix((*offset_i, *offset_j), h.shape(), &h);
                }
            }
        }

        // set fixtures
        for (key, vertex) in self.vertices.iter() {
            if !vertex.is_optimizable() {
                let s = vertex.get_optim_size();
                let offset_v = *vertex_map.get(key).unwrap();
                let h = na::DMatrix::<f64>::identity(s, s);
                gj_v.insert_matrix((offset_v, offset_v), h.shape(), &h);
            }
        }

        let gg = gg_v.to_sparse_col_map(vertex_acc, 1);
        let gj = gj_v.to_sparse_col_map(vertex_acc, vertex_acc);

        (gj, gg)
    }
}
