#![allow(dead_code)]

extern crate nalgebra;
use faer::linalg::solvers::{Solve, SolveCore, SolveLstsq};
use faer::mat::AsMatMut;
use faer::sparse::*;
use timed::timed;

use itertools::izip;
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

    na::DMatrix::from_fn(rows, cols, |c, r| a[(r, c)])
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
        let new_elements = (0..size.0)
            .flat_map(|i| (0..size.1).map(move |j| (i, j)))
            .map(|(i, j)| TripElement::new(offset.0 + i, offset.1 + j, m[(i, j)]));

        for e in new_elements {
            println!("vvvv{}", e.val);
            self.entry((e.row, e.col))
                .and_modify(|v| *v += e.val)
                .or_insert(e.val);
        }
        for e in self.clone() {
            println!("sdfasdf{}", e.1);
        }
    }
    fn insert_vector(&mut self, offset: usize, size: usize, m: &na::DVector<f64>) {
        let new_elements = (0..size).map(|i| TripElement::new(offset + i, 0, m[(i, 0)]));
        for e in new_elements {
            *self.entry((e.row, e.col)).or_insert(0.0) += e.val;
        }
    }
    fn to_sparse_col_map(&self, edge_acc: usize, vertex_acc: usize) -> SparseColMat<usize, f64> {
        let mut vv = Vec::<TripElement>::default();

        for e in self.clone() {
            dbg!(e);
            //println!("sdfasdf2 {}", e);
        }

        for e in self.clone() {
            vv.push(faer::sparse::Triplet::<usize, usize, f64>::new(
                e.0.0,
                e.0.1,
                e.1.clone(),
            ));
            println!("e1clone {}", e.1);
        }
        println!("vvlen{}", vv.len());
        for m in vv.clone() {
            println!("elem{}", m.val);
        }
        let ret =
            SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, vertex_acc, &vv).unwrap();
        println!("print sparse");
        print_sparse_mat(&ret);
        ret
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
        SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, vertex_acc, &self).unwrap()
    }
}
pub trait SolverTraitsFaer: SolverTraitsInterface {
    fn solvestep(&mut self) -> f64;
    fn linearize(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>);
}

pub trait SolverHessianTraitsFaer: SolverTraitsFaer {
    fn solvestep(&mut self) -> f64;
}

impl SolverHessianTraitsFaer for SolverBase {
    #[timed(duration(printer = "println!"))]
    fn solvestep(&mut self) -> f64 {
        // Solve for delta equation
        let (hessian, residual) = Self::linearize(self);

        let mut dm = (-&residual).to_dense();

        hessian
            .sp_cholesky(faer::Side::Lower)
            .unwrap()
            .solve_in_place_with_conj(faer::Conj::No, dm.as_mat_mut());

        //.solve_in_place(dm.as_mat_mut());
        let delta =
            na::DVector::<f64>::from_iterator(dm.nrows(), (0..dm.nrows()).map(|x| dm[(x, 0)]));
        //println!("{delta}");
        self.update_delta(delta);
        self.get_residual().norm()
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
        let (edge_map, edge_acc) = self.get_edge_map();
        let (vertex_map, vertex_acc) = self.get_vertex_map();

        let mut gj_v = HashMap::<(usize, usize), f64>::new();
        let mut gr_v = HashMap::<(usize, usize), f64>::new();

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);

            //Get jacobian data
            let residual = edge.get_residual(vvec.as_slice());
            let j_vec = edge.get_jacobians(&vvec);

            //Map to global H and R
            let info = edge.get_info();
            for i in 0..ii.len() {
                if !vvec[i].is_optimizable() {
                    continue;
                }
                let r = &j_vec[i].transpose() * &info * &residual;
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                gr_v.insert_vector(*offset_i, r.nrows(), &r);
            }

            for i in 0..ii.len() {
                if !vvec[i].is_optimizable() {
                    continue;
                }
                let j_at_i = &j_vec[i];
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                for j in 0..ii.len() {
                    if !vvec[j].is_optimizable() {
                        continue;
                    }
                    // Copy into global hessian
                    let j_at_j = &j_vec[j];
                    let h = j_at_i.transpose() * &info * j_at_j;
                    let offset_j = vertex_map.get(&ii[j]).unwrap();

                    gj_v.insert_matrix((*offset_i, *offset_j), h.shape(), &h);
                }
            }
        }

        // let h = na::DMatrix::<f64>::identity(3, 3);
        // gj_v.insert_matrix((0, 0), h.shape(), &h);

        let gr = gr_v.to_sparse_col_map(vertex_acc, 1);
        let gj = gr_v.to_sparse_col_map(vertex_acc, vertex_acc);

        (gj, gr)
    }
    // for (_key, edge) in self.edges.iter() {
    //     // Indices of the vertices reported by edge
    //     let ii = (edge).get_vertices();
    //
    //     // Actual vertices
    //     let vvec = self.query_vertices(&ii);
    //
    //     // Edge contains optimizable edges?
    //     if !vvec.iter().cloned().any(|x| x.is_optimizable()) {
    //         continue;
    //     }
    //
    //     //Get jacobian data
    //     let residual = edge.get_residual_i(vvec.as_slice());
    //     let j_vec = edge.get_jacobians(&vvec);
    //
    //     //Map to global J and R
    //     let offset_edge = edge_map.get(_key).unwrap();
    //
    //     for (i, v, j) in izip!(ii, vvec, j_vec) {
    //         if !v.is_optimizable() {
    //             continue;
    //         }
    //
    //         let offset_vertex = vertex_map.get(&i.clone()).unwrap();
    //         gj_v.insert_matrix((*offset_edge, *offset_vertex), j.shape(), &j);
    //     }
    //     gr_v.insert_vector(*offset_edge, residual.nrows(), &residual);
    // }
    //
    // let gr = gr_v.to_sparse_col_map(edge_acc, 1);
    // let gj = gr_v.to_sparse_col_map(edge_acc, vertex_acc);
    //
    // (gj, gr)
}
