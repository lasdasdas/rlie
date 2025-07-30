#![allow(dead_code)]

extern crate nalgebra;
use faer::linalg::solvers::{Solve, SolveCore, SolveLstsq};
use faer::mat::AsMatMut;
use faer::sparse::*;
use timed::timed;

use itertools::izip;
use nalgebra as na;

use crate::sophus_na::solvers::solver_base::*;

fn print_sparse_mat(matrix: &SparseColMat<usize, f64>) {
    for t in matrix.triplet_iter() {
        println!("r:{} c:{} -> {}", t.row, t.col, t.val);
    }
}

pub fn faer_to_na(a0: &SparseColMat<usize, f64>) -> na::DMatrix<f64> {
    let a = a0.to_dense();
    let cols = a.ncols();
    let rows = a.nrows();
    na::DMatrix::from_fn(rows, cols, |r, c| a[(r, c)])
}

type TripElement = faer::sparse::Triplet<usize, usize, f64>;
trait TripletInsert {
    fn insert_matrix(&mut self, offset: (usize, usize), size: (usize, usize), m: &na::DMatrix<f64>);
    fn insert_vector(&mut self, offset: usize, size: usize, m: &na::DVector<f64>);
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
        let (jacobian, residual) = Self::linearize(self);
        let jacobian_transpose = jacobian.transpose().to_col_major().unwrap();

        let mut dm = (-&jacobian_transpose * residual).to_dense();
        let h = &jacobian_transpose * &jacobian;

        // println!("asdf");
        //
        // print_sparse_mat(&h);

        h.sp_cholesky(faer::Side::Lower)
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
    #[timed(duration(printer = "println!"))]
    fn linearize(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>) {
        let (edge_map, edge_acc) = self.get_edge_map();
        let (vertex_map, vertex_acc) = self.get_vertex_map();

        // let mut gj = na::DMatrix::<f64>::zeros(edge_acc, vertex_acc);
        // let mut gr = na::DMatrix::<f64>::zeros(edge_acc, 1);

        let mut gj_v = Vec::<TripElement>::default();
        let mut gr_v = Vec::<TripElement>::default();

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);

            // Edge contains optimizable edges?
            if !vvec.iter().cloned().any(|x| x.is_optimizable()) {
                continue;
            }

            //Get jacobian data
            let residual = edge.get_residual_i(vvec.as_slice());
            let j_vec = edge.get_jacobians(&vvec);

            //Map to global J and R
            let offset_edge = edge_map.get(_key).unwrap();

            for (i, v, j) in izip!(ii, vvec, j_vec) {
                if !v.is_optimizable() {
                    continue;
                }

                let offset_vertex = vertex_map.get(&i.clone()).unwrap();
                gj_v.insert_matrix((*offset_edge, *offset_vertex), j.shape(), &j);
            }
            gr_v.insert_vector(*offset_edge, residual.nrows(), &residual);
        }

        let gr = SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, 1, &gr_v).unwrap();
        let gj =
            SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, vertex_acc, &gj_v).unwrap();

        (gj, gr)
    }
}
