#![allow(dead_code)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use faer::linalg::solvers::{Solve, SolveLstsq};
use faer::mat::AsMatMut;
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use rand::Rng;
use std::rc::{Rc, Weak};
use timed::timed;

use nalgebra as na;

use crate::rsophus::solvers::solver_base::*;
use crate::rsophus::utils::SillyTimer;

use faer::sparse::SparseColMatRef;
use image::{ImageBuffer, Rgb, RgbImage};
use std::error::Error;
use std::path::Path;

use std::collections::{BTreeSet, HashMap};

pub fn print_sparse_mat(matrix: &SparseColMat<usize, f64>) {
    for t in matrix.triplet_iter() {
        println!("r:{} c:{} -> {}", t.row, t.col, t.val);
    }
}

pub trait SolverTraitsFaer: SolverTraitsInterface {
    fn solvestep(&mut self) -> f64;
    fn linearize(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>);
}

pub trait SolverHessianTraitsFaer: SolverTraitsFaer {
    fn solve(&mut self) -> f64;
}
fn generate_random_rgb() -> Rgb<u8> {
    let mut rng = rand::rng();
    let r: u8 = rng.random_range(0..=255);
    let g: u8 = rng.random_range(0..=255);
    let b: u8 = rng.random_range(0..=255);
    Rgb([r, g, b])
}
pub fn sparse_matrix_to_sparsity_map(
    matrix: SparseColMatRef<'_, usize, f64>,
    path: impl AsRef<Path>,
) -> Result<(), Box<dyn Error>> {
    let rows = matrix.nrows();
    let cols = matrix.ncols();

    let width = cols as u32;
    let height = rows as u32;

    let mut img: RgbImage = ImageBuffer::from_fn(width, height, |_, _| Rgb([255, 255, 255]));

    for trip in matrix.triplet_iter() {
        // Black pixel for non-zero entries: R=0, G=0, B=0

        let color = generate_random_rgb();
        let x = trip.col as u32;
        let y = trip.row as u32;

        if x < width && y < height {
            img.put_pixel(x, y, color);
        }
    }

    img.save(path)?;

    Ok(())
}

impl SolverBase {
    fn create_sparistymap(&self) -> SparsityMap {
        let mut bt = BTreeSet::<(usize, usize)>::new();
        let (_edge_map, _edge_acc) = self.get_edge_map();
        let (vertex_map, _vertex_acc) = self.get_vertex_map();
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();

            for i in 0..ii.len() {
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                for j in 0..ii.len() {
                    let offset_j = vertex_map.get(&ii[j]).unwrap();

                    let info = edge.get_info();
                    for ii in 0..info.nrows() {
                        for jj in 0..info.ncols() {
                            bt.insert((*offset_i + ii, *offset_j + jj));
                        }
                    }
                }
            }
        }
        SparsityMap::from_btreeset(bt, _vertex_acc, _vertex_acc)
    }

    fn linearize2(&mut self) {
        let (_edge_map, _edge_acc) = self.get_edge_map();
        let (vertex_map, vertex_acc) = self.get_vertex_map();

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            let j_vec: Vec<na::DMatrix<f64>> = edge.get_jacobians(&vvec);

            let info = edge.get_info();
            // for i in 0..ii.len() {
            //     //Map to global H and R
            //     let j_at_i = &j_vec[i];
            //     let r = j_at_i.transpose() * &info * &residual;
            //     let offset_i = vertex_map.get(&ii[i]).unwrap();
            //
            //     let mut grad_view = self.spmat.neg_grad.view_mut((*offset_i, 0), (r.nrows(), 1));
            //     grad_view -= r;
            // }

            for i in 0..ii.len() {
                // Common
                let j_at_i = &j_vec[i];
                let j_at_i_t_info = j_at_i.transpose() * &info;
                // Resudial
                let r = &j_at_i_t_info * &residual;
                let offset_i = vertex_map.get(&ii[i]).unwrap();
                let mut grad_view = self.spmat.neg_grad.view_mut((*offset_i, 0), (r.nrows(), 1));
                grad_view -= r;

                // Hessian
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                for j in i..ii.len() {
                    let j_at_j = &j_vec[j];
                    let h = &j_at_i_t_info * j_at_j;
                    // Copy into global hessian
                    let offset_j = vertex_map.get(&ii[j]).unwrap();
                    self.spmat
                        .insert_matrix((*offset_i, *offset_j), h.shape(), &h);
                }
            }
        }

        // set fixtures
        for (key, vertex) in self.vertices.iter() {
            if !vertex.is_optimizable() {
                let s = vertex.get_optim_size();
                let offset_v = *vertex_map.get(key).unwrap();
                let h = na::DMatrix::<f64>::identity(s, s);
                self.spmat
                    .insert_matrix((offset_v, offset_v), h.shape(), &h);
            }
        }
    }
}

impl SolverHessianTraitsFaer for SolverBase {
    #[timed(duration(printer = "println!"))]
    fn solve(&mut self) -> f64 {
        let max_iter = 20; // Max number of iterations
        let grad_tol = 1e-8; // Tolerance for the gradient norm
        let step_tol = 1e-8; // Tolerance for the parameter step size
        let chi2_tol = 1e-8; // Tolerance for the change in chi-squared
        let max_lambda = 1e12;

        let mut lambda = 1e-6;
        let mut curr_chi2 = self.get_chi2();

        self.spmat = SparsityMatrix::new(self.create_sparistymap());
        let spmat_ref = self
            .spmat
            .spmat_faer
            .as_ref()
            .expect("SparsityMatrix must contain a SparseColMat");

        sparse_matrix_to_sparsity_map(spmat_ref.as_ref(), "./sparsity.png")
            .expect("failed image export");
        for n in 0..max_iter {
            let mut s = SillyTimer::new("iter");
            self.spmat.reset_val();
            Self::linearize2(self);

            s.now_and_reset("linearize");

            let max_abs_gradient = self
                .spmat
                .neg_grad
                .iter()
                .map(|t| t.abs())
                .fold(0.0, f64::max);

            // Stop condition 1: Gradient is not fine enough
            if max_abs_gradient < grad_tol {
                println!("LM exit, contidtion 1");
                break;
            }

            let hessian = self.spmat.spmat_faer.as_mut().unwrap();

            for i in 0..hessian.nrows() {
                if let Some(element) = hessian.get_mut(i, i) {
                    *element += lambda;
                }
            }

            let dm_nrows = self.spmat.neg_grad.nrows();
            let dm_faer = faer::MatMut::from_column_major_slice_mut(
                self.spmat.neg_grad.as_mut_slice(),
                dm_nrows,
                1,
            );

            s.now_and_reset("lambda");
            hessian
                .sp_cholesky(faer::Side::Lower)
                .unwrap()
                // .solve_in_place_with_conj(faer::Conj::No, dm.as_mat_mut());
                .solve_in_place(dm_faer);

            s.now_and_reset("hessian solve");

            // Stop condition 2: Solution found
            if self.spmat.neg_grad.norm() < step_tol {
                println!("LM exit, contidtion 2");
                break;
            }

            let mut nm = self.clone();
            nm.update_delta(&self.spmat.neg_grad);
            let new_chi2 = nm.get_chi2();
            s.now_and_reset("system clone");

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

            s.now_and_reset("rest");
        }
        curr_chi2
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
        self.update_delta(&delta);
        self.get_residual().norm()
    }

    fn linearize(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>) {
        unimplemented!();
    }
}

#[test]
fn wiki() {
    // row - col order
    let mut hm = BTreeSet::<(usize, usize)>::new();

    hm.insert((0, 0));
    hm.insert((0, 1));

    hm.insert((1, 1));
    hm.insert((1, 3));

    hm.insert((2, 2));
    hm.insert((2, 3));
    hm.insert((2, 4));

    hm.insert((3, 5));

    let smp = SparsityMap::from_btreeset(hm, 4, 6);
}
#[test]
fn sparsity_map_basic() {
    // build triplets: (col,row)
    let mut bt = BTreeSet::new();
    bt.insert((0, 0));
    bt.insert((0, 2));
    bt.insert((1, 1));
    let spm = SparsityMap::from_btreeset(bt, 3, 3); // 3 cols, 3 rows
    assert_eq!(spm.col_index.len(), 4); // 3 + 1
    assert_eq!(spm.col_index, vec![0, 2, 3, 3]);
    assert_eq!(spm.row_index, vec![0, 2, 1]);
}
