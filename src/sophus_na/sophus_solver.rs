#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
use faer::sparse::*;
use faer::{Mat, Scale, mat};
use nalgebra as na;
use std::collections::BTreeMap;

use crate::sophus_na::se3::SE3;
use std::any::Any;

struct PointSE3Edge {
    intial_meas: na::SMatrix<f64, 3, 1>,
    meas: na::SMatrix<f64, 3, 1>,
    residual: na::SMatrix<f64, 3, 1>,
    from: usize,
    to: usize,
}
struct Point3dVertex {
    x: na::SMatrix<f64, 3, 1>,
}

impl LieVertex for Point3dVertex {
    fn get_optim_size(&self) -> usize {
        3
    }
}

pub trait LieEdge {
    fn update_residual(&self, in_: &Solver, id: usize);
    fn update_jacobian(&self, in_: &Solver, id: usize);
}

pub trait LieVertex: Any {
    fn get_optim_size(&self) -> usize;
}

impl LieEdge for PointSE3Edge {
    fn update_residual(&self, s: &Solver, id: usize) {
        let v1 = s.vertices.get(&id).unwrap();
        //.downcast_ref::<Point3dVertex>();
    }

    fn update_jacobian(&self, s: &Solver, id: usize) {}
}

struct Solver {
    edges: BTreeMap<usize, Box<dyn LieEdge>>,
    vertices: BTreeMap<usize, Box<dyn LieVertex>>,
}

impl Solver {
    pub fn addVertex<T: LieVertex + 'static>(&mut self, in_: T) {
        self.vertices.insert(0, Box::new(in_));
    }
    pub fn addEdge<T: LieEdge + 'static>(&mut self, in_: T) {
        self.edges.insert(0, Box::new(in_));
    }
    pub fn solve(&mut self) {
        let n = self.compute_size();
        let jacobian: SparseColMat<usize, f64> = SparseColMat::<usize, f64>::new(n, n);
        let residual: SparseColMat<usize, f64> = SparseColMat::<usize, f64>::new(n, n);

        for (key, edge) in self.edges.iter_mut() {
            edge.update_residual(&self, *key);
            edge.update_jacobian(&self, *key);
        }
    }
    pub fn compute_size(&self) {
        let mut n: usize = 0;
        for (key, edge) in self.vertices.iter() {
            n += edge.get_optim_size();
        }
    }
}

// fn useSE3(a: SE3) {
//     println!("{:4}", a.get_x());
// }

#[cfg(test)]
mod test2 {
    use super::*;

    #[test]
    fn ownershiptest() {
        let n = SparseColMat::<usize, f64>::try_new_from_triplets(
            3,
            4,
            &[
                Triplet::new(1, 0, 1.0),
                Triplet::new(0, 1, 2.0),
                Triplet::new(2, 1, 3.0),
                Triplet::new(0, 2, 4.0),
                Triplet::new(1, 2, 5.0),
                Triplet::new(2, 2, 6.0),
                Triplet::new(0, 3, 7.0),
            ],
        )
        .expect("Sparsematrix creation failed");

        let mut sol = Solver {
            edges: BTreeMap::new(),
            vertices: BTreeMap::new(),
            data: n,
        };

        let prt = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.1, 0.1, 0.1),
        };
        //Should not work?
        sol.addVertex(prt);
        useSE3(prt);
    }

    #[test]
    fn sparsetest() {
        let n = SparseColMat::<usize, f64>::try_new_from_triplets(
            3,
            4,
            &[
                Triplet::new(1, 0, 1.0),
                Triplet::new(0, 1, 2.0),
                Triplet::new(2, 1, 3.0),
                Triplet::new(0, 2, 4.0),
                Triplet::new(1, 2, 5.0),
                Triplet::new(2, 2, 6.0),
                Triplet::new(0, 3, 7.0),
            ],
        )
        .expect("Sparsematrix creation failed");

        let mut sol = Solver {
            edges: BTreeMap::new(),
            vertices: BTreeMap::new(),
            data: n,
        };

        let prt = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.1, 0.1, 0.1),
        };
        //Should not work?
        sol.addVertex(prt);
        useSE3(prt);
    }
}
