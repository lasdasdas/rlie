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

use crate::sophus::sophus_base::{LieCommon, LieEdge, LieVertex};
use crate::sophus_na::se3::SE3;

struct PointSE3Edge {
    intial_meas: na::SMatrix<f64, 3, 1>,
    meas: na::SMatrix<f64, 3, 1>,
    from: usize,
    to: usize,
}

impl LieEdge for PointSE3Edge {}

struct Solver {
    data: SparseColMat<usize, f64>,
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
    pub fn solve(&mut self) {}
}

fn useSE3(a: SE3) {
    println!("{:4}", a.get_x());
}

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
        sol.addEdge(prt);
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
        sol.addEdge(prt);
        useSE3(prt);
    }
}
