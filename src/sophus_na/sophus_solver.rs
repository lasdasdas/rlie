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

use super::utils::{c3to4, smatrix_to_dmatrix};

struct BaseEdge<T> {
    data: T,
    from: usize,
    to: usize,
}

struct PointSE3Edge {
    meas: na::SMatrix<f64, 3, 1>,
}

struct Point3dVertex {
    x: na::SMatrix<f64, 3, 1>,
}

impl LieVertex for Point3dVertex {
    fn get_optim_size(&self) -> usize {
        3
    }
}

trait Adder {
    fn as_any(&self) -> &dyn Any;
}
impl<T: 'static> Adder for T {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl LieVertex for SE3 {
    fn get_optim_size(&self) -> usize {
        6
    }
}

pub trait LieEdge {
    fn get_residual(&self, in_: &Solver) -> na::DMatrix<f64>;
    fn get_jacobian(&self, s: &Solver) -> na::DMatrix<f64>;
    //fn get_vertices()-> Vec::<usize>;
    // fn update_jacobian(self: Box<Self>, in_: &mut Solver, id: usize);
}

pub trait LieVertex: Any + Adder {
    fn get_optim_size(&self) -> usize;
}

impl LieEdge for BaseEdge<PointSE3Edge> {
    fn get_residual(&self, s: &Solver) -> na::DMatrix<f64> {
        let v1 = s.vertices.get(&self.to).expect("SE3 vertex not found");
        let v2 = s.vertices.get(&self.from).expect("XYZ edge not found");

        let se3_vertex: &SE3 = v1
            .as_any()
            .downcast_ref::<SE3>()
            .expect("Failed to downcast to SE3");

        let pt_vertex: &Point3dVertex = v2
            .as_any()
            .downcast_ref::<Point3dVertex>()
            .expect("Failed to get XYZ edge");

        //TODO not correct
        let r =
            pt_vertex.x - se3_vertex.get_rotation() * self.data.meas + se3_vertex.get_translation();
        smatrix_to_dmatrix(&r)
    }

    fn get_jacobian(&self, s: &Solver) -> na::DMatrix<f64> {
        let v1 = s.vertices.get(&self.to).expect("SE3 vertex not found");
        let v2 = s.vertices.get(&self.from).expect("XYZ edge not found");

        let se3_vertex: &SE3 = v1
            .as_any()
            .downcast_ref::<SE3>()
            .expect("Failed to downcast to SE3");

        let pt_vertex: &Point3dVertex = v2
            .as_any()
            .downcast_ref::<Point3dVertex>()
            .expect("Failed to get XYZ edge");
        let ptv = pt_vertex.x;

        let r = se3_vertex.app_jacobian(c3to4(&ptv));
        smatrix_to_dmatrix(&r)
    }
}

#[derive(Default)]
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
    pub fn solve(&self) {
        let n = self.compute_size();
        //let jacobian: SparseColMat<usize, f64> = SparseColMat::<usize, f64>::new(n, n);

        //let mat = SparseColMat::try_new_from_triplets(4, 4, Vec::new());
        //let residual: SparseColMat<usize, f64> = SparseColMat::<usize, f64>::zeros(n, n);

        self.edges.iter().for_each(|(key, edge)| {
            let r = edge.get_residual(self);
            let j = edge.get_jacobian(self);
        });
    }

    pub fn compute_size(&self) {
        let mut n: usize = 0;
        for (key, edge) in self.vertices.iter() {
            //n += edge.get_optim_size();
        }
    }
}

#[cfg(test)]
mod test2 {
    use super::*;

    #[test]
    fn solversample() {
        let s = Solver::default();

        let prt_pre = SE3 {
            data: na::Vector6::new(1.0, 1.0, 0.1, 0.1, 0.1, 0.1),
        };
    }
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
            //data: n,
        };

        let prt = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.1, 0.1, 0.1),
        };
        //Should not work?
        // sol.addVertex(prt);
        // useSE3(prt);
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
            // data: n,
        };

        let prt = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.1, 0.1, 0.1),
        };
        //Should not work?
        // sol.addVertex(prt);
        // useSE3(prt);
    }
}
