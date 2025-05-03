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
// use faer::{Mat, Scale, mat};
use nalgebra as na;
use std::collections::BTreeMap;

use crate::sophus_na::sophus_edge::*;
use crate::sophus_na::sophus_vertex::*;

use crate::sophus_na::se3::SE3;
// use std::any::Any;
// use std::marker::PhantomData;
//
// use super::utils::{c3to4, smatrix_to_dmatrix};

#[derive(Default)]
pub struct Solver {
    edges: BTreeMap<usize, Box<dyn EdgeTrait>>,
    vertices: BTreeMap<usize, Box<dyn VertexTrait>>,
}

impl Solver {
    pub fn addVertex<T: VertexTrait>(&mut self, in_: T) -> usize {
        let newid = self.get_vertex_id();
        self.vertices.insert(newid, Box::new(in_));
        newid
    }
    pub fn addEdge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        let newid = self.get_edge_id();
        self.edges.insert(newid, Box::new(in_));
        newid
    }

    pub fn query_vertices(&self, indices: Vec<usize>) -> Vec<&Box<dyn VertexTrait>> {
        let q: Vec<&Box<dyn VertexTrait>> = indices
            .iter()
            .map(|x| self.vertices.get(x).expect("dsf"))
            .collect();

        q
    }

    pub fn get_vertex_id(&self) -> usize {
        let findopt = self.vertices.iter().next_back();

        match findopt {
            None => 0,
            _ => *findopt.unwrap().0 + 1,
        }
    }

    pub fn get_edge_id(&self) -> usize {
        let findopt = self.edges.iter().next_back();

        match findopt {
            None => 0,
            _ => *findopt.unwrap().0 + 1,
        }
    }
    pub fn solve(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {}", n);
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        println!("------------");

        //let jacobian: SparseColMat<usize, f64> = SparseColMat::<usize, f64>::new(n, n);

        //let mat = SparseColMat::try_new_from_triplets(4, 4, Vec::new());
        //let residual: SparseColMat<usize, f64> = SparseColMat::<usize, f64>::zeros(n, n);
        let tripletvec = Vec::<Triplet<f64, usize, usize>>::new();

        let mut edge_map = BTreeMap::<usize, usize>::new();
        let mut vertex_map = BTreeMap::<usize, usize>::new();

        let mut vertex_acc = 0;

        for (_key, vertex) in self.vertices.iter() {
            vertex_map.insert(*_key, vertex_acc);
            vertex_acc += vertex.get_optim_size();
        }

        let mut edge_acc = 0;
        for (_key, edge) in self.edges.iter() {
            edge_map.insert(*_key, edge_acc.clone());
            edge_acc += edge.get_residual_size();
            println!("edge acc{edge_acc}");
        }

        let mut gj = na::DMatrix::<f64>::zeros(edge_acc, vertex_acc);
        let mut gr = na::DMatrix::<f64>::zeros(1, edge_acc);

        for (_key, edge) in self.edges.iter() {

            // Deref with Box<T> - The Rust Programming Language Forum
            // let vvec = self.query_vertices(edge.expect("asdf").get_indices());
            // let _r = edge.get_residual(self).transpose();
            // let _j = edge.get_jacobians(self);

            // let offset1 = vertex_map.get(&edge.from()).expect("Offset 1 not found");
            // let offset2 = edge_map.get(&edge.to()).expect("Offset 2 not found");
            //
            // // gj.view_mut((*offset1, *offset2), _j.shape()).copy_from(&_j);
            // println!(
            //     "s1 (1 , {:.4})  s2 ({:.4}, {:.4}) ",
            //     *offset2,
            //     _r.shape().0,
            //     _r.shape().1
            // );
            // println!("gr size ({:.4}, {:.4}) ", gr.shape().0, gr.shape().1);
            //
            // gr.view_mut((0, *offset2), _r.shape()).copy_from(&_r);
            //
            // println!("{gr:.1}");
        }
    }

    pub fn compute_size(&self) -> usize {
        let mut n: usize = 0;
        for (_key, vertex) in self.vertices.iter() {
            println!(
                "key: {}, optim size {}, optimizable{}",
                _key,
                vertex.get_optim_size(),
                vertex.is_optimizable()
            );
            if vertex.is_optimizable() {
                n += vertex.get_optim_size();
            }
        }
        n
    }
}

#[cfg(test)]
mod test2 {

    use crate::sophus_na::se3::{getsamplepointcloud, produceNoiseGen};

    use super::*;

    #[test]
    fn solversample() {
        let mut s = Solver::default();

        let prt_pre0 = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };
        let prt_pre0_v = SE3Vertex::new(prt_pre0, false);

        let prt_pre = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.1, 0.1, 0.1, 0.1),
        };
        let prt_pre_v = SE3Vertex::new(prt_pre, true);

        let N = 5;

        let (pts, pts_trans) = getsamplepointcloud(N, prt_pre);
        let pts_from_1 = prt_pre0.inverse().apply_n(&pts);

        // SE3 pose 0 (identity) and pose 1
        let ii = s.addVertex(prt_pre0_v);
        println!("vertex 0 is: {ii}");
        s.addVertex(prt_pre_v);

        for i in 0..N {
            // An optimizable vertex for each point

            let a1 = s.addVertex(Point3dVertex::new(
                pts.fixed_view::<1, 3>(i, 0).transpose(),
                true,
            ));
            println!("ai{a1}");

            let be = EdgeSE3Point::new(
                pts.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.1),
                vec![0, a1],
            );
            //s.addEdge(be);

            // Point seen from edge1
            let be = EdgeSE3Point::new(
                pts_from_1.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.1),
                vec![1, a1],
            );
            //s.addEdge(be);
        }

        s.solve();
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
