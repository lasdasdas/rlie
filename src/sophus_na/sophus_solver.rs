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

    pub fn query_vertices(&self, indices: &Vec<usize>) -> Vec<&Box<dyn VertexTrait>> {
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
    pub fn solve(&mut self) {
        let n = self.compute_size();
        // println!("------------");
        // println!("Optimizable size is: {}", n);
        // println!("Edges size is: {}", self.edges.len());
        // println!("Vertices size is: {}", self.vertices.len());
        // println!("------------");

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
            // println!("key {_key} edge offset ... {edge_acc}");
            edge_map.insert(*_key, edge_acc);
            edge_acc += edge.get_residual_size();
            // println!("edge acc{edge_acc}");
        }

        let mut gj = na::DMatrix::<f64>::zeros(edge_acc, vertex_acc);
        let mut gr = na::DMatrix::<f64>::zeros(1, edge_acc);

        for (_key, edge) in self.edges.iter() {
            //println!("keyis{_key}");
            let ii = (**edge).get_vertices();
            let vvec = self.query_vertices(&ii);
            let _r = edge.get_residual(&vvec).transpose();
            let _j = edge.get_jacobians(&vvec);

            //TODO change to extend to other implementations outside of binary edge
            let offset0 = vertex_map.get(&ii[0]).unwrap();
            let offset1 = vertex_map.get(&ii[1]).unwrap();

            let offset2 = edge_map.get(_key).unwrap();

            gr.view_mut((0, *offset2), _r.shape()).copy_from(&_r);

            //TODO not working
            let e = _j[0].clone();
            gj.view_mut((*offset2, *offset0), e.shape()).copy_from(&e);

            let e = _j[1].clone();
            gj.view_mut((*offset2, *offset1), e.shape()).copy_from(&e);
        }
        let svd = na::linalg::SVD::new(gj.transpose() * gj.clone(), true, true);
        let delta = svd
            .solve(&(-gj.transpose() * gr.transpose().clone()), 1e-5)
            .expect("SVD failed to find any valid solution");
        print!("delta{}", delta);

        //println!("GLOBAL RESIDUAL      {gr:.4}");
        let mut gx = na::DMatrix::<f64>::zeros(vertex_acc, 1);
        //println!("DELTA      {delta:.4}");

        for (_key, vertex) in self.vertices.iter_mut() {
            let offset = vertex_map.get(_key).unwrap();
            let vtx_size = vertex.get_optim_size();
            let curr = vertex.get() + delta.view((*offset, 0), (vtx_size, 1));
            vertex.set(&curr);
            gx.view_mut((*offset, 0), (vtx_size, 1)).copy_from(&curr);
        }
        println!("GLOBAL X     {gx:.4}");
        println!("GLOBAL R     {}", gr.norm());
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

    use faer::linalg::qr::no_pivoting::inverse;

    use crate::sophus_na::se3::{getsamplepointcloud, produceNoiseGen};

    use super::*;

    #[test]
    fn solversample() {
        let mut s = Solver::default();

        let prt_pre0 = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };
        let prt_pre_v = SE3Vertex::new(prt_pre0, true);

        let prt_pre = SE3 {
            data: na::Vector6::new(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };
        let prt_v = SE3Vertex::new(prt_pre, true);

        let prt_pre_noise = SE3 {
            data: na::Vector6::new(1.1, 0.0, 0.0, 0.0, 0.0, 0.0),
        };
        let N = 5;

        let (pts, pts_trans) = getsamplepointcloud(N, prt_pre_noise);
        //let pts_from_1 = prt_pre.inverse().apply_n(&pts);
        println!("{pts}");
        //let pts_from_1 = pts_trans.clone();

        // SE3 pose 0 (identity) and pose 1
        s.addVertex(prt_pre_v);
        s.addVertex(prt_v);

        for i in 0..N {
            // An optimizable vertex for each point

            let a1 = s.addVertex(Point3dVertex::new(
                pts.fixed_view::<1, 3>(i, 0).transpose(),
                false,
            ));
            println!("ai{a1}");
            println!("pt{}", pts.fixed_view::<1, 3>(i, 0).transpose());

            let be = EdgeSE3Point::new(
                pts.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.1),
                vec![0, a1],
            );
            s.addEdge(be);

            // Point seen from edge1
            let be2 = EdgeSE3Point::new(
                pts_trans.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.1),
                vec![1, a1],
            );
            s.addEdge(be2);
        }
        for i in 0..10 {
            println!("--------------------------{i}--------------------------");
            s.solve();
        }
        //panic!();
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
    #[test]
    fn postest() {
        let prt_pre = SE3 {
            data: na::Vector6::new(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };
        let prt_pre_v = SE3Vertex::new(prt_pre, true);

        let N = 3;

        let (pts, pts_trans) = getsamplepointcloud(N, prt_pre);

        println!("{pts}");
        println!("{pts_trans}");
    }
}
