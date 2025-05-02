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
use std::ops::Deref;

use crate::sophus_na::se3::SE3;
use std::any::Any;
use std::marker::PhantomData;

use super::utils::{c3to4, smatrix_to_dmatrix};

struct BaseEdge<T: Copy, const Rsize: usize> {
    data: T,
    from: usize,
    to: usize,
}

struct BaseVertex<T, const Rsize: usize, MarkerT> {
    data: T,
    optimizable: bool,
    _pd: std::marker::PhantomData<MarkerT>,
}

impl<T, const OptSize: usize, MarkerT> BaseVertex<T, OptSize, MarkerT> {
    fn new(data: T, optimizable: bool) -> Self {
        BaseVertex {
            data,
            optimizable,
            _pd: PhantomData, // We create PhantomData here directly
        }
    }
}

impl<T: Copy, MarkerT, const Rsize: usize> BaseVertex<T, Rsize, MarkerT> {
    fn data(&self) -> T {
        return self.data;
    }
}

#[derive(Clone, Copy)]
struct PointSE3Edge {
    meas: na::SMatrix<f64, 3, 1>,
}

struct Point3dVertexMarker;

type Point3dVertex = BaseVertex<na::SMatrix<f64, 3, 1>, 3, Point3dVertexMarker>;
type SE3Vertex = BaseVertex<SE3, 6, SE3>;

impl<T: Copy + 'static, const OptSize: usize, MarkerT: 'static> LieVertex
    for BaseVertex<T, OptSize, MarkerT>
{
    fn get_optim_size(&self) -> usize {
        OptSize
    }

    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
}

pub trait Adder {
    fn as_any(&self) -> &dyn Any;
}
impl<T: 'static> Adder for T {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub trait LieEdgeBase {
    fn from(&self) -> usize;
    fn to(&self) -> usize;
    fn residual_size(&self) -> usize;
}

impl<T: Copy, const Rsize: usize> LieEdgeBase for BaseEdge<T, Rsize> {
    fn from(&self) -> usize {
        return self.from;
    }
    fn to(&self) -> usize {
        return self.to;
    }
    fn residual_size(&self) -> usize {
        Rsize
    }
}

pub trait LieEdge: LieEdgeBase {
    fn get_residual(&self, in_: &Solver) -> na::DMatrix<f64>;
    fn get_jacobian(&self, s: &Solver) -> na::DMatrix<f64>;
}

pub trait LieVertex: Any + Adder {
    fn get_optim_size(&self) -> usize;
    fn is_optimizable(&self) -> bool;
}

impl LieEdge for BaseEdge<PointSE3Edge, 3> {
    fn get_residual(&self, s: &Solver) -> na::DMatrix<f64> {
        let v1 = s
            .vertices
            .get(&self.from)
            .expect("SE3 vertex not found")
            .as_ref();

        let v2 = s
            .vertices
            .get(&self.to)
            .expect("XYZ edge not found")
            .as_ref();

        println!("FROM:{}", self.from);
        println!("TO:{}", self.to);

        let se3_vertex: &SE3Vertex = v1
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("Failed to downcast to SE3Vertex");

        let pt_vertex: &Point3dVertex = v2
            .as_any()
            .downcast_ref::<Point3dVertex>()
            .expect("Failed to get XYZ edge");

        //TODO not correct
        let r = pt_vertex.data - se3_vertex.data.get_rotation() * self.data.meas
            + se3_vertex.data.get_translation();
        smatrix_to_dmatrix(&r)
    }

    fn get_jacobian(&self, s: &Solver) -> na::DMatrix<f64> {
        let v1 = s
            .vertices
            .get(&self.from)
            .expect("SE3 vertex not found")
            .as_ref();
        println!("FROM:{}", self.from);
        println!("TO:{}", self.to);

        let v2 = s
            .vertices
            .get(&self.to)
            .expect("XYZ edge not found")
            .as_ref();

        let se3_vertex: &SE3Vertex = v1
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("Failed to downcast to SE3");

        let pt_vertex: &Point3dVertex = v2
            .as_any()
            .downcast_ref::<Point3dVertex>()
            .expect("Failed to get XYZ edge");

        let r = se3_vertex.data.app_jacobian(c3to4(&pt_vertex.data()));
        smatrix_to_dmatrix(&r)
    }
}

#[derive(Default)]
pub struct Solver {
    edges: BTreeMap<usize, Box<dyn LieEdge>>,
    vertices: BTreeMap<usize, Box<dyn LieVertex>>,
}

impl Solver {
    pub fn addVertex<T: LieVertex + 'static>(&mut self, in_: T) -> usize {
        let newid = self.get_vertex_id();
        self.vertices.insert(newid, Box::new(in_));
        newid
    }
    pub fn addEdge<T: LieEdge + 'static>(&mut self, in_: T) -> usize {
        let newid = self.get_edge_id();
        self.edges.insert(newid, Box::new(in_));
        newid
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
            edge_acc += edge.residual_size();
            println!("edge acc{edge_acc}");
        }

        let mut gj = na::DMatrix::<f64>::zeros(edge_acc, vertex_acc);
        let mut gr = na::DMatrix::<f64>::zeros(1, edge_acc);

        for (_key, edge) in self.edges.iter() {
            let _r = edge.get_residual(self).transpose();
            let _j = edge.get_jacobian(self);

            let offset1 = vertex_map.get(&edge.from()).expect("Offset 1 not found");
            let offset2 = edge_map.get(&edge.to()).expect("Offset 2 not found");

            // gj.view_mut((*offset1, *offset2), _j.shape()).copy_from(&_j);
            println!(
                "s1 (1 , {:.4})  s2 ({:.4}, {:.4}) ",
                *offset2,
                _r.shape().0,
                _r.shape().1
            );
            println!("gr size ({:.4}, {:.4}) ", gr.shape().0, gr.shape().1);

            gr.view_mut((0, *offset2), _r.shape()).copy_from(&_r);

            println!("{gr:.1}");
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

            let be = BaseEdge::<PointSE3Edge, 3> {
                data: PointSE3Edge {
                    meas: pts.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.1),
                },
                from: 0,
                to: a1,
            };
            s.addEdge(be);

            // Point seen from edge1
            let be = BaseEdge::<PointSE3Edge, 3> {
                data: PointSE3Edge {
                    meas: pts_from_1.fixed_view::<1, 3>(i, 0).transpose()
                        + produceNoiseGen::<3, 1>(0.1),
                },
                from: 1,
                to: a1,
            };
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
