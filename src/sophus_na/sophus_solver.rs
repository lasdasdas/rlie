#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
use faer::linalg::solvers::{SolveCore, SolveLstsq};
use faer::sparse::linalg::solvers::*;
use faer::sparse::*;

use faer::mat::AsMatRef;
use faer::{Mat, Scale, mat};
use itertools::izip;
use nalgebra as na;
use std::collections::BTreeMap;

use crate::sophus_na::edges::sophus_edge::EdgeTrait;
use crate::sophus_na::vertices::sophus_vertex::VertexTrait;

#[derive(Default)]
pub struct Solver {
    edges: BTreeMap<usize, Box<dyn EdgeTrait>>,
    vertices: BTreeMap<usize, Box<dyn VertexTrait>>,
}

trait SolverTraits {}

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

impl Solver {
    pub fn addVertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        let newid = self.get_vertex_id();
        //print!("I AM INSERTING THIS, {in_}");
        self.vertices.insert(newid, Box::new(in_));
        newid
    }
    pub fn addEdge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        let newid = self.get_edge_id();
        self.edges.insert(newid, Box::new(in_));
        newid
    }

    // TODO listen to clippy if possible on the
    // return type pts_arg
    pub fn query_vertices(&self, indices: &Vec<usize>) -> Vec<&dyn VertexTrait> {
        let q: Vec<&dyn VertexTrait> = indices
            .iter()
            .map(|x| self.vertices.get(x).expect("dsf").as_ref())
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

    fn get_edge_map(&self) -> (BTreeMap<usize, usize>, usize) {
        let mut edge_map = BTreeMap::<usize, usize>::new();
        let mut edge_acc = 0;
        // TODO, skip non optimizable?
        for (_key, edge) in self.edges.iter() {
            edge_map.insert(*_key, edge_acc);
            edge_acc += edge.get_residual_size();
        }
        (edge_map, edge_acc)
    }

    fn get_vertex_map(&self) -> (BTreeMap<usize, usize>, usize) {
        let mut vertex_map = BTreeMap::<usize, usize>::new();
        let mut vertex_acc = 0;
        for (_key, vertex) in self.vertices.iter() {
            if !vertex.is_optimizable() {
                continue;
            }
            vertex_map.insert(*_key, vertex_acc);
            vertex_acc += vertex.get_optim_size();
        }
        (vertex_map, vertex_acc)
    }

    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>) {
        let (edge_map, edge_acc) = self.get_edge_map();
        let (vertex_map, vertex_acc) = self.get_vertex_map();

        let mut gj = na::DMatrix::<f64>::zeros(edge_acc, vertex_acc);
        let mut gr = na::DMatrix::<f64>::zeros(edge_acc, 1);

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
                gj.view_mut((*offset_edge, *offset_vertex), j.shape())
                    .copy_from(&j);
            }

            gr.view_mut((*offset_edge, 0), residual.shape())
                .copy_from(&residual);
        }
        (gj, gr)
    }

    pub fn linearize_faer(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>) {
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

        let gr =
            SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, vertex_acc, &gr_v).unwrap();
        let gj =
            SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, vertex_acc, &gj_v).unwrap();

        (gj, gr)
    }

    pub fn print_info(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {}", n);
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        println!("------------");
    }

    pub fn update_delta(&mut self, delta: na::DVector<f64>) {
        let (vertex_map, _vertex_acc) = self.get_vertex_map();

        // Remap delta to vertices with
        // delta update
        for (_key, vertex) in self.vertices.iter_mut() {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(_key).unwrap();
            let vtx_size = vertex.get_optim_size();
            let mut curr: na::DVector<f64> = vertex.get();
            curr.copy_from(&delta.view((*offset, 0), (vtx_size, 1)));

            vertex.delta_update(&curr);
        }
    }

    pub fn solve_faer(&mut self) {
        // Solve for delta equation
        let (jacobian, residual) = self.linearize_faer();
        //Just till I figure out the
        //norm in faer
        let gr = na::DVector::<f64>::from_iterator(
            residual.ncols(),
            (0..residual.ncols()).map(|x| residual[(x, 0)]),
        );

        // Probably not correct either
        // TODO sarah comment: No need to do the JtJ,
        // QR will solve that for us
        let jacobian_transpose = jacobian.transpose().to_col_major().unwrap();
        let A = &jacobian_transpose * &jacobian;
        let b = -&jacobian_transpose * &residual;
        let solution = A.sp_qr().unwrap().solve_lstsq(b.to_dense());

        let delta = na::DVector::<f64>::from_iterator(
            solution.ncols(),
            (0..solution.ncols()).map(|x| solution[(x, 0)]),
        );
        self.update_delta(delta);
        println!("GLOBAL R     {}", gr.norm());
    }

    pub fn solve(&mut self) {
        // Solve dense matrices
        let (gj, gr) = self.linearize();
        let (_vertex_map, _vertex_acc) = self.get_vertex_map();
        // Solve for delta equation
        // TODO sarah comment: No need to do the JtJ,
        // QR will solve that for us
        let gjt = gj.transpose();
        let svd = na::linalg::SVD::new(&gjt * &gj, true, true);
        let delta = svd
            .solve(&(-gjt * &gr), 1e-5)
            .expect("SVD failed to find any valid solution");

        self.update_delta(delta.column(0).into());
        println!("GLOBAL R     {}", gr.norm());
    }

    pub fn compute_size(&self) -> usize {
        let mut n: usize = 0;
        for (_key, vertex) in self.vertices.iter() {
            if vertex.is_optimizable() {
                n += vertex.get_optim_size();
            }
        }
        n
    }
}

#[cfg(test)]
mod test2 {

    //use faer::linalg::qr::no_pivoting::inverse;

    use crate::sophus_na::edges::pointxyz_prior::EdgePointXYZ;
    //use crate::sophus_na::edges::pointxyz_pointxyz::EdgePointXYZPointXYZ;
    use crate::sophus_na::edges::se3_pointxyz::EdgeSE3Point;
    use crate::sophus_na::edges::se3_prior::EdgeSE3;
    use crate::sophus_na::edges::se3_se3::EdgeSE3SE3;
    use crate::sophus_na::lie_types::se3::SE3;
    use crate::sophus_na::lie_types::se3::getsamplepointcloud;
    use crate::sophus_na::utils::produceNoiseGen;
    use crate::sophus_na::vertices::sophus_vertex::{PointXYZVertex, SE3Vertex};

    use super::*;
    fn getsolver() -> Solver {
        let mut s = Solver::default();

        let prt_pre0 = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };
        let prt_pre_v = SE3Vertex::new(prt_pre0, false);

        let prt_pre = SE3 {
            data: na::Vector6::new(1.0, 1.1, 0.1, 1.0, 1.0, 0.2),
        };
        let prt_v = SE3Vertex::new(prt_pre, true);

        let prt_pre_noise = SE3 {
            data: na::Vector6::new(1.0, 1.0, 0.1, 0.1, 0.1, 0.1),
        };
        let N = 12;

        let (pts, _pts_trans) = getsamplepointcloud(N, prt_pre_noise, 0);

        // SE3 pose 0 (identity) and pose 1
        s.addVertex(prt_pre_v);
        s.addVertex(prt_v);

        for i in 0..N {
            // An optimizable vertex for each point

            let a1 = s.addVertex(PointXYZVertex::new(
                pts.fixed_view::<1, 3>(i, 0).transpose(),
                true,
            ));
            s.addEdge(EdgePointXYZ::new(
                pts.fixed_view::<1, 3>(i, 0).transpose(),
                vec![a1],
                1.0 * na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(
                    1.0, 1.0, 1.0,
                )),
            ));

            let be = EdgeSE3Point::new(
                pts.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.02),
                vec![0, a1],
                1.0 * na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(
                    1.0, 1.0, 1.0,
                )),
            );
            s.addEdge(be);

            // Point seen from edge1
            let be2 = EdgeSE3Point::new(
                _pts_trans.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.03),
                vec![1, a1],
                na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(1.0, 1.0, 1.0)),
            );
            s.addEdge(be2);
        }
        s
    }
    #[test]
    fn solversample_na() {
        let mut s = getsolver();
        for i in 0..30 {
            println!("--------------------------{i}--------------------------");
            s.solve();
        }
    }

    #[test]
    fn solversample_faer() {
        let mut s = getsolver();
        for i in 0..30 {
            println!("--------------------------{i}--------------------------");
            s.solve();
        }
    }

    #[test]
    fn ownershiptest() {
        // let n = SparseColMat::<usize, f64>::try_new_from_triplets(
        //     3,
        //     4,
        //     &[
        //         Triplet::new(1, 0, 1.0),
        //         Triplet::new(0, 1, 2.0),
        //         Triplet::new(2, 1, 3.0),
        //         Triplet::new(0, 2, 4.0),
        //         Triplet::new(1, 2, 5.0),
        //         Triplet::new(2, 2, 6.0),
        //         Triplet::new(0, 3, 7.0),
        //     ],
        // )
        // .expect("Sparsematrix creation failed");
        //
        // let mut sol = Solver {
        //     edges: BTreeMap::new(),
        //     vertices: BTreeMap::new(),
        //     //data: n,
        // };
        //
        // let prt = SE3 {
        //     data: na::Vector6::new(0.0, 0.0, 0.0, 0.1, 0.1, 0.1),
        // };
        //Should not work?
        // sol.addVertex(prt);
        // useSE3(prt);
    }

    #[test]
    fn sparsetest() {
        // let n = SparseColMat::<usize, f64>::try_new_from_triplets(
        //     3,
        //     4,
        //     &[
        //         Triplet::new(1, 0, 1.0),
        //         Triplet::new(0, 1, 2.0),
        //         Triplet::new(2, 1, 3.0),
        //         Triplet::new(0, 2, 4.0),
        //         Triplet::new(1, 2, 5.0),
        //         Triplet::new(2, 2, 6.0),
        //         Triplet::new(0, 3, 7.0),
        //     ],
        // )
        // .expect("Sparsematrix creation failed");
        //
        // let mut sol = Solver {
        //     edges: BTreeMap::new(),
        //     vertices: BTreeMap::new(),
        //     // data: n,
        // };
        //
        // let prt = SE3 {
        //     data: na::Vector6::new(0.0, 0.0, 0.0, 0.1, 0.1, 0.1),
        // };
        //Should not work?
        // sol.addVertex(prt);
        // useSE3(prt);
    }
    #[test]
    fn postest() {
        let prt_pre = SE3 {
            data: na::Vector6::new(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };

        let N = 3;

        let (pts, pts_trans) = getsamplepointcloud(N, prt_pre, 1);

        println!("{pts}");
        println!("{pts_trans}");
    }
}
