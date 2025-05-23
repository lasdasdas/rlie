#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate code_timing_macros;
extern crate nalgebra;
use code_timing_macros::*;

use faer::linalg::solvers::SolveLstsq;
use faer::sparse::linalg::solvers::Llt;
use faer::sparse::*;

use itertools::izip;
use nalgebra as na;
use std::collections::BTreeMap;

use crate::sophus_na::edges::sophus_edge::EdgeTrait;
use crate::sophus_na::vertices::sophus_vertex::VertexTrait;

#[derive(Default, Clone)]
pub struct SolverBase {
    edges: BTreeMap<usize, Box<dyn EdgeTrait>>,
    vertices: BTreeMap<usize, Box<dyn VertexTrait>>,
}

trait SolverTraitsInterface {
    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize;
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize;
    fn get_vertex_id(&self) -> usize;
    fn get_edge_id(&self) -> usize;
    fn get_edge_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait>;
    fn get_vertex_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn update_delta(&mut self, delta: na::DVector<f64>);
    fn get_x(&self) -> na::DVector<f64>;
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

impl SolverTraitsInterface for SolverBase {
    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        let newid = self.get_vertex_id();
        self.vertices.insert(newid, Box::new(in_));
        newid
    }
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        let newid = self.get_edge_id();
        self.edges.insert(newid, Box::new(in_));
        newid
    }

    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        let q: Vec<&dyn VertexTrait> = indices
            .iter()
            .map(|x| self.vertices.get(x).unwrap().as_ref())
            .collect();

        q
    }

    fn get_vertex_id(&self) -> usize {
        let findopt = self.vertices.iter().next_back();

        match findopt {
            None => 0,
            _ => *findopt.unwrap().0 + 1,
        }
    }

    fn get_edge_id(&self) -> usize {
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
    fn update_delta(&mut self, delta: na::DVector<f64>) {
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

    fn get_x(&self) -> na::DVector<f64> {
        let (vertex_map, vertex_acc) = self.get_vertex_map();
        let mut ret = na::DVector::<f64>::zeros(vertex_acc);
        // Remap delta to vertices with
        // delta update
        for (_key, vertex) in self.vertices.iter() {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(_key).unwrap();
            let vtx_size = vertex.get_optim_size();
            ret.view_mut((*offset, 0), (vtx_size, 1))
                .copy_from(&vertex.get());
        }
        ret
    }
}

trait SolverTraitsNa {
    fn solvestep(&mut self) -> na::DVector<f64>;
    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>);
}

trait SolverTraitsFaer {
    fn solvestep(&mut self) -> na::DVector<f64>;
    fn linearize(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>);
}

trait SolverHessianTraitsFaer {
    fn solvestep(&mut self) -> na::DVector<f64>;
    fn linearize(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>);
}

trait SolverHessianTraitsNa {
    fn solvestep(&mut self) -> na::DVector<f64>;
    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>);
}

impl SolverTraitsFaer for SolverBase {
    fn solvestep(&mut self) -> na::DVector<f64> {
        // Solve for delta equation
        let (jacobian, residual) = <Self as SolverTraitsFaer>::linearize(self);
        //Just till I figure out the
        //norm in faer
        let gr = na::DVector::<f64>::from_iterator(
            residual.ncols(),
            (0..residual.ncols()).map(|x| residual[(x, 0)]),
        );

        let solution = jacobian.sp_qr().unwrap().solve_lstsq(-residual.to_dense());

        let delta = na::DVector::<f64>::from_iterator(
            solution.ncols(),
            (0..solution.ncols()).map(|x| solution[(x, 0)]),
        );
        self.update_delta(delta);
        //let x = self.get_x();
        // println!("GLOBAL R     {}", gr.norm());
        // println!("X     {:.4}", x);
        self.get_x()
    }
    #[time_function]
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

        let gr =
            SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, vertex_acc, &gr_v).unwrap();
        let gj =
            SparseColMat::<usize, f64>::try_new_from_triplets(edge_acc, vertex_acc, &gj_v).unwrap();

        (gj, gr)
    }
}

impl SolverTraitsNa for SolverBase {
    #[time_function]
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

    #[time_function]
    fn solvestep(&mut self) -> na::DVector<f64> {
        // Solve dense matrices
        let (gj, gr) = <Self as SolverTraitsNa>::linearize(self);
        let (_vertex_map, _vertex_acc) = self.get_vertex_map();
        // Solve for delta equation
        // TODO sarah comment: No need to do the JtJ,
        // QR will solve that for us
        // let gjt = gj.transpose();
        let svd = na::linalg::SVD::new(gj, true, true);
        let delta = svd
            .solve(&(-&gr), 1e-5)
            .expect("SVD failed to find any valid solution");

        self.update_delta(delta.column(0).into());
        //let x = self.get_x();
        // println!("X     {:.4}", x);
        // println!("GLOBAL R     {}", gr.norm());
        // println!("X     {:.4}", x);
        self.get_x()
    }
}

impl SolverHessianTraitsNa for SolverBase {
    #[time_function]
    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>) {
        let (edge_map, edge_acc) = self.get_edge_map();
        let (vertex_map, vertex_acc) = self.get_vertex_map();

        let mut gh = na::DMatrix::<f64>::zeros(edge_acc, edge_acc);
        let mut gr = na::DMatrix::<f64>::zeros(vertex_acc, 1);

        for (_key, edge) in self.edges.iter() {
            print!("key   {_key}         indices:");
            (edge)
                .get_vertices()
                .iter()
                .for_each(|i| print!("   {i}   "));
            println!("");
        }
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

            j_vec.iter().for_each(|x| {
                println!("{}    {}", x.shape().0, x.shape().1);
            });

            //Map to global H and R
            // TODO what do with unoptimizable here?
            let info = edge.get_info_sqrt();
            for i in 0..ii.len() {
                println!("...{i:.2 }");
                // Copy into global resiudal
                let j_at_i = &j_vec[i];

                if vvec.iter().cloned().any(|x| !x.is_optimizable()) {
                    continue;
                }
                let offset_i = vertex_map.get(&ii[i]).unwrap();
                // let offset_i = edge_map.get(_key).unwrap();
                let r = j_at_i.transpose() * &info * &residual;
                println!("{}   {}", r.shape().0, r.shape().1);
                println!("{}   {}", gr.shape().0, gr.shape().1);
                println!("...{offset_i:.2 }");
                gr.view_mut((*offset_i, 0), r.shape()).copy_from(&r);
                for j in i..ii.len() {
                    // Copy into global hessian
                    let j_at_j = &j_vec[j];
                    let h = j_at_i.transpose() * &info * j_at_j;
                    let offset_j = vertex_map.get(&ii[j]).unwrap();
                    let offset_i = vertex_map.get(&ii[j]).unwrap();
                    println!("keyyy   {_key}");
                    println!("{gh:.2}");
                    println!("hsize{}   {}", h.shape().0, h.shape().1);
                    println!("ghsize{}   {}", gh.shape().0, gh.shape().1);
                    println!("vertex acc{}   edge acc{}", vertex_acc, edge_acc);
                    println!("off off...{offset_i:.2 }          {offset_j:.2 }");
                    // assert!(gh.view_mut((*offset_i, *offset_j), h.shape()).norm() < 0.01);
                    // assert!(
                    //     gh.view_mut((*offset_j, *offset_i), h.transpose().shape())
                    //         .norm()
                    //         < 0.01
                    // );
                    // gh.view_mut((*offset_i, *offset_j), h.shape()) += h;
                    let mut v = gh.view_mut((*offset_i, *offset_j), h.shape());
                    v += &h;

                    let mut v = gh.view_mut((*offset_j, *offset_i), h.transpose().shape());
                    v += &h.transpose();
                }
            }
        }

        println!("{gh:.2 }");
        println!("{}   {}", gh.shape().0, gh.shape().1);
        println!("{gr:.2 }");
        println!("norm check {:.2 }", (gh.transpose() - &gh).norm());
        println!("{edge_acc}");
        println!("{vertex_acc}");
        println!("got here");
        (gh, gr)
    }

    #[time_function]
    fn solvestep(&mut self) -> na::DVector<f64> {
        // Solve dense matrices
        let (gj, gr) = <Self as SolverHessianTraitsNa>::linearize(self);
        println!("hessian from g2o");
        println!("{gj:.2}");
        // let cho = na::linalg::Cholesky::new(gj).expect("Cholesky one failed to find PD matrix");

        let (gj_tmp, gr_tmp) = <Self as SolverTraitsNa>::linearize(self);
        let gj = gj_tmp.transpose() * &gj_tmp;
        let gr = gj_tmp.transpose() * &gr_tmp;

        println!("hessian from manual");
        println!("{gj:.2}");

        panic!();
        // let cho =
        //     na::linalg::Cholesky::new(gj.clone()).expect("Cholesky one failed to find PD matrix");
        // println!("{gj:.1}");
        // println!("{gr:.1}");
        // println!("{}    {}", gj.shape().0, gj.shape().1);
        // let (_vertex_map, _vertex_acc) = self.get_vertex_map();
        // let (_edge_map, _edge_acc) = self.get_edge_map();
        // println!("{}    {}", _vertex_acc, _edge_acc);

        // Solve for delta equation
        // TODO sarah comment: No need to do the JtJ,
        // QR will solve that for us
        // let gjt = gj.transpose();
        let cho = na::linalg::Cholesky::new(gj).expect("Cholesky failed to find PD matrix");
        let delta = cho.solve(&(-&gr));

        self.update_delta(delta.column(0).into());
        self.get_x()
    }
}
impl SolverBase {
    pub fn compute_size(&self) -> usize {
        let mut n: usize = 0;
        for (_key, vertex) in self.vertices.iter() {
            if vertex.is_optimizable() {
                n += vertex.get_optim_size();
            }
        }
        n
    }
    pub fn print_info(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {}", n);
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        println!("------------");
    }
    fn get_hessian_map(&self) -> (BTreeMap<usize, usize>, usize) {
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
}
#[cfg(test)]
mod test2 {

    //use faer::linalg::qr::no_pivoting::inverse;
    // use crate::sophus_na::edges::pointxyz_prior::EdgePointXYZ;
    //use crate::sophus_na::edges::se3_prior::EdgeSE3;
    //use crate::sophus_na::edges::pointxyz_pointxyz::EdgePointXYZPointXYZ;
    // use crate::sophus_na::edges::se3_se3::EdgeSE3SE3;
    use crate::sophus_na::edges::se3_pointxyz::EdgeSE3Point;
    use crate::sophus_na::lie_types::se3::SE3;
    use crate::sophus_na::lie_types::se3::getsamplepointcloud;
    use crate::sophus_na::utils::produceNoiseGen;
    use crate::sophus_na::vertices::sophus_vertex::{PointXYZVertex, SE3Vertex};

    use super::*;
    fn get_solver() -> SolverBase {
        let mut s = SolverBase::default();

        let x0 = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };
        let x0_vertex = SE3Vertex::new(x0, false);

        let x1_initialguess = SE3 {
            data: na::Vector6::new(1.0, 1.1, 0.1, 1.0, 1.0, 0.2),
        };
        let x1_vertex_initialguess = SE3Vertex::new(x1_initialguess, true);

        // Dataset creation
        let x1_true = SE3 {
            data: na::Vector6::new(1.0, 1.0, 0.1, 0.1, 0.1, 0.1),
        };

        let Nofpoints = 3;

        let (pts, _pts_trans) = getsamplepointcloud(Nofpoints, x1_true, 0);

        // Optimization starts here
        // SE3 pose 0 (identity) and pose 1
        s.add_vertex(x0_vertex);
        s.add_vertex(x1_vertex_initialguess);

        for i in 0..Nofpoints {
            // An optimizable vertex for each point

            let a1 = s.add_vertex(PointXYZVertex::new(
                pts.fixed_view::<1, 3>(i, 0).transpose(),
                true,
            ));
            // s.add_edge(EdgePointXYZ::new(
            //     pts.fixed_view::<1, 3>(i, 0).transpose(),
            //     vec![a1],
            //     1.0 * na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(
            //         1.0, 1.0, 1.0,
            //     )),
            // ));

            let be = EdgeSE3Point::new(
                pts.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.02),
                vec![0, a1],
                na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(1.0, 1.0, 1.0)),
            );
            s.add_edge(be);

            // Point seen from edge1
            let be2 = EdgeSE3Point::new(
                _pts_trans.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.03),
                vec![1, a1],
                na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(1.0, 1.0, 1.0)),
            );
            s.add_edge(be2);
        }
        s
    }
    #[test]
    fn solversample_both() {
        solversample_h_na();
        // solversample_na();
        // solversample_faer();
    }

    #[test]
    fn solversample_na() {
        let mut s = get_solver();
        for i in 0..6 {
            println!("--------------------------na{i}--------------------------");
            SolverTraitsNa::solvestep(&mut s);
        }
    }
    #[test]
    fn solversample_h_na() {
        let mut s = get_solver();
        for i in 0..6 {
            println!("--------------------------na{i}--------------------------");
            SolverHessianTraitsNa::solvestep(&mut s);
        }
        println!("{:.4}", s.get_x());
    }

    #[test]
    fn solversample_faer() {
        let mut s = get_solver();
        for i in 0..6 {
            println!("--------------------------fa{i}--------------------------");
            SolverTraitsFaer::solvestep(&mut s);
        }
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
