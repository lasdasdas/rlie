#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]

extern crate nalgebra;
use faer::mat::AsMatMut;
use timed::timed;

use faer::linalg::solvers::{SolveCore, SolveLstsq};
//use faer::sparse::linalg::solvers::Llt;
use faer::sparse::*;

//use faer::traits::pulp::bytemuck::offset_of;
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

trait SolverHessianTraitsFaer: SolverTraitsFaer {
    fn solvestep(&mut self) -> na::DVector<f64>;
    //fn linearize(&self) -> (SparseColMat<usize, f64>, SparseColMat<usize, f64>);
}

trait SolverHessianTraitsNa {
    fn solvestep(&mut self) -> na::DVector<f64>;
    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>);
}
impl SolverHessianTraitsFaer for SolverBase {
    #[timed(duration(printer = "println!"))]
    fn solvestep(&mut self) -> na::DVector<f64> {
        // Solve for delta equation
        let (_, residual_na) = <Self as SolverHessianTraitsNa>::linearize(self);
        let (jacobian, _) = <Self as SolverTraitsFaer>::linearize(self);
        let jacobian_transpose = jacobian.transpose().to_col_major().unwrap();

        let mut dm =
            faer::Mat::from_fn(residual_na.shape().0, residual_na.shape().1, move |i, j| {
                residual_na[(i, j)]
            });

        let h = &jacobian_transpose * &jacobian;
        // let mut rh = (-residual).to_dense();
        // println!("cols {}   rows   {}", rh.ncols(), rh.nrows());

        h.sp_cholesky(faer::Side::Lower)
            .unwrap()
            .solve_in_place_with_conj(faer::Conj::No, dm.as_mat_mut());

        //let dm = dm.transpose();

        println!("---cols {}   rows   {}", dm.ncols(), dm.nrows());
        let delta =
            na::DVector::<f64>::from_iterator(dm.nrows(), (0..dm.nrows()).map(|x| dm[(x, 0)]));
        //println!("{delta}");
        self.update_delta(delta);
        self.get_x()
    }
}

impl SolverTraitsFaer for SolverBase {
    fn solvestep(&mut self) -> na::DVector<f64> {
        // Solve for delta equation
        let (jacobian, residual) = <Self as SolverTraitsFaer>::linearize(self);

        let solution = jacobian.sp_qr().unwrap().solve_lstsq(-residual.to_dense());

        let delta = na::DVector::<f64>::from_iterator(
            solution.ncols(),
            (0..solution.ncols()).map(|x| solution[(x, 0)]),
        );
        self.update_delta(delta);
        self.get_x()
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

impl SolverTraitsNa for SolverBase {
    #[timed(duration(printer = "println!"))]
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

            let mut v = gr.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        (gj, gr)
    }

    #[timed(duration(printer = "println!"))]
    fn solvestep(&mut self) -> na::DVector<f64> {
        // let (gj, gr) = <Self as SolverTraitsNa>::linearize(self);
        // let (_vertex_map, _vertex_acc) = self.get_vertex_map();
        // // Solve for delta equation
        // let svd = na::linalg::SVD::new(gj.transpose() * gj.clone(), true, true);
        // let delta = svd
        //     .solve(&(-gj.transpose() * gr.clone()), 1e-5)
        //     .expect("SVD failed to find any valid solution");
        // let d2 = delta.column(0);
        // self.update_delta(d2.into());
        // self.get_x()

        // Solve dense matrices
        let (gj, gr) = <Self as SolverTraitsNa>::linearize(self);
        // Solve for delta equation
        // TODO sarah comment: No need to do the JtJ,
        // QR will solve that for us
        // let gjt = gj.transpose();
        // let svd = na::linalg::SVD::new(gj, true, true);
        // let delta = svd
        //     .solve(&(-&gr), 1e-5)
        //     .expect("SVD failed to find any valid solution");

        let svd = na::linalg::QR::new(gj.transpose() * &gj);
        let b = gj.transpose() * &gr;
        let delta = svd
            .solve(&(-&(gj.transpose() * gr)))
            .expect("SVD failed to find any valid solution");

        self.update_delta(delta.column(0).into());
        self.get_x()
    }
}

impl SolverHessianTraitsNa for SolverBase {
    #[timed(duration(printer = "println!"))]
    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>) {
        let (vertex_map, vertex_acc) = self.get_vertex_map();

        let mut gh = na::DMatrix::<f64>::zeros(vertex_acc, vertex_acc);
        let mut gr = na::DMatrix::<f64>::zeros(vertex_acc, 1);

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);

            //Get jacobian data
            let residual = edge.get_residual_i(vvec.as_slice());
            let j_vec = edge.get_jacobians(&vvec);

            //Map to global H and R
            let info = edge.get_info_sqrt();
            for i in 0..ii.len() {
                if !vvec[i].is_optimizable() {
                    continue;
                }
                let j_at_i = &j_vec[i];
                let r = j_at_i.transpose() * &info * &residual;
                let offset_i = vertex_map.get(&ii[i]).unwrap();
                let mut v = gr.view_mut((*offset_i, 0), r.shape());
                v += &r;
            }
            for i in 0..ii.len() {
                if !vvec[i].is_optimizable() {
                    continue;
                }
                let j_at_i = &j_vec[i];
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                for j in i..ii.len() {
                    if !vvec[j].is_optimizable() {
                        continue;
                    }
                    // Copy into global hessian
                    let j_at_j = &j_vec[j];
                    let h = j_at_i.transpose() * &info * j_at_j;
                    let offset_j = vertex_map.get(&ii[j]).unwrap();

                    let mut v = gh.view_mut((*offset_i, *offset_j), h.shape());
                    v += &h;

                    if offset_i == offset_j {
                        continue;
                    }

                    let mut v = gh.view_mut((*offset_j, *offset_i), h.transpose().shape());
                    v += &h.transpose();
                }
            }
        }

        (gh, gr)
    }

    #[timed(duration(printer = "println!"))]
    fn solvestep(&mut self) -> na::DVector<f64> {
        // Solve dense matrices
        let (gj, gr) = <Self as SolverTraitsNa>::linearize(self);
        let bnormal = gj.transpose() * &gr;
        let gjtgj = gj.transpose() * &gj;

        let (gj, gr) = <Self as SolverHessianTraitsNa>::linearize(self);

        assert!((&gr - &bnormal).norm() < 0.1);
        assert!((&gj - &gjtgj).norm() < 0.1);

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

        let Nofpoints = 40;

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
        solversample_na();
        solversample_h_na();
        // solversample_faer();
    }

    #[test]
    fn solversample_na() {
        let mut s = get_solver();
        for i in 0..30 {
            println!("--------------------------na{i}--------------------------");
            SolverTraitsNa::solvestep(&mut s);
        }
        let x = s.get_x();
        println!("{:.4}", s.get_x());
        println!("{:.2}    {:.2}", x.shape().0, x.shape().1);
    }
    #[test]
    fn solversample_h_na() {
        let mut s = get_solver();
        for i in 0..30 {
            println!("--------------------------nah{i}--------------------------");
            SolverHessianTraitsNa::solvestep(&mut s);
        }
        let x = s.get_x();
        println!("{:.2}", x.view((0, 0), (12, 1)));
        //println!("{:.2}", s.get_x());
        println!("{:.2}    {:.2}", x.shape().0, x.shape().1);
    }

    #[test]
    fn solversample_faer() {
        let mut s = get_solver();
        for i in 0..6 {
            println!("--------------------------fa{i}--------------------------");
            SolverHessianTraitsFaer::solvestep(&mut s);
        }
        let x = s.get_x();
        println!("{:.2}", x.view((0, 0), (12, 1)));
        //println!("{:.2}", s.get_x());
        println!("{:.2}    {:.2}", x.shape().0, x.shape().1);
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
