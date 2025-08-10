#![allow(dead_code)]
extern crate nalgebra;
use timed::timed;

use itertools::izip;
use nalgebra::{self as na, DMatrix};

use crate::sophus_na::{solvers::solver_base::*, utils::is_symetric_d};

pub trait SolverTraitsNa: SolverTraitsInterface {
    fn solvestep(&mut self) -> f64;
    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>);
}

pub trait SolverHessianTraitsNa: SolverTraitsInterface {
    fn solvestep(&mut self) -> f64;
    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>);
}

impl SolverTraitsNa for SolverBase {
    #[timed(duration(printer = "println!"))]
    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>) {
        panic!();
        let (edge_map, edge_acc) = self.get_edge_map();
        let (vertex_map, vertex_acc) = self.get_vertex_map();

        let mut gj = na::DMatrix::<f64>::zeros(edge_acc, vertex_acc);
        let mut gr = na::DMatrix::<f64>::zeros(edge_acc, 1);

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);

            println!(
                "For edge {}: with vertices{} {} and optim {} {}",
                _key,
                ii[0],
                ii[1],
                vvec[0].is_optimizable(),
                vvec[1].is_optimizable()
            );
            // Edge contains optimizable edges?
            if !vvec.iter().cloned().any(|x| x.is_optimizable()) {
                println!(
                    "For edge {}: skipped with vertices{} {}",
                    _key, ii[0], ii[1]
                );
                panic!();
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
                let mut v = gj.view_mut((*offset_edge, *offset_vertex), j.shape());
                v += &j;
            }

            let mut v = gr.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        println!("gj{gj:.3}");
        (gj, gr)
    }

    #[timed(duration(printer = "println!"))]
    fn solvestep(&mut self) -> f64 {
        // SVD implementation also possible:
        let (gj, gr) = <Self as SolverTraitsNa>::linearize(self);

        // println!("{gj:.4}");
        let (_vertex_map, _vertex_acc) = self.get_vertex_map();
        // Solve for delta equation
        let svd = na::linalg::SVD::new(gj.transpose() * gj.clone(), true, true);
        let m = gj.transpose() * gj.clone();
        let delta = svd
            .solve(&(-gj.transpose() * gr.clone()), 1e-5)
            .expect("SVD failed to find any valid solution");
        self.update_delta(delta.column(0).into());
        //println!("delta{delta}");
        self.get_residual().norm()

        // Solve dense matrices
        // let (gj, gr) = <Self as SolverTraitsNa>::linearize(self);
        // assert!(!gj.iter().any(|&x| x.is_nan()));
        // let qr_solve = na::linalg::QR::new(gj.transpose() * &gj);
        // let delta = qr_solve
        //     .solve(&(-&(gj.transpose() * gr)))
        //     .expect("SVD failed to find any valid solution");
        //
        // self.update_delta(delta.column(0).into());
        // self.get_residual().norm()
    }
}

impl SolverHessianTraitsNa for SolverBase {
    #[timed(duration(printer = "println!"))]
    fn linearize(&self) -> (na::DMatrix<f64>, na::DMatrix<f64>) {
        let (vertex_map, vertex_acc) = self.get_vertex_map();
        //self.print_info_extra();

        let mut gh = na::DMatrix::<f64>::zeros(vertex_acc, vertex_acc);
        let mut gr = na::DMatrix::<f64>::zeros(vertex_acc, 1);

        for (_key, edge) in self.edges.iter() {
            // println!("---------------edge: {_key}");
            // println!("---------------vertices: {_key}");
            // println!("resiudal{}", self.get_residual());
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);

            //Get jacobian data
            let residual = edge.get_residual(vvec.as_slice());
            let j_vec = edge.get_jacobians(&vvec);

            //Map to global H and R
            let info = edge.get_info();
            for i in 0..ii.len() {
                // if !vvec[i].is_optimizable() {
                //     continue;
                // }
                let r = &j_vec[i].transpose() * &info * &residual;
                let offset_i = vertex_map.get(&ii[i]).unwrap();
                let mut v = gr.view_mut((*offset_i, 0), r.shape());
                v += &r;
            }

            for i in 0..ii.len() {
                // if !vvec[i].is_optimizable() {
                //     continue;
                // }
                let j_at_i = &j_vec[i];
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                for j in 0..ii.len() {
                    if !vvec[j].is_optimizable() {
                        continue;
                    }
                    // Copy into global hessian
                    let j_at_j = &j_vec[j];
                    let h = j_at_i.transpose() * &info * j_at_j;
                    let offset_j = vertex_map.get(&ii[j]).unwrap();

                    let mut v = gh.view_mut((*offset_i, *offset_j), h.shape());
                    // let mut v = gh.view_mut((*offset_j, *offset_i), h.shape());
                    v += &h;
                    println!("key----------- {_key}");
                    println!("{i}   {j}");
                    println!("{}   {}", ii[i], ii[j]);
                    println!("{offset_i}   {offset_j}");
                    // println!("update!{gh:.4}")
                }
            }
        }

        let h = na::DMatrix::<f64>::identity(3, 3);
        let mut v = gh.view_mut((0, 0), h.shape());
        v += &h;
        // println!("{:.4}", gr.transpose());
        // self.print_info_extra();
        (gh, gr)
    }

    #[timed(duration(printer = "println!"))]
    fn solvestep(&mut self) -> f64 {
        // Solve dense matrices

        // Older hessian conversion checker, do not remove
        // let (gj, gr) = <Self as SolverTraitsNa>::linearize(self);
        // let bnormal = gj.transpose() * &gr;
        // let gjtgj = gj.transpose() * &gj;

        let (gh, gr) = <Self as SolverHessianTraitsNa>::linearize(self);

        assert!(is_symetric_d(&gh));

        // assert!((&gr - &bnormal).norm() < 0.1);
        // assert!((&gj - &gjtgj).norm() < 0.1);

        let cho = na::linalg::Cholesky::new(gh).expect("Cholesky failed to find PD matrix");
        let delta = cho.solve(&(-gr));
        self.update_delta(delta.column(0).into());

        self.get_residual().norm()
    }
}
