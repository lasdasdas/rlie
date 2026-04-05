#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{EdgeTrait, EdgeTraitBase};
use crate::vertices::vertex::VertexTrait;

#[derive(Clone)]
pub struct MarginalEdge {
    pub neighbor_ids: Vec<usize>,
    pub h_marginal: na::DMatrix<f64>,
    pub b_marginal: na::DVector<f64>,
    pub jac: na::DMatrix<f64>,
    pub delta: na::DVector<f64>,
}

impl EdgeTrait for MarginalEdge {
    fn compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) {}

    // fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
    //     let h_marginal = self.h_marginal.clone();
    //     let h_inv_b = h_marginal
    //         .cholesky()
    //         .expect("cholesky failed")
    //         .solve(&self.b_marginal);
    //     h_inv_b + &self.delta
    // }
    fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let mut h_marginal = self.h_marginal.clone();

        for i in 0..h_marginal.nrows() {
            h_marginal[(i, i)] += 1e-8;
        }

        let h_inv_b = h_marginal
            .cholesky()
            .expect("cholesky failed")
            .solve(&self.b_marginal);

        self.delta.clone() - h_inv_b
    }

    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> nalgebra::DVector<f64> {
        self.get_info() * self.get_residual(v)
    }

    fn get_b_vec(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.b_marginal.clone()
    }
}

impl EdgeTraitBase for MarginalEdge {
    fn get_hessian(&self) -> na::DMatrix<f64> {
        self.h_marginal.clone()
    }

    fn get_vertices(&self) -> Vec<usize> {
        self.neighbor_ids.clone()
    }

    fn get_info(&self) -> na::DMatrixView<'_, f64> {
        self.h_marginal.as_view()
    }

    fn get_jacobian(&self, _idx: usize) -> na::DMatrixView<'_, f64> {
        self.jac.as_view()
    }

    fn get_vertices_size(&self) -> usize {
        self.neighbor_ids.len()
    }

    fn get_residual_size(&self) -> usize {
        self.h_marginal.nrows()
    }

    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        let n = self.get_residual_size();
        na::DMatrix::identity(n, n)
    }
}

// #[derive(Clone)]
// pub struct GaussianConditional {
//     pub target_id: usize,
//     pub neighbor_ids: Vec<usize>,
//     pub h_jj_inv: na::DMatrix<f64>,
//     pub h_js: na::DMatrix<f64>,
//     pub b_j: na::DVector<f64>,
// }

#[derive(Clone)]
pub struct GaussianConditional {
    pub target_id: usize,
    pub neighbor_ids: Vec<usize>,
    pub g: na::DVector<f64>,
    pub gg: na::DMatrix<f64>,
}
