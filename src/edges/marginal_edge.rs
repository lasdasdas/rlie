#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use nalgebra as na;
use std::collections::HashMap;

use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
use crate::lie_types::matrix::DMatrixViewF64Dyn;
use crate::vertices::vertex::VertexTrait;

/// Bayes-tree separator factor: the elimination result `H_marginal * dx =
/// b_marginal`, stored as-is.
///
/// Linear in the separator, so it has no measurement (zero residual, identity
/// information); the cost of the factors it absorbed is carried by `absorbed`
/// and evaluated at the current vertex states.
#[derive(Clone)]
pub struct MarginalEdge {
    pub neighbor_ids: Vec<usize>,
    pub h_marginal: na::DMatrix<f64>,
    pub b_marginal: na::DVector<f64>,
    /// Separator-space parameterization: identity over the separator.
    pub jac: na::DMatrix<f64>,
    /// Ids of the factors absorbed by this separator; the graph still holds
    /// the live entries for them, so the objective must not double count.
    pub absorbed: Vec<usize>,
}

impl Default for MarginalEdge {
    fn default() -> Self {
        Self {
            neighbor_ids: Vec::new(),
            h_marginal: na::DMatrix::zeros(0, 0),
            b_marginal: na::DVector::zeros(0),
            jac: na::DMatrix::identity(0, 0),
            absorbed: Vec::new(),
        }
    }
}

impl MarginalEdge {
    /// Builds a separator factor from the eliminated block and its rhs.
    #[must_use]
    pub fn new(
        neighbor_ids: Vec<usize>,
        h_marginal: na::DMatrix<f64>,
        b_marginal: na::DVector<f64>,
    ) -> Self {
        let separator_dim = h_marginal.nrows();
        Self {
            neighbor_ids,
            h_marginal,
            b_marginal,
            jac: na::DMatrix::identity(separator_dim, separator_dim),
            absorbed: Vec::new(),
        }
    }

    /// Builds a separator factor that absorbed the given factors, keeping them
    /// reachable so their chi2 can be evaluated at the current vertex states.
    #[must_use]
    pub fn with_absorbed(
        neighbor_ids: Vec<usize>,
        h_marginal: na::DMatrix<f64>,
        b_marginal: na::DVector<f64>,
        absorbed: Vec<usize>,
    ) -> Self {
        let separator_dim = h_marginal.nrows();
        Self {
            neighbor_ids,
            h_marginal,
            b_marginal,
            jac: na::DMatrix::identity(separator_dim, separator_dim),
            absorbed,
        }
    }
}

impl EdgeEvaluateTrait for MarginalEdge {
    fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        na::DVector::zeros(self.get_residual_size())
    }

    fn get_linear_term(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.b_marginal.clone()
    }
}

impl ComputeJacobianTrait for MarginalEdge {
    fn compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) {}
}

impl EdgeTraitBase for MarginalEdge {
    fn get_hessian(&self) -> na::DMatrix<f64> {
        self.h_marginal.clone()
    }

    fn get_vertices(&self) -> Vec<usize> {
        self.neighbor_ids.clone()
    }

    /// Identity: the information lives in `h_marginal`.
    fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
        self.jac.as_view()
    }

    /// Always the whole separator identity, not a per-vertex block.
    fn get_jacobian(&self, _idx: usize) -> DMatrixViewF64Dyn<'_> {
        self.jac.as_view()
    }

    fn get_vertices_size(&self) -> usize {
        self.neighbor_ids.len()
    }

    fn get_residual_size(&self) -> usize {
        self.h_marginal.nrows()
    }

    fn is_linearized(&self) -> bool {
        true
    }
}

/// Conditional of one eliminated variable: `dx = g - gg * dx_separator`,
/// with `l` the Cholesky factor of the target block (`l * l^T = H_tt`).
#[derive(Clone, Default)]
pub struct GaussianConditional {
    pub target_id: usize,
    pub neighbor_ids: Vec<usize>,
    pub g: na::DVector<f64>,
    pub gg: na::DMatrix<f64>,
    pub l: na::DMatrix<f64>,
}

impl GaussianConditional {
    /// Increment of the target variable; separator vertices missing from
    /// `deltas` count as zero.
    #[must_use]
    pub fn delta(
        &self,
        neighbor_dims: &HashMap<usize, usize>,
        deltas: &HashMap<usize, na::DVector<f64>>,
    ) -> na::DVector<f64> {
        let mut sep_delta = na::DVector::zeros(self.gg.ncols());
        let mut cursor = 0;
        for n_id in &self.neighbor_ids {
            let dim = neighbor_dims[n_id];
            if let Some(d) = deltas.get(n_id) {
                sep_delta.rows_mut(cursor, dim).copy_from(d);
            }
            cursor += dim;
        }
        &self.g - (&self.gg * &sep_delta)
    }
}
