// Targeted allow: crate-internal visibility is intentional.
#![allow(clippy::redundant_pub_crate)]

use std::sync::Arc;

use nalgebra as na;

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
pub(crate) struct MarginalEdge {
    pub(crate) neighbor_ids: Vec<usize>,
    pub(crate) h_marginal: Arc<na::DMatrix<f64>>,
    pub(crate) b_marginal: Arc<na::DVector<f64>>,
    /// Separator-space parameterization: identity over the separator.
    pub(crate) jac: Arc<na::DMatrix<f64>>,
    /// Ids of the factors absorbed by this separator; the graph still holds
    /// the live entries for them, so the objective must not double count.
    pub(crate) absorbed: Arc<[usize]>,
}

impl MarginalEdge {
    /// Builds a separator factor that absorbed the given factors, keeping them
    /// reachable so their chi2 can be evaluated at the current vertex states.
    #[must_use]
    pub(crate) fn with_absorbed(
        neighbor_ids: Vec<usize>,
        h_marginal: na::DMatrix<f64>,
        b_marginal: na::DVector<f64>,
        absorbed: Vec<usize>,
    ) -> Self {
        let separator_dim = h_marginal.nrows();
        Self {
            neighbor_ids,
            h_marginal: Arc::new(h_marginal),
            b_marginal: Arc::new(b_marginal),
            jac: Arc::new(na::DMatrix::identity(separator_dim, separator_dim)),
            absorbed: Arc::from(absorbed),
        }
    }
}

impl EdgeEvaluateTrait for MarginalEdge {
    fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        na::DVector::zeros(self.get_residual_size())
    }

    fn get_linear_term(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.b_marginal.as_ref().clone()
    }
}

impl ComputeJacobianTrait for MarginalEdge {
    fn try_compute_jacobians(
        &mut self,
        _v: &[&dyn VertexTrait],
    ) -> Result<(), crate::edges::edge::EdgeError> {
        Ok(())
    }
}

impl EdgeTraitBase for MarginalEdge {
    fn get_hessian(&self) -> na::DMatrix<f64> {
        self.h_marginal.as_ref().clone()
    }

    fn try_get_hessian(&self) -> Result<na::DMatrix<f64>, crate::edges::edge::EdgeError> {
        Ok(self.h_marginal.as_ref().clone())
    }

    fn vertices(&self) -> &[usize] {
        &self.neighbor_ids
    }

    /// Identity: the information lives in `h_marginal`.
    fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
        self.jac.as_view()
    }

    /// Always the whole separator identity, not a per-vertex block.
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        self.try_get_jacobian(idx)
            .unwrap_or_else(|err| panic!("marginal edge jacobian unavailable: {err}"))
    }

    fn try_get_jacobian(
        &self,
        idx: usize,
    ) -> Result<DMatrixViewF64Dyn<'_>, crate::edges::edge::EdgeError> {
        if idx >= self.neighbor_ids.len() {
            return Err(crate::edges::edge::EdgeError::JacobianSlotOutOfRange {
                slot: idx,
                expected: self.neighbor_ids.len(),
            });
        }
        Ok(self.jac.as_view())
    }

    fn jacobian_cols(&self, idx: usize) -> Result<usize, crate::edges::edge::EdgeError> {
        if idx >= self.neighbor_ids.len() {
            return Err(crate::edges::edge::EdgeError::JacobianSlotOutOfRange {
                slot: idx,
                expected: self.neighbor_ids.len(),
            });
        }
        Ok(self.jac.ncols())
    }

    fn get_vertices_size(&self) -> usize {
        self.neighbor_ids.len()
    }

    fn get_residual_size(&self) -> usize {
        self.h_marginal.nrows()
    }

    fn is_linear_factor(&self) -> bool {
        true
    }

    fn subsumed_factors(&self) -> &[usize] {
        &self.absorbed
    }

    fn is_linearized(&self) -> bool {
        true
    }
}

/// Conditional of one eliminated variable: `dx = g - gg * dx_separator`.
#[derive(Clone, Default)]
pub(crate) struct GaussianConditional {
    pub(crate) target_id: usize,
    pub(crate) neighbor_ids: Vec<usize>,
    pub(crate) g: na::DVector<f64>,
    pub(crate) gg: na::DMatrix<f64>,
}

impl GaussianConditional {
    /// Increment of the target variable.
    ///
    /// Separator vertices missing from `deltas` are treated as zero; a debug
    /// assertion fires because missing separator deltas usually indicate a
    /// stale/corrupted elimination ordering (C7).
    #[must_use]
    pub(crate) fn delta(
        &self,
        neighbor_dims: &[usize],
        deltas: &std::collections::HashMap<usize, na::DVector<f64>>,
    ) -> na::DVector<f64> {
        debug_assert_eq!(
            self.neighbor_ids.len(),
            neighbor_dims.len(),
            "neighbor dims must align with conditional separator ids"
        );
        let mut out = self.g.clone();
        let mut cursor = 0;
        for (n_id, &dim) in self.neighbor_ids.iter().zip(neighbor_dims.iter()) {
            if let Some(d) = deltas.get(n_id) {
                debug_assert_eq!(
                    d.len(),
                    dim,
                    "separator delta dim mismatch for vertex {n_id}"
                );
                let gg_cols = self.gg.columns(cursor, dim);
                out.gemv(-1.0, &gg_cols, d, 1.0);
            } else {
                debug_assert!(
                    dim == 0,
                    "missing separator delta for vertex {n_id} (dim {dim}); this usually indicates a stale Bayes-tree separator"
                );
            }
            cursor += dim;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    use super::*;

    #[test]
    fn marginal_edge_declares_linear_capability() {
        let edge = MarginalEdge::with_absorbed(
            vec![1],
            na::DMatrix::identity(3, 3),
            na::DVector::zeros(3),
            vec![7, 8],
        );
        assert!(edge.is_linear_factor());
        assert_eq!(edge.subsumed_factors(), &[7, 8]);
        assert_eq!(edge.get_vertices(), vec![1]);
        assert_eq!(edge.get_hessian(), na::DMatrix::identity(3, 3));
    }
}
