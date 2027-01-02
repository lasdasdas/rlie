#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::mem::ManuallyDrop;
use std::sync::{Arc, OnceLock};

use nalgebra as na;
use singe_cuda::context::Context as CudaContext;
use singe_cuda::memory::DeviceMemory;
use singe_cuda::view::DeviceOutputView;
use singe_cudss::config::Config;
use singe_cudss::context::Context as CudssContext;
use singe_cudss::matrix::{CsrMatrixDescriptor, DenseMatrixDescriptor, Matrix};
use singe_cudss::solver_state::SolverState;
use singe_cudss::types::{IndexBase, MatrixType, MatrixViewType, Phase};

use crate::solvers::sparse_solver::SparseSolverError;

use super::error::SparseGpuSolverError;

/// Preloads the dynamically loaded CUDA runtime/driver and cuDSS libraries.
///
/// `singe-loader` resolves each library lazily on first use; calling this eagerly
/// moves that one-time dynamic-loader work out of the first numeric solve.
pub(crate) fn preload_runtime() -> Result<(), SparseGpuSolverError> {
    singe_cuda::sys::load_driver().map_err(|e| SparseGpuSolverError::RuntimeUnavailable {
        message: format!("failed to load CUDA driver library: {e}"),
    })?;
    singe_cuda::sys::load_runtime().map_err(|e| SparseGpuSolverError::RuntimeUnavailable {
        message: format!("failed to load CUDA runtime library: {e}"),
    })?;
    singe_cudss::sys::load().map_err(|e| SparseGpuSolverError::RuntimeUnavailable {
        message: format!("failed to load cuDSS library: {e}"),
    })?;
    Ok(())
}

/// Initializes CUDA/cuDSS libraries, the shared CUDA context, and a throwaway
/// cuDSS context/config. Does not touch graph data or allocate workspaces.
pub(crate) fn preload() -> Result<(), SparseGpuSolverError> {
    preload_runtime()?;
    let cuda = shared_cuda_context()?;
    let cudss =
        CudssContext::create(&cuda).map_err(|e| SparseGpuSolverError::RuntimeUnavailable {
            message: format!("failed to create cuDSS context during preload: {e}"),
        })?;
    let _config = Config::create()?;
    drop(cudss);
    Ok(())
}

/// Process-wide CUDA context shared by all [`GpuWorkspace`] instances.
///
/// `singe_cuda` recommends one long-lived context per device instead of creating
/// a fresh driver context for every solver instance.
pub(crate) fn shared_cuda_context() -> Result<Arc<CudaContext>, SparseGpuSolverError> {
    preload_runtime()?;
    static SHARED: OnceLock<Result<Arc<CudaContext>, String>> = OnceLock::new();
    match SHARED.get_or_init(|| {
        CudaContext::create().map_err(|e| format!("failed to create CUDA context: {e}"))
    }) {
        Ok(context) => Ok(Arc::clone(context)),
        Err(message) => Err(SparseGpuSolverError::RuntimeUnavailable {
            message: message.clone(),
        }),
    }
}

/// Original-order lower-CSC sparse normal equations solved with cuDSS.
///
/// The same lower-triangle CSC storage is presented to cuDSS as an upper-triangle
/// CSR (`row_start = col_ptr`, `column_indices = row_idx`) of the symmetric SPD
/// Hessian. cuDSS performs its own reordering (analysis) and numeric solves.
pub(crate) struct GpuWorkspace {
    col_ptr: Vec<i32>,
    row_idx: Vec<i32>,
    pub(crate) values: Vec<f64>,
    pub(crate) neg_grad: na::DVector<f64>,
    dim: usize,
    nnz: usize,

    cudss: Box<CudssContext>,
    config: Config,
    /// Created from `cudss` (boxed, stable address). Dropped before `cudss`.
    state: ManuallyDrop<SolverState<'static>>,
    analyzed: bool,
    // Persistent device buffers allocated once when the workspace is created and
    // reused for every numeric solve. Structure buffers (row/col) are uploaded
    // once; values/RHS are refreshed in place each solve.
    d_row: DeviceMemory<i32>,
    d_col: DeviceMemory<i32>,
    d_val: DeviceMemory<f64>,
    d_rhs: DeviceMemory<f64>,
    d_solution: DeviceMemory<f64>,
    solution_host: Vec<f64>,
}

impl Drop for GpuWorkspace {
    fn drop(&mut self) {
        // SAFETY: state was created from `&*self.cudss` and must not outlive it.
        unsafe {
            ManuallyDrop::drop(&mut self.state);
        }
    }
}

impl GpuWorkspace {
    pub(crate) fn new(
        dim: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
    ) -> Result<Self, SparseGpuSolverError> {
        let nnz = row_idx.len();
        if col_ptr.len() != dim + 1 {
            return Err(SparseGpuSolverError::Sparse(SparseSolverError::Invariant {
                message: format!(
                    "GPU workspace col_ptr length mismatch: expected {}, got {}",
                    dim + 1,
                    col_ptr.len()
                ),
            }));
        }
        let col_ptr_i32: Vec<i32> = col_ptr
            .iter()
            .map(|&v| i32::try_from(v))
            .collect::<Result<_, _>>()
            .map_err(|_| {
                SparseGpuSolverError::Sparse(SparseSolverError::Invariant {
                    message: "GPU workspace col_ptr index does not fit in i32".to_string(),
                })
            })?;
        let row_idx_i32: Vec<i32> = row_idx
            .iter()
            .map(|&v| i32::try_from(v))
            .collect::<Result<_, _>>()
            .map_err(|_| {
                SparseGpuSolverError::Sparse(SparseSolverError::Invariant {
                    message: "GPU workspace row index does not fit in i32".to_string(),
                })
            })?;

        let cuda = shared_cuda_context()?;
        let cudss = Box::new(CudssContext::create(&cuda).map_err(|e| {
            SparseGpuSolverError::RuntimeUnavailable {
                message: format!("failed to create cuDSS context: {e}"),
            }
        })?);
        let mut config = Config::create()?;
        // Superpanel amalgamation increases fill/work on these sparse pose-graph
        // Hessians; disabling it improves numeric factorization time.
        config.set_use_superpanels(false)?;
        // SAFETY: `cudss` is heap-allocated and will not move; state is dropped before cudss.
        // The state borrows the context for its lifetime; we enforce drop order manually.
        #[allow(clippy::deref_addrof)]
        let state = unsafe {
            let ctx: &'static CudssContext = &*(&raw const *cudss);
            SolverState::create(ctx)?
        };

        let d_row = DeviceMemory::from_slice(&cuda, &col_ptr_i32)?;
        let d_col = DeviceMemory::from_slice(&cuda, &row_idx_i32)?;
        let d_val = DeviceMemory::zeroed(&cuda, nnz)?;
        let d_rhs = DeviceMemory::zeroed(&cuda, dim)?;
        let d_solution = DeviceMemory::zeroed(&cuda, dim)?;

        Ok(Self {
            col_ptr: col_ptr_i32,
            row_idx: row_idx_i32,
            values: vec![0.0; nnz],
            neg_grad: na::DVector::zeros(dim),
            dim,
            nnz,
            cudss,
            config,
            state: ManuallyDrop::new(state),
            analyzed: false,
            d_row,
            d_col,
            d_val,
            d_rhs,
            d_solution,
            solution_host: vec![0.0; dim],
        })
    }

    pub(crate) fn reset_val(&mut self) {
        self.values.fill(0.0);
        if self.neg_grad.len() == self.dim {
            self.neg_grad.fill(0.0);
        } else {
            self.neg_grad = na::DVector::zeros(self.dim);
        }
    }

    pub(crate) fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    pub(crate) const fn neg_grad_mut(&mut self) -> &mut na::DVector<f64> {
        &mut self.neg_grad
    }

    pub(crate) fn neg_grad_and_values_mut(&mut self) -> (&mut na::DVector<f64>, &mut [f64]) {
        (&mut self.neg_grad, &mut self.values)
    }

    /// Looks up the original lower-CSC value index for `(row, col)` where `row >= col`.
    pub(crate) fn try_get_value_index_original(&self, i: usize, j: usize) -> Option<usize> {
        let (row, col) = if i >= j { (i, j) } else { (j, i) };
        if col >= self.dim {
            return None;
        }
        let start = usize::try_from(*self.col_ptr.get(col)?).ok()?;
        let end = usize::try_from(*self.col_ptr.get(col + 1)?).ok()?;
        let rows = self.row_idx.get(start..end)?;
        let row_i32 = i32::try_from(row).ok()?;
        let pos = rows.partition_point(|&r| r < row_i32);
        (rows.get(pos) == Some(&row_i32)).then_some(start + pos)
    }

    pub(crate) fn sym_mul_lower(&self, x: &na::DVector<f64>) -> na::DVector<f64> {
        debug_assert_eq!(x.len(), self.dim);
        let mut y = vec![0.0f64; self.dim];
        for col in 0..self.dim {
            let start = self.col_ptr[col] as usize;
            let end = self.col_ptr[col + 1] as usize;
            let xj = x[col];
            for p in start..end {
                let row = self.row_idx[p] as usize;
                let v = self.values[p];
                if row == col {
                    y[row] += v * xj;
                } else {
                    y[row] += v * xj;
                    y[col] += v * x[row];
                }
            }
        }
        na::DVector::from_vec(y)
    }

    /// Solves the current SPD system with cuDSS. The RHS is `neg_grad` (solution overwrites
    /// returned vector); `neg_grad` is preserved.
    pub(crate) fn solve(&mut self) -> Result<na::DVector<f64>, SparseGpuSolverError> {
        if self.dim == 0 {
            return Ok(na::DVector::zeros(0));
        }

        // Refresh numeric values/RHS in the preallocated device buffers.
        self.d_val.copy_from_host(&self.values)?;
        self.d_rhs.copy_from_host(self.neg_grad.as_slice())?;

        let Self {
            dim,
            nnz,
            cudss,
            config,
            state,
            analyzed,
            d_row,
            d_col,
            d_val,
            d_rhs,
            d_solution,
            solution_host,
            ..
        } = self;

        {
            let a = Matrix::create_csr(
                CsrMatrixDescriptor {
                    rows: *dim as i64,
                    columns: *dim as i64,
                    nnz: *nnz as i64,
                    matrix_type: MatrixType::Spd,
                    view_type: MatrixViewType::Upper,
                    index_base: IndexBase::Zero,
                },
                d_row.view(),
                None,
                d_col.view(),
                d_val.view(),
            )?;
            let b = Matrix::create_dense(
                DenseMatrixDescriptor::new(*dim as i64, 1, *dim as i64),
                d_rhs.view(),
            )?;
            let mut x = Matrix::create_dense_output(
                DenseMatrixDescriptor::new(*dim as i64, 1, *dim as i64),
                DeviceOutputView::from_output(d_solution),
            )?;

            let was_analyzed = *analyzed;
            let state: &mut SolverState<'static> = &mut *state;
            let phase = if was_analyzed {
                Phase::FACTORIZATION | Phase::SOLVE
            } else {
                Phase::ANALYSIS | Phase::FACTORIZATION | Phase::SOLVE
            };
            // SAFETY: buffers remain alive for the scope; matrices borrow them; sync_scope waits.
            cudss.sync_scope(|| unsafe {
                cudss.execute_async(phase, config, state, &a, &mut x, &b)?;
                Ok(())
            })?;

            let info = state.info()?;
            if info != 0 {
                return Err(SparseGpuSolverError::Sparse(
                    SparseSolverError::FactorizationFailed {
                        message: format!("cuDSS solver info reported failure: {info}"),
                    },
                ));
            }
            *analyzed = true;
        }

        d_solution.copy_to_host(solution_host)?;
        Ok(na::DVector::from_column_slice(solution_host))
    }
}
