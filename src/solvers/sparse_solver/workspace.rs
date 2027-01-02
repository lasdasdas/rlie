//! Pure numeric sparse Cholesky workspace and fill-reducing ordering.
//! This module imports sparse solver error types but no graph/solver driver types.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::sparse::SparseColMat;
use faer::sparse::SymbolicSparseColMat;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky;
use faer::sparse::linalg::cholesky::{simplicial, supernodal};
use faer::sparse::linalg::colamd;

use std::time::Instant;

use nalgebra as na;

use crate::solvers::sparse_solver::solver::SparseSolverError;

/// Minimum stored factor fill per worker thread before enabling faer's
/// parallel Cholesky. Small/medium pose-graph factorizations are faster
/// sequentially because per-supernode scheduling overhead outweighs
/// parallelism; very large 3-D grids scale substantially better with Rayon.
#[cfg(feature = "par-faer")]
const PARALLEL_FAER_MIN_FILL_PER_THREAD: usize = 450_000;

/// Cap faer's parallelism degree to avoid oversubscribing SMT/hyperthreaded
/// logical CPUs, which is consistently slower on these Cholesky workloads.
#[cfg(feature = "par-faer")]
const PARALLEL_FAER_MAX_THREADS: usize = 8;

/// faer parallelism selection: Rayon when `par-faer` is enabled and the
/// symbolic factorization has enough fill per thread to benefit; sequential
/// otherwise.
#[cfg(feature = "par-faer")]
#[inline]
fn faer_par(symbolic: &SymbolicSupernodalCholesky<usize>) -> faer::Par {
    let threads = rayon::current_num_threads();
    if threads <= 1 {
        return faer::Par::Seq;
    }
    let min_fill = PARALLEL_FAER_MIN_FILL_PER_THREAD.saturating_mul(threads);
    if symbolic.len_val() >= min_fill {
        faer::Par::rayon(threads.min(PARALLEL_FAER_MAX_THREADS))
    } else {
        faer::Par::Seq
    }
}

/// faer parallelism selection: sequential when `par-faer` is disabled.
#[cfg(not(feature = "par-faer"))]
#[inline]
const fn faer_par(_symbolic: &SymbolicSupernodalCholesky<usize>) -> faer::Par {
    faer::Par::Seq
}

/// Symbolic supernodal relaxation schedule for faer's sparse Cholesky.
///
/// `RLIE_SUPERNODAL_RELAX` can select a named schedule for tuning experiments;
/// unset or unknown values use faer's default schedule.
fn supernodal_params() -> faer::sparse::linalg::SymbolicSupernodalParams<'static> {
    const DEFAULT_RELAX: &[(usize, f64)] = &[(4, 1.0), (16, 0.8), (48, 0.1), (usize::MAX, 0.05)];
    const ALL1_RELAX: &[(usize, f64)] = &[(usize::MAX, 1.0)];
    const LOOSE_RELAX: &[(usize, f64)] = &[(8, 1.0), (32, 0.9), (96, 0.2), (usize::MAX, 0.1)];
    const TIGHT_RELAX: &[(usize, f64)] = &[(2, 1.0), (8, 0.5), (24, 0.05), (usize::MAX, 0.01)];
    const ZERO_RELAX: &[(usize, f64)] = &[(usize::MAX, 0.0)];

    let Some(value) = std::env::var_os("RLIE_SUPERNODAL_RELAX") else {
        return faer::sparse::linalg::SymbolicSupernodalParams {
            relax: Some(DEFAULT_RELAX),
        };
    };
    match value.to_str().unwrap_or("") {
        "none" => faer::sparse::linalg::SymbolicSupernodalParams { relax: None },
        "all1" => faer::sparse::linalg::SymbolicSupernodalParams {
            relax: Some(ALL1_RELAX),
        },
        "loose" => faer::sparse::linalg::SymbolicSupernodalParams {
            relax: Some(LOOSE_RELAX),
        },
        "tight" => faer::sparse::linalg::SymbolicSupernodalParams {
            relax: Some(TIGHT_RELAX),
        },
        "zero" => faer::sparse::linalg::SymbolicSupernodalParams {
            relax: Some(ZERO_RELAX),
        },
        _ => faer::sparse::linalg::SymbolicSupernodalParams {
            relax: Some(DEFAULT_RELAX),
        },
    }
}

/// Fill-reducing ordering for the sparse Cholesky.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ordering {
    /// Automatic graph-structure-based selection, resolved once when the
    /// sparse assembler builds the symbolic workspace.
    ///
    /// Uses scalar METIS nested dissection for large, regular, low-clustering,
    /// bounded-degree graphs (3-D-grid-like: enough vertices, average degree
    /// high enough to be grid-like but bounded, and negligible clustering),
    /// where METIS cuts fill and factorization time substantially. Defaults to
    /// AMD for small, irregular, high-degree, or clustered graphs, where the
    /// extra supernodes and ordering setup from METIS tend to cost more than
    /// the fill reduction saves.
    Auto,
    /// Approximate minimum degree: the conservative default across small or
    /// irregular graph shapes with faer's default supernodal relaxation.
    Amd,
    /// METIS nested dissection on the scalar Hessian graph.
    Metis,
    /// METIS nested dissection on the vertex-block graph, expanded back to a
    /// scalar permutation while keeping each vertex's DOFs contiguous.
    BlockMetis,
    /// Approximate minimum degree on the vertex-block graph, expanded back to a
    /// scalar permutation while keeping each vertex's DOFs contiguous.
    BlockAmd,
    /// COLAMD on the factor-by-vertex-block incidence matrix (key/block
    /// granularity, analogous to GTSAM's `Ordering::COLAMD`), expanded back to a
    /// scalar permutation while keeping each vertex's DOFs contiguous.
    BlockColamd,
}

/// Vertex-block graph used for block-level fill-reducing ordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlockGraph {
    /// Scalar column offset of each vertex block.
    pub offsets: Vec<usize>,
    /// Optimization dimension of each vertex block.
    pub dims: Vec<usize>,
    /// Symmetric, sorted, deduplicated block adjacency lists.
    pub neighbors: Vec<Vec<usize>>,
}

/// Factor-by-vertex-block incidence matrix in CSC form for COLAMD ordering.
///
/// Columns are vertex blocks in layout order, rows are factors. Each column's
/// row indices are sorted ascending and deduplicated (a factor referencing the
/// same vertex more than once records only one incidence).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlockIncidence {
    /// Number of factor rows.
    pub nrows: usize,
    /// CSC column pointers, one per vertex block plus terminator.
    pub col_ptrs: Vec<usize>,
    /// Factor row indices, sorted per column without duplicates.
    pub row_idx: Vec<usize>,
}

pub(crate) struct SparseWorkspace {
    /// Numeric CSC in factored lower-triangular ordering (rows sorted per column).
    pub(crate) mat: SparseColMat<usize, f64>,
    /// Negative accumulated gradient/residual term.
    pub(crate) neg_grad: na::DVector<f64>,
    /// Symbolic supernodal Cholesky structure.
    sym_cho: SymbolicSupernodalCholesky<usize>,
    perm: faer::perm::Perm<usize>,
    /// Numeric factorization values for `sym_cho`.
    l_values: Vec<f64>,
    /// Selected faer parallelism for factorization/solve.
    par: faer::Par,
    /// Scratch buffer for factorization/solve.
    solve_memory_buffer: MemBuffer,
}

impl SparseWorkspace {
    /// Looks up the stored CSC value index for the original-order entry `(i, j)`.
    ///
    /// Values live in the factored (permuted) lower-triangular ordering, so the
    /// permutation and self-adjoint triangle normalization are applied before
    /// searching the sorted CSC column.
    #[inline]
    pub(crate) fn try_get_value_index_k(&self, i: usize, j: usize) -> Option<usize> {
        let (_, perm_inv) = self.perm.as_ref().arrays();
        let pi = *perm_inv.get(i)?;
        let pj = *perm_inv.get(j)?;
        let (row, col) = if pi >= pj { (pi, pj) } else { (pj, pi) };
        let col_ptrs = &self.mat.as_ref().col_ptr();
        let row_indices = &self.mat.as_ref().row_idx();
        let col_start = *col_ptrs.get(col)?;
        let col_end = *col_ptrs.get(col + 1)?;
        let column = row_indices.get(col_start..col_end)?;
        let pos = column.partition_point(|&r| r < row);
        if column.get(pos) == Some(&row) {
            Some(col_start + pos)
        } else {
            None
        }
    }

    #[allow(clippy::default_trait_access)] // faer API takes generic `Spec`; explicit type path is verbose here.
    pub(crate) fn solve(&mut self) -> Result<(), SparseSolverError> {
        let dim = self.neg_grad.nrows();
        let mat_perm = self.mat.as_ref();
        let par = self.par;
        let profile = std::env::var_os("RLIE_PROFILE")
            .is_some_and(|value| value != std::ffi::OsStr::new("0"));
        let start = profile.then(Instant::now);

        // numerical factorization
        {
            let stack = MemStack::new(self.solve_memory_buffer.as_mut());
            // `par-faer` enables faer's Rayon backend; otherwise stay sequential
            // (faer's `Par::Seq`) to avoid scheduling overhead on small systems.
            supernodal::factorize_supernodal_numeric_llt::<usize, f64>(
                self.l_values.as_mut_slice(),
                mat_perm,
                LltRegularization::default(),
                &self.sym_cho,
                par,
                stack,
                Default::default(),
            )
            .map_err(|e| SparseSolverError::FactorizationFailed {
                message: format!(
                    "supernodal LLT numerical factorization failed (matrix may be rank-deficient, indefinite, or NaN-contaminated): {e:?}"
                ),
            })?;
            let factor_done = profile.then(Instant::now);

            let llt =
                supernodal::SupernodalLltRef::<'_, usize, f64>::new(&self.sym_cho, &self.l_values);

            let mut dm_faer =
                faer::MatMut::from_column_major_slice_mut(self.neg_grad.as_mut_slice(), dim, 1);

            faer::perm::permute_rows_in_place(dm_faer.as_mut(), self.perm.as_ref().as_ref(), stack);

            llt.solve_in_place_with_conj(faer::Conj::No, dm_faer.as_mut(), par, stack);
            faer::perm::permute_rows_in_place(
                dm_faer.as_mut(),
                self.perm.as_ref().inverse(),
                stack,
            );
            let solve_done = profile.then(Instant::now);

            if let (Some(start), Some(factor_done), Some(solve_done)) =
                (start, factor_done, solve_done)
            {
                let factor_ms = factor_done.duration_since(start).as_secs_f64() * 1e3;
                let solve_ms = solve_done.duration_since(factor_done).as_secs_f64() * 1e3;
                eprintln!(
                    "[rlie:profile] faer solve: factorize={factor_ms:.3}ms solve={solve_ms:.3}ms dim={dim} nnz={} fill={} supers={}",
                    mat_perm.compute_nnz(),
                    self.l_values.len(),
                    self.sym_cho.n_supernodes()
                );
            }
        }
        Ok(())
    }

    /// Builds workspace with a fresh fill-reducing ordering (AMD/METIS and their
    /// block-graph variants).
    #[allow(
        clippy::too_many_lines, // Builds symbolic/numeric workspace in one place for clarity.
        clippy::default_trait_access, // faer generic `Spec` params; explicit type path is noisy.
        clippy::cast_possible_truncation, // METIS FFI uses i32; graph sizes are validated to fit.
        clippy::cast_possible_wrap, // METIS FFI uses i32; graph sizes are validated to fit.
        clippy::cast_sign_loss // METIS FFI returns i32 indices; values are non-negative.
    )]
    pub(crate) fn new_with_ordering(
        spmap: SymbolicSparseColMat<usize>,
        ordering: Ordering,
        block_graph: Option<&BlockGraph>,
        block_incidence: Option<&BlockIncidence>,
    ) -> Result<(Self, Vec<usize>), SparseSolverError> {
        let dim = spmap.nrows();
        let nnz = spmap.compute_nnz();
        let smat = SparseColMat::new(spmap, vec![0.0; nnz]);
        let perm = match ordering {
            // `Auto` is resolved by the assembler before building the workspace;
            // fall back to AMD if a workspace is constructed directly with it.
            Ordering::Amd | Ordering::Auto => Self::compute_perm(&smat, Ordering::Amd, dim, nnz)?,
            Ordering::Metis => Self::compute_perm(&smat, ordering, dim, nnz)?,
            Ordering::BlockMetis => {
                let block_graph = block_graph.ok_or_else(|| SparseSolverError::Invariant {
                    message: "block METIS ordering requires block graph metadata".to_string(),
                })?;
                Self::compute_block_perm(block_graph, dim)?
            }
            Ordering::BlockAmd => {
                if let Some(block_graph) = block_graph {
                    Self::compute_block_amd_perm(block_graph, dim)?
                } else {
                    // Without block metadata, fall back to scalar AMD so a valid
                    // permutation is still produced.
                    Self::compute_perm(&smat, Ordering::Amd, dim, nnz)?
                }
            }
            Ordering::BlockColamd => {
                let block_graph = block_graph.ok_or_else(|| SparseSolverError::Invariant {
                    message: "block COLAMD ordering requires block graph metadata".to_string(),
                })?;
                let block_incidence =
                    block_incidence.ok_or_else(|| SparseSolverError::Invariant {
                        message: "block COLAMD ordering requires factor-block incidence metadata"
                            .to_string(),
                    })?;
                Self::compute_block_colamd_perm(block_graph, block_incidence, dim)?
            }
        };
        Self::build_from_smat(smat, perm)
    }

    /// Builds workspace reusing an existing permutation.
    ///
    /// If the dimension grew, the existing permutation is extended by appending
    /// the new indices in identity order (preserving the old ordering prefix and
    /// avoiding an expensive METIS/AMD recomputation). If the dimension matches,
    /// the permutation is reused as-is. Returns `Ok(None)` when the dimension
    /// shrank (caller should fall back to a full rebuild).
    pub(crate) fn new_reusing_perm(
        spmap: SymbolicSparseColMat<usize>,
        old_perm: &faer::perm::Perm<usize>,
    ) -> Result<Option<(Self, Vec<usize>)>, SparseSolverError> {
        let dim = spmap.nrows();
        let Some(perm) = Self::extend_perm(old_perm, dim) else {
            return Ok(None);
        };
        let nnz = spmap.compute_nnz();
        let smat = SparseColMat::new(spmap, vec![0.0; nnz]);
        Ok(Some(Self::build_from_smat(smat, perm)?))
    }

    #[must_use]
    pub(crate) const fn perm(&self) -> &faer::perm::Perm<usize> {
        &self.perm
    }

    #[cfg_attr(not(test), allow(dead_code))] // Used by tests/diagnostics.
    #[must_use]
    pub(crate) fn dim(&self) -> usize {
        self.mat.nrows()
    }

    #[allow(clippy::missing_const_for_fn, clippy::redundant_clone)] // allocates Vec/Box; not const-stable.
    fn extend_perm(
        old_perm: &faer::perm::Perm<usize>,
        dim: usize,
    ) -> Option<faer::perm::Perm<usize>> {
        let old_dim = old_perm.as_ref().arrays().0.len();
        if old_dim == dim {
            return Some(old_perm.clone());
        }
        if old_dim > dim {
            // Shrink would require remapping; not supported incrementally.
            return None;
        }
        let (fwd, inv) = old_perm.as_ref().arrays();
        let mut new_fwd = fwd.to_vec();
        let mut new_inv = inv.to_vec();
        // Append new indices in identity order at the end of the ordering.
        for i in old_dim..dim {
            new_fwd.push(i);
            new_inv.push(i);
        }
        // SAFETY: extending a valid permutation with identity-mapped new indices
        // preserves the permutation/inverse property over [0, dim).
        Some(unsafe {
            faer::perm::Perm::new_unchecked(new_fwd.into_boxed_slice(), new_inv.into_boxed_slice())
        })
    }

    fn validate_block_graph(block: &BlockGraph, dim: usize) -> Result<usize, SparseSolverError> {
        let nblocks = block.offsets.len();
        if block.dims.len() != nblocks || block.neighbors.len() != nblocks {
            return Err(SparseSolverError::Invariant {
                message: "block graph arrays have inconsistent lengths".to_string(),
            });
        }
        if nblocks == 0 && dim != 0 {
            return Err(SparseSolverError::Invariant {
                message: "empty block graph with non-empty matrix".to_string(),
            });
        }
        Ok(nblocks)
    }

    fn empty_block_perm() -> faer::perm::Perm<usize> {
        // SAFETY: the empty permutation/inverse is valid over [0, 0).
        unsafe {
            faer::perm::Perm::new_unchecked(Box::<[usize]>::default(), Box::<[usize]>::default())
        }
    }

    #[allow(
        clippy::too_many_lines, // Block METIS + expansion is one cohesive routine.
        clippy::missing_const_for_fn
    )]
    fn compute_block_perm(
        block: &BlockGraph,
        dim: usize,
    ) -> Result<faer::perm::Perm<usize>, SparseSolverError> {
        let nblocks = Self::validate_block_graph(block, dim)?;
        if nblocks == 0 {
            return Ok(Self::empty_block_perm());
        }
        if nblocks == 1 {
            return Self::expand_block_perm(block, &[0], dim);
        }

        let mut xadj = vec![0_i32; nblocks + 1];
        for i in 0..nblocks {
            let degree = i32::try_from(block.neighbors[i].len()).map_err(|_| {
                SparseSolverError::Invariant {
                    message: "block graph degree does not fit in i32".to_string(),
                }
            })?;
            xadj[i + 1] =
                xadj[i]
                    .checked_add(degree)
                    .ok_or_else(|| SparseSolverError::Invariant {
                        message: "block graph CSR offset overflow".to_string(),
                    })?;
        }
        let adjncy_len =
            usize::try_from(xadj[nblocks]).map_err(|_| SparseSolverError::Invariant {
                message: "block graph adjacency length is negative".to_string(),
            })?;
        let mut adjncy = vec![0_i32; adjncy_len];
        for (i, &row_start) in xadj.iter().take(nblocks).enumerate() {
            let start = usize::try_from(row_start).map_err(|_| SparseSolverError::Invariant {
                message: "block graph CSR offset is negative".to_string(),
            })?;
            for (k, &v) in block.neighbors[i].iter().enumerate() {
                if v >= nblocks {
                    return Err(SparseSolverError::Invariant {
                        message: format!("block graph neighbor {v} out of range for block {i}"),
                    });
                }
                adjncy[start + k] = i32::try_from(v).map_err(|_| SparseSolverError::Invariant {
                    message: "block graph adjacency does not fit in i32".to_string(),
                })?;
            }
        }
        let mut n = i32::try_from(nblocks).map_err(|_| SparseSolverError::Invariant {
            message: "block graph too large for METIS".to_string(),
        })?;
        let mut perm = vec![0_i32; nblocks];
        let mut iperm = vec![0_i32; nblocks];
        let ret = unsafe {
            metis_sys::METIS_NodeND(
                &raw mut n,
                xadj.as_mut_ptr(),
                adjncy.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                perm.as_mut_ptr(),
                iperm.as_mut_ptr(),
            )
        };
        if ret != 1 {
            return Err(SparseSolverError::Invariant {
                message: format!("block METIS ordering failed with code {ret}"),
            });
        }
        let block_perm: Vec<usize> = perm
            .into_iter()
            .map(|v| {
                usize::try_from(v).map_err(|_| SparseSolverError::Invariant {
                    message: "block METIS returned a negative index".to_string(),
                })
            })
            .collect::<Result<_, _>>()?;
        Self::expand_block_perm(block, &block_perm, dim)
    }

    /// Runs AMD on the vertex-block graph (using the lower-triangular block
    /// adjacency pattern) and expands the resulting block permutation to scalar
    /// columns while keeping each block's DOFs contiguous.
    fn compute_block_amd_perm(
        block: &BlockGraph,
        dim: usize,
    ) -> Result<faer::perm::Perm<usize>, SparseSolverError> {
        let nblocks = Self::validate_block_graph(block, dim)?;
        if nblocks == 0 {
            return Ok(Self::empty_block_perm());
        }
        if nblocks == 1 {
            return Self::expand_block_perm(block, &[0], dim);
        }

        let mut col_idx = Vec::with_capacity(nblocks + 1);
        let mut row_idx = Vec::new();
        col_idx.push(0);
        for (j, nbrs) in block.neighbors.iter().enumerate() {
            let mut lower = Vec::new();
            for &i in nbrs {
                if i >= nblocks {
                    return Err(SparseSolverError::Invariant {
                        message: format!("block graph neighbor {i} out of range for block {j}"),
                    });
                }
                if i < j {
                    lower.push(i);
                }
            }
            lower.sort_unstable();
            lower.dedup();
            row_idx.extend(lower);
            // Diagonal entry last so each column's row indices stay sorted.
            row_idx.push(j);
            col_idx.push(row_idx.len());
        }
        let block_nnz = row_idx.len();
        let symbolic = SymbolicSparseColMat::new_checked(nblocks, nblocks, col_idx, None, row_idx);

        let mut block_perm = vec![0usize; nblocks];
        let mut block_inv = vec![0usize; nblocks];
        let mut mem =
            MemBuffer::try_new(amd::order_scratch::<usize>(nblocks, block_nnz)).map_err(|_| {
                SparseSolverError::Invariant {
                    message: "failed to allocate block AMD scratch buffer".to_string(),
                }
            })?;
        amd::order(
            &mut block_perm,
            &mut block_inv,
            symbolic.as_ref(),
            amd::Control::default(),
            MemStack::new(&mut mem),
        )
        .map_err(|_| SparseSolverError::Invariant {
            message: "block AMD ordering failed".to_string(),
        })?;

        Self::expand_block_perm(block, &block_perm, dim)
    }

    fn validate_block_incidence(
        incidence: &BlockIncidence,
        nblocks: usize,
    ) -> Result<usize, SparseSolverError> {
        if incidence.col_ptrs.len() != nblocks + 1 {
            return Err(SparseSolverError::Invariant {
                message: format!(
                    "factor-block incidence has {} column pointers for {nblocks} blocks",
                    incidence.col_ptrs.len()
                ),
            });
        }
        if incidence.col_ptrs.first().copied() != Some(0) {
            return Err(SparseSolverError::Invariant {
                message: "factor-block incidence column pointers must start at 0".to_string(),
            });
        }
        let nnz = *incidence.col_ptrs.last().unwrap_or(&0);
        if nnz != incidence.row_idx.len() {
            return Err(SparseSolverError::Invariant {
                message: format!(
                    "factor-block incidence column pointers end at {nnz}, but {} row indices are stored",
                    incidence.row_idx.len()
                ),
            });
        }
        for col in 0..nblocks {
            let start = incidence.col_ptrs[col];
            let end = incidence.col_ptrs[col + 1];
            if start > end || end > incidence.row_idx.len() {
                return Err(SparseSolverError::Invariant {
                    message: format!(
                        "factor-block incidence column {col} has invalid range {start}..{end}"
                    ),
                });
            }
            let rows = &incidence.row_idx[start..end];
            for window in rows.windows(2) {
                if window[0] >= window[1] {
                    return Err(SparseSolverError::Invariant {
                        message: format!(
                            "factor-block incidence column {col} rows are not strictly ascending"
                        ),
                    });
                }
            }
            for &row in rows {
                if row >= incidence.nrows {
                    return Err(SparseSolverError::Invariant {
                        message: format!(
                            "factor-block incidence row {row} out of range for {} factors",
                            incidence.nrows
                        ),
                    });
                }
            }
        }
        Ok(nnz)
    }

    /// Runs COLAMD on the factor-by-block incidence matrix and expands the
    /// resulting block permutation to scalar columns while keeping each block's
    /// DOFs contiguous.
    fn compute_block_colamd_perm(
        block: &BlockGraph,
        incidence: &BlockIncidence,
        dim: usize,
    ) -> Result<faer::perm::Perm<usize>, SparseSolverError> {
        let nblocks = Self::validate_block_graph(block, dim)?;
        let nnz = Self::validate_block_incidence(incidence, nblocks)?;
        if nblocks == 0 {
            return Ok(Self::empty_block_perm());
        }
        if nblocks == 1 {
            return Self::expand_block_perm(block, &[0], dim);
        }
        if incidence.nrows == 0 || nnz == 0 {
            // No factor incidences: every block is structurally isolated, so
            // preserve layout order.
            let identity: Vec<usize> = (0..nblocks).collect();
            return Self::expand_block_perm(block, &identity, dim);
        }

        let nrows = incidence.nrows;
        let symbolic = SymbolicSparseColMat::new_checked(
            nrows,
            nblocks,
            incidence.col_ptrs.clone(),
            None,
            incidence.row_idx.clone(),
        );
        let mut block_perm = vec![0usize; nblocks];
        let mut block_inv = vec![0usize; nblocks];
        let mut mem = MemBuffer::try_new(colamd::order_scratch::<usize>(nrows, nblocks, nnz))
            .map_err(|_| SparseSolverError::Invariant {
                message: "failed to allocate block COLAMD scratch buffer".to_string(),
            })?;
        // faer maps negative thresholds to `n - 1`/`m - 1`, which still treats
        // all-row/all-column incidences as dense. Use +inf to fully disable
        // adaptive dense row/column handling, matching GTSAM's dense-disable
        // intent for key-level COLAMD.
        let control = colamd::Control {
            dense_row: f64::INFINITY,
            dense_col: f64::INFINITY,
            aggressive: true,
        };
        colamd::order(
            &mut block_perm,
            &mut block_inv,
            symbolic.as_ref(),
            control,
            MemStack::new(&mut mem),
        )
        .map_err(|_| SparseSolverError::Invariant {
            message: "block COLAMD ordering failed".to_string(),
        })?;

        Self::expand_block_perm(block, &block_perm, dim)
    }

    fn expand_block_perm(
        block: &BlockGraph,
        block_perm: &[usize],
        dim: usize,
    ) -> Result<faer::perm::Perm<usize>, SparseSolverError> {
        let nblocks = block.offsets.len();
        if block.dims.len() != nblocks || block_perm.len() != nblocks {
            return Err(SparseSolverError::Invariant {
                message: "block permutation length mismatch".to_string(),
            });
        }
        let mut scalar_perm = Vec::with_capacity(dim);
        let mut scalar_inv = vec![usize::MAX; dim];
        for &old_block in block_perm {
            if old_block >= nblocks {
                return Err(SparseSolverError::Invariant {
                    message: format!("block permutation index {old_block} out of range"),
                });
            }
            let offset = block.offsets[old_block];
            let block_dim = block.dims[old_block];
            let end =
                offset
                    .checked_add(block_dim)
                    .ok_or_else(|| SparseSolverError::Invariant {
                        message: "block offset/dimension overflow".to_string(),
                    })?;
            if end > dim {
                return Err(SparseSolverError::Invariant {
                    message: "block layout exceeds matrix dimension".to_string(),
                });
            }
            for k in 0..block_dim {
                let old_scalar = offset + k;
                if scalar_inv[old_scalar] != usize::MAX {
                    return Err(SparseSolverError::Invariant {
                        message: format!("block layout maps scalar column {old_scalar} twice"),
                    });
                }
                let new_scalar = scalar_perm.len();
                scalar_perm.push(old_scalar);
                scalar_inv[old_scalar] = new_scalar;
            }
        }
        if scalar_perm.len() != dim {
            return Err(SparseSolverError::Invariant {
                message: format!(
                    "block layout covers {} scalar columns, expected {dim}",
                    scalar_perm.len()
                ),
            });
        }
        for (old_scalar, &new_scalar) in scalar_inv.iter().enumerate() {
            if new_scalar == usize::MAX
                || new_scalar >= dim
                || scalar_perm[new_scalar] != old_scalar
            {
                return Err(SparseSolverError::Invariant {
                    message: "expanded block permutation is not a bijection".to_string(),
                });
            }
        }
        // SAFETY: scalar_perm/scalar_inv were just verified to be mutual inverses
        // over [0, dim).
        Ok(unsafe {
            faer::perm::Perm::new_unchecked(
                scalar_perm.into_boxed_slice(),
                scalar_inv.into_boxed_slice(),
            )
        })
    }

    #[allow(
        clippy::too_many_lines, // Ordering/adjacency construction is one cohesive routine.
        clippy::cast_possible_truncation, // METIS FFI uses i32; graph sizes are validated to fit.
        clippy::cast_possible_wrap, // METIS FFI uses i32; graph sizes are validated to fit.
        clippy::cast_sign_loss, // METIS FFI returns i32 indices; values are non-negative.
        clippy::missing_const_for_fn
    )]
    fn compute_perm(
        smat: &SparseColMat<usize, f64>,
        ordering: Ordering,
        dim: usize,
        nnz: usize,
    ) -> Result<faer::perm::Perm<usize>, SparseSolverError> {
        // Fill-reducing ordering. faer only consumes the permuted matrix, so
        // the ordering does not have to come from faer.
        let metis_perm = match ordering {
            Ordering::Metis => {
                let col_ptrs = smat.symbolic().col_ptr();
                let row_indices = smat.symbolic().row_idx();
                // Symmetric adjacency of the lower-triangular pattern, in CSR.
                let mut degrees = vec![0_i32; dim];
                for j in 0..dim {
                    for &i in &row_indices[col_ptrs[j]..col_ptrs[j + 1]] {
                        if i != j {
                            degrees[i] += 1;
                            degrees[j] += 1;
                        }
                    }
                }
                let mut xadj = vec![0_i32; dim + 1];
                for i in 0..dim {
                    xadj[i + 1] = xadj[i] + degrees[i];
                }
                let mut adjncy = vec![0_i32; xadj[dim] as usize];
                let mut cursor = xadj.clone();
                for j in 0..dim {
                    for &i in &row_indices[col_ptrs[j]..col_ptrs[j + 1]] {
                        if i != j {
                            adjncy[cursor[i] as usize] = j as i32;
                            cursor[i] += 1;
                            adjncy[cursor[j] as usize] = i as i32;
                            cursor[j] += 1;
                        }
                    }
                }

                let mut n = dim as i32;
                let mut perm = vec![0_i32; dim];
                let mut iperm = vec![0_i32; dim];
                let ret = unsafe {
                    metis_sys::METIS_NodeND(
                        &raw mut n,
                        xadj.as_mut_ptr(),
                        adjncy.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        perm.as_mut_ptr(),
                        iperm.as_mut_ptr(),
                    )
                };
                if ret == 1 {
                    let perm: Vec<usize> = perm.iter().map(|&v| v as usize).collect();
                    let iperm: Vec<usize> = iperm.iter().map(|&v| v as usize).collect();
                    // SAFETY: METIS returns a valid permutation and its inverse when ret == 1.
                    Some(unsafe {
                        faer::perm::Perm::new_unchecked(
                            perm.into_boxed_slice(),
                            iperm.into_boxed_slice(),
                        )
                    })
                } else {
                    None
                }
            }
            Ordering::Amd | Ordering::Auto => None,
            Ordering::BlockMetis | Ordering::BlockAmd | Ordering::BlockColamd => {
                return Err(SparseSolverError::Invariant {
                    message: format!(
                        "{ordering:?} ordering requires factored block metadata, not the scalar Hessian"
                    ),
                });
            }
        };
        let perm = if let Some(p) = metis_perm {
            p
        } else {
            let mut perm = vec![0usize; dim];
            let mut perm_inv = vec![0usize; dim];

            let mut mem =
                MemBuffer::try_new(amd::order_scratch::<usize>(dim, nnz)).map_err(|_| {
                    SparseSolverError::Invariant {
                        message: "failed to allocate AMD scratch buffer".to_string(),
                    }
                })?;
            amd::order(
                &mut perm,
                &mut perm_inv,
                smat.symbolic(),
                amd::Control::default(),
                MemStack::new(&mut mem),
            )
            .map_err(|_| SparseSolverError::Invariant {
                message: "AMD ordering failed".to_string(),
            })?;

            // SAFETY: `amd::order` writes a valid permutation and its inverse for [0, dim).
            unsafe {
                faer::perm::Perm::new_unchecked(
                    perm.into_boxed_slice(),
                    perm_inv.into_boxed_slice(),
                )
            }
        };
        Ok(perm)
    }

    #[allow(
        clippy::too_many_lines, // Workspace construction wires symbolic+numeric buffers in one place.
        clippy::cast_precision_loss, // Original indices encoded as f64 are exact below 2^53.
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::float_cmp,
    )]
    fn build_from_smat(
        mut smat: SparseColMat<usize, f64>,
        perm: faer::perm::Perm<usize>,
    ) -> Result<(Self, Vec<usize>), SparseSolverError> {
        let rows = smat.nrows();
        let dim = smat.ncols();
        let nnz = smat.compute_nnz();

        // Encode each original CSC position into the input values so the same
        // permutation/sort that builds the factored matrix also yields the
        // original-order -> factored-order index map.
        for (orig_idx, value) in smat.val_mut().iter_mut().enumerate() {
            *value = orig_idx as f64;
        }

        // Persistent numeric matrix in factored ordering (sorted lower CSC).
        let mut mat_col_ptrs = vec![0; dim + 1];
        let mut mat_row_indices = vec![0usize; nnz];
        let mut mat_values = vec![0.0f64; nnz];

        {
            let mut mem = MemBuffer::try_new(faer::sparse::utils::permute_self_adjoint_scratch::<
                usize,
            >(dim))
            .map_err(|_| SparseSolverError::Invariant {
                message: "failed to allocate permutation scratch buffer".to_string(),
            })?;

            faer::sparse::utils::permute_self_adjoint_to_unsorted(
                &mut mat_values,
                &mut mat_col_ptrs,
                &mut mat_row_indices,
                smat.as_ref(),
                perm.as_ref(),
                faer::Side::Lower,
                faer::Side::Lower,
                MemStack::new(&mut mem),
            );

            faer::sparse::utils::sort_indices::<usize, f64>(
                &mut mat_col_ptrs,
                None,
                &mut mat_row_indices,
                &mut mat_values,
            );
        }

        let mut orig_to_factored = vec![0usize; nnz];
        for (factored_pos, value) in mat_values.iter_mut().enumerate() {
            let encoded = *value;
            let orig_idx = encoded as usize;
            if !encoded.is_finite() || orig_idx >= nnz || encoded != orig_idx as f64 {
                return Err(SparseSolverError::Invariant {
                    message: "invalid original sparse index while resolving factored LUT map"
                        .to_string(),
                });
            }
            orig_to_factored[orig_idx] = factored_pos;
            *value = 0.0;
        }

        // The symbolic factorization consumes the upper triangle; transpose the
        // sorted lower pattern directly instead of permuting the matrix again.
        let mut upper_counts = vec![0usize; dim];
        for &row in &mat_row_indices {
            upper_counts[row] += 1;
        }
        let mut upper_col_ptrs = vec![0usize; dim + 1];
        for (j, &count) in upper_counts.iter().enumerate() {
            upper_col_ptrs[j + 1] = upper_col_ptrs[j] + count;
        }
        let mut upper_cursor = upper_col_ptrs[..dim].to_vec();
        let mut upper_row_indices = vec![0usize; nnz];
        for col in 0..dim {
            for &row in &mat_row_indices[mat_col_ptrs[col]..mat_col_ptrs[col + 1]] {
                let pos = upper_cursor[row];
                upper_row_indices[pos] = col;
                upper_cursor[row] = pos + 1;
            }
        }
        let mat_perm_upper = unsafe {
            SymbolicSparseColMat::new_unchecked(dim, dim, upper_col_ptrs, None, upper_row_indices)
        };

        let mat = SparseColMat::<usize, f64>::new(
            unsafe {
                SymbolicSparseColMat::new_unchecked(dim, dim, mat_col_ptrs, None, mat_row_indices)
            },
            mat_values,
        );

        let symbolic = {
            let mut mem = MemBuffer::try_new(StackReq::any_of(&[
                simplicial::prefactorize_symbolic_cholesky_scratch::<usize>(dim, nnz),
                supernodal::factorize_supernodal_symbolic_cholesky_scratch::<usize>(dim),
            ]))
            .map_err(|_| SparseSolverError::Invariant {
                message: "failed to allocate symbolic factorization scratch buffer".to_string(),
            })?;
            let stack = MemStack::new(&mut mem);

            let mut etree = vec![0isize; dim];
            let mut col_counts = vec![0usize; dim];

            simplicial::prefactorize_symbolic_cholesky(
                &mut etree,
                &mut col_counts,
                mat_perm_upper.as_ref(),
                stack,
            );

            supernodal::factorize_supernodal_symbolic_cholesky(
                mat_perm_upper.as_ref(),
                unsafe { simplicial::EliminationTreeRef::from_inner(&etree) },
                &col_counts,
                stack,
                supernodal_params(),
            )
            .map_err(|_| SparseSolverError::Invariant {
                message: "symbolic supernodal Cholesky factorization failed".to_string(),
            })?
        };

        let par = faer_par(&symbolic);
        let solve_mem = MemBuffer::try_new(StackReq::any_of(&[
            supernodal::factorize_supernodal_numeric_llt_scratch::<usize, f64>(
                &symbolic,
                par,
                faer::Spec::default(),
            ),
            supernodal::factorize_supernodal_numeric_ldlt_scratch::<usize, f64>(
                &symbolic,
                par,
                faer::Spec::default(),
            ),
            supernodal::factorize_supernodal_numeric_intranode_lblt_scratch::<usize, f64>(
                &symbolic,
                par,
                faer::Spec::default(),
            ),
            faer::perm::permute_rows_in_place_scratch::<usize, f64>(dim, 1),
            symbolic.solve_in_place_scratch::<f64>(dim, par),
        ]))
        .map_err(|_| SparseSolverError::Invariant {
            message: "failed to allocate solve scratch buffer".to_string(),
        })?;

        let l_values = vec![0.0; symbolic.len_val()];
        Ok((
            Self {
                mat,
                neg_grad: na::DVector::zeros(rows),
                sym_cho: symbolic,
                perm,
                l_values,
                par,
                solve_memory_buffer: solve_mem,
            },
            orig_to_factored,
        ))
    }

    // Clears Hessian values and gradient for the next linearization.
    pub(crate) fn reset_val(&mut self) {
        self.mat.val_mut().iter_mut().for_each(|f| {
            *f = 0.0;
        });

        if self.neg_grad.len() == self.mat.nrows() {
            self.neg_grad.fill(0.0);
        } else {
            self.neg_grad = na::DVector::zeros(self.mat.nrows());
        }
    }

    /// Multiply symmetric matrix (stored as lower CSC in factored ordering) by an
    /// original-order vector, returning the result in original ordering.
    pub(crate) fn sym_mul_lower(&self, x: &na::DVector<f64>) -> na::DVector<f64> {
        debug_assert_eq!(x.len(), self.mat.nrows());
        let dim = x.len();
        let (fwd, inv) = self.perm.as_ref().arrays();
        let mut x_perm = vec![0.0; dim];
        for (new, &old) in fwd.iter().enumerate() {
            x_perm[new] = x[old];
        }
        let mut y_perm = vec![0.0; dim];
        let col_ptrs = self.mat.as_ref().col_ptr();
        let row_indices = self.mat.as_ref().row_idx();
        let vals = self.mat.val();
        for j in 0..self.mat.ncols() {
            let xj = x_perm[j];
            for p in col_ptrs[j]..col_ptrs[j + 1] {
                let i = row_indices[p];
                let v = vals[p];
                if i == j {
                    y_perm[j] += v * xj;
                } else {
                    y_perm[i] += v * xj;
                    y_perm[j] += v * x_perm[i];
                }
            }
        }
        let mut y = vec![0.0; dim];
        for (old, &new) in inv.iter().enumerate() {
            y[old] = y_perm[new];
        }
        na::DVector::from_vec(y)
    }

    /// Generic over the storage so a stack-matrix view can be inserted without
    /// materializing a dynamic matrix first.
    ///
    /// `indices` stores an explicit factored-ordering CSC index per matrix entry,
    /// in column-major block order (lower triangle only for diagonal blocks), so
    /// assembly does not rely on contiguous unpermuted block rows.
    #[allow(dead_code)] // Used by dynamic assembly paths; some feature combos use only the slice variant.
    pub(crate) fn insert_matrix_lut<R: na::Dim, C: na::Dim, S>(
        &mut self,
        m: &na::Matrix<f64, R, C, S>,
        is_diag_block: bool,
        indices: &[usize],
    ) where
        S: na::Storage<f64, R, C>,
    {
        insert_matrix_lut_into(self.mat.val_mut(), m, is_diag_block, indices);
    }
}

/// Dense column-major block readable by `(row, col)`.
pub(crate) trait DenseBlock {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    fn entry(&self, row: usize, col: usize) -> f64;
}

impl<R: na::Dim, C: na::Dim, S> DenseBlock for na::Matrix<f64, R, C, S>
where
    S: na::Storage<f64, R, C>,
{
    fn rows(&self) -> usize {
        self.nrows()
    }

    fn cols(&self) -> usize {
        self.ncols()
    }

    fn entry(&self, row: usize, col: usize) -> f64 {
        self[(row, col)]
    }
}

struct SliceBlock<'a> {
    data: &'a [f64],
    rows: usize,
    cols: usize,
}

impl DenseBlock for SliceBlock<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    fn entry(&self, row: usize, col: usize) -> f64 {
        self.data[row + col * self.rows]
    }
}

/// Insert a dense block into a CSC value slice using explicit per-entry indices.
///
/// `indices` stores an explicit CSC index per matrix entry, in column-major
/// block order (lower triangle only for diagonal blocks).
pub(crate) fn insert_matrix_lut_into<B: DenseBlock>(
    values: &mut [f64],
    m: &B,
    is_diag_block: bool,
    indices: &[usize],
) {
    let (rows, cols) = (m.rows(), m.cols());
    let mut flat = 0usize;

    if is_diag_block {
        for j in 0..cols {
            for i in j..rows {
                values[indices[flat]] += m.entry(i, j);
                flat += 1;
            }
        }
    } else {
        for j in 0..cols {
            for i in 0..rows {
                values[indices[flat]] += m.entry(i, j);
                flat += 1;
            }
        }
    }
    debug_assert_eq!(flat, indices.len());
}

/// Scatter a contiguous column-major `rows x cols` block into a CSC value slice.
pub(crate) fn insert_matrix_lut_slice_into(
    values: &mut [f64],
    block: &[f64],
    rows: usize,
    cols: usize,
    is_diag_block: bool,
    indices: &[usize],
) {
    debug_assert_eq!(block.len(), rows * cols);
    let slice = SliceBlock {
        data: block,
        rows,
        cols,
    };
    insert_matrix_lut_into(values, &slice, is_diag_block, indices);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_perm_expands_mixed_block_dimensions() {
        let block = BlockGraph {
            offsets: vec![0, 6, 9],
            dims: vec![6, 3, 3],
            neighbors: vec![vec![1], vec![0, 2], vec![1]],
        };
        let perm = SparseWorkspace::expand_block_perm(&block, &[2, 0, 1], 12).unwrap();
        let (fwd, inv) = perm.as_ref().arrays();
        assert_eq!(fwd, &[9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
        for (old, &new) in inv.iter().enumerate() {
            assert_eq!(fwd[new], old);
        }
    }

    #[test]
    fn block_metis_produces_valid_block_contiguous_permutation() {
        let block = BlockGraph {
            // Four blocks of mixed dimensions totaling 18 scalar columns.
            offsets: vec![0, 6, 9, 12],
            dims: vec![6, 3, 3, 6],
            neighbors: vec![vec![1, 3], vec![0, 2], vec![1, 3], vec![0, 2]],
        };
        let perm = SparseWorkspace::compute_block_perm(&block, 18).unwrap();
        let (fwd, inv) = perm.as_ref().arrays();
        assert_eq!(fwd.len(), 18);
        assert_eq!(inv.len(), 18);
        for (old, &new) in inv.iter().enumerate() {
            assert_eq!(fwd[new], old);
        }
        // Every source block's scalar columns must remain contiguous in the
        // expanded scalar permutation.
        for (&offset, &dim) in block.offsets.iter().zip(&block.dims) {
            let mut positions: Vec<usize> = (offset..offset + dim).map(|old| inv[old]).collect();
            positions.sort_unstable();
            assert_eq!(positions.last().unwrap() - positions[0] + 1, dim);
        }
    }

    fn assert_valid_block_contiguous_perm(
        block: &BlockGraph,
        perm: &faer::perm::Perm<usize>,
        dim: usize,
    ) {
        let (fwd, inv) = perm.as_ref().arrays();
        assert_eq!(fwd.len(), dim);
        assert_eq!(inv.len(), dim);
        let mut seen = vec![false; dim];
        for (new, &old) in fwd.iter().enumerate() {
            assert!(old < dim, "old scalar {old} out of range");
            assert!(!seen[old], "scalar {old} appears more than once");
            seen[old] = true;
            assert_eq!(inv[old], new, "permutation/inverse mismatch at {old}");
        }
        assert!(seen.into_iter().all(|s| s));
        for (&offset, &block_dim) in block.offsets.iter().zip(&block.dims) {
            let mut positions: Vec<usize> =
                (offset..offset + block_dim).map(|old| inv[old]).collect();
            positions.sort_unstable();
            assert_eq!(positions.last().unwrap() - positions[0] + 1, block_dim);
        }
    }

    #[test]
    fn block_amd_produces_valid_block_contiguous_permutation() {
        let block = BlockGraph {
            // Mixed block dimensions totaling 18 scalar columns.
            offsets: vec![0, 6, 9, 12],
            dims: vec![6, 3, 3, 6],
            neighbors: vec![vec![1, 3], vec![0, 2], vec![1, 3], vec![0, 2]],
        };
        let perm = SparseWorkspace::compute_block_amd_perm(&block, 18).unwrap();
        assert_valid_block_contiguous_perm(&block, &perm, 18);
    }

    #[test]
    fn block_amd_handles_disconnected_and_isolated_blocks() {
        // Two connected components plus an isolated block of mixed dimensions.
        let block = BlockGraph {
            offsets: vec![0, 2, 5, 6, 9],
            dims: vec![2, 3, 1, 3, 3],
            neighbors: vec![vec![1], vec![0], vec![], vec![4], vec![3]],
        };
        let dim: usize = block.dims.iter().sum();
        let perm = SparseWorkspace::compute_block_amd_perm(&block, dim).unwrap();
        assert_valid_block_contiguous_perm(&block, &perm, dim);
    }

    #[test]
    fn block_amd_new_with_ordering_uses_block_graph_and_falls_back_without_it() {
        let block = BlockGraph {
            offsets: vec![0, 2],
            dims: vec![2, 3],
            neighbors: vec![vec![1], vec![0]],
        };
        let dim = 5;
        let sym = SymbolicSparseColMat::new_checked(
            dim,
            dim,
            vec![0, 1, 2, 3, 4, 5],
            None,
            vec![0, 1, 2, 3, 4],
        );
        let (ws, _) =
            SparseWorkspace::new_with_ordering(sym, Ordering::BlockAmd, Some(&block), None)
                .unwrap();
        assert_valid_block_contiguous_perm(&block, ws.perm(), dim);

        let sym = SymbolicSparseColMat::new_checked(
            dim,
            dim,
            vec![0, 1, 2, 3, 4, 5],
            None,
            vec![0, 1, 2, 3, 4],
        );
        let (ws, _) =
            SparseWorkspace::new_with_ordering(sym, Ordering::BlockAmd, None, None).unwrap();
        let (fwd, inv) = ws.perm().as_ref().arrays();
        assert_eq!(fwd.len(), dim);
        for (old, &new) in inv.iter().enumerate() {
            assert_eq!(fwd[new], old);
        }
    }

    #[test]
    fn block_amd_rejects_out_of_range_neighbor() {
        let block = BlockGraph {
            offsets: vec![0, 2],
            dims: vec![2, 2],
            neighbors: vec![vec![2], vec![0]],
        };
        assert!(SparseWorkspace::compute_block_amd_perm(&block, 4).is_err());
    }

    fn chain_incidence() -> BlockIncidence {
        // Four blocks, three chain factors:
        // row 0 touches blocks 0,1; row 1 touches 1,2; row 2 touches 2,3.
        BlockIncidence {
            nrows: 3,
            col_ptrs: vec![0, 1, 3, 5, 6],
            row_idx: vec![0, 0, 1, 1, 2, 2],
        }
    }

    #[test]
    fn block_colamd_produces_valid_block_contiguous_permutation() {
        let block = BlockGraph {
            offsets: vec![0, 6, 9, 12],
            dims: vec![6, 3, 3, 6],
            neighbors: vec![vec![1], vec![0, 2], vec![1, 3], vec![2]],
        };
        let perm =
            SparseWorkspace::compute_block_colamd_perm(&block, &chain_incidence(), 18).unwrap();
        assert_valid_block_contiguous_perm(&block, &perm, 18);
    }

    #[test]
    fn block_colamd_handles_empty_single_no_incidence_and_disconnected() {
        let empty = BlockGraph {
            offsets: vec![],
            dims: vec![],
            neighbors: vec![],
        };
        let empty_incidence = BlockIncidence {
            nrows: 0,
            col_ptrs: vec![0],
            row_idx: vec![],
        };
        let perm = SparseWorkspace::compute_block_colamd_perm(&empty, &empty_incidence, 0).unwrap();
        assert_eq!(perm.as_ref().arrays().0.len(), 0);
        assert!(SparseWorkspace::compute_block_colamd_perm(&empty, &empty_incidence, 1).is_err());

        let single = BlockGraph {
            offsets: vec![0],
            dims: vec![6],
            neighbors: vec![vec![]],
        };
        let single_incidence = BlockIncidence {
            nrows: 2,
            col_ptrs: vec![0, 2],
            row_idx: vec![0, 1],
        };
        let perm =
            SparseWorkspace::compute_block_colamd_perm(&single, &single_incidence, 6).unwrap();
        assert_eq!(perm.as_ref().arrays().0, &[0, 1, 2, 3, 4, 5]);

        let no_incidence = BlockGraph {
            offsets: vec![0, 2, 5, 9],
            dims: vec![2, 3, 4, 3],
            neighbors: vec![vec![]; 4],
        };
        let empty_rows = BlockIncidence {
            nrows: 0,
            col_ptrs: vec![0, 0, 0, 0, 0],
            row_idx: vec![],
        };
        let perm =
            SparseWorkspace::compute_block_colamd_perm(&no_incidence, &empty_rows, 12).unwrap();
        assert_eq!(perm.as_ref().arrays().0, (0..12).collect::<Vec<_>>());

        let disconnected = BlockGraph {
            offsets: vec![0, 2, 5, 6, 9],
            dims: vec![2, 3, 1, 3, 3],
            neighbors: vec![vec![1], vec![0], vec![], vec![4], vec![3]],
        };
        // Two components plus an isolated block: rows 0=(0,1), 1=(3,4).
        let disconnected_incidence = BlockIncidence {
            nrows: 2,
            col_ptrs: vec![0, 1, 2, 2, 3, 4],
            row_idx: vec![0, 0, 1, 1],
        };
        let disconnected_dim: usize = disconnected.dims.iter().sum();
        let perm = SparseWorkspace::compute_block_colamd_perm(
            &disconnected,
            &disconnected_incidence,
            disconnected_dim,
        )
        .unwrap();
        assert_valid_block_contiguous_perm(&disconnected, &perm, disconnected_dim);
    }

    #[test]
    fn block_colamd_validates_incidence_and_required_metadata() {
        let block = BlockGraph {
            offsets: vec![0, 2],
            dims: vec![2, 3],
            neighbors: vec![vec![1], vec![0]],
        };
        // Column rows are not strictly ascending.
        let unsorted = BlockIncidence {
            nrows: 2,
            col_ptrs: vec![0, 2, 3],
            row_idx: vec![1, 0, 0],
        };
        assert!(SparseWorkspace::compute_block_colamd_perm(&block, &unsorted, 5).is_err());
        // Duplicate row in one column.
        let duplicate = BlockIncidence {
            nrows: 2,
            col_ptrs: vec![0, 2, 3],
            row_idx: vec![0, 0, 1],
        };
        assert!(SparseWorkspace::compute_block_colamd_perm(&block, &duplicate, 5).is_err());
        // Out-of-range row.
        let out_of_range = BlockIncidence {
            nrows: 2,
            col_ptrs: vec![0, 1, 2],
            row_idx: vec![0, 2],
        };
        assert!(SparseWorkspace::compute_block_colamd_perm(&block, &out_of_range, 5).is_err());
        // Column pointer mismatch.
        let bad_ptrs = BlockIncidence {
            nrows: 2,
            col_ptrs: vec![0, 1],
            row_idx: vec![0],
        };
        assert!(SparseWorkspace::compute_block_colamd_perm(&block, &bad_ptrs, 5).is_err());

        let sym = SymbolicSparseColMat::new_checked(
            5,
            5,
            vec![0, 1, 2, 3, 4, 5],
            None,
            vec![0, 1, 2, 3, 4],
        );
        assert!(
            SparseWorkspace::new_with_ordering(sym, Ordering::BlockColamd, Some(&block), None)
                .is_err()
        );
        let sym = SymbolicSparseColMat::new_checked(
            5,
            5,
            vec![0, 1, 2, 3, 4, 5],
            None,
            vec![0, 1, 2, 3, 4],
        );
        let incidence = BlockIncidence {
            nrows: 1,
            col_ptrs: vec![0, 1, 1],
            row_idx: vec![0],
        };
        let (ws, _) = SparseWorkspace::new_with_ordering(
            sym,
            Ordering::BlockColamd,
            Some(&block),
            Some(&incidence),
        )
        .unwrap();
        assert_valid_block_contiguous_perm(&block, ws.perm(), 5);
    }

    #[test]
    fn block_perm_handles_empty_and_single_block_graphs() {
        let empty = BlockGraph {
            offsets: vec![],
            dims: vec![],
            neighbors: vec![],
        };
        let perm = SparseWorkspace::compute_block_perm(&empty, 0).unwrap();
        assert_eq!(perm.as_ref().arrays().0.len(), 0);
        assert!(SparseWorkspace::compute_block_perm(&empty, 1).is_err());
        let amd_perm = SparseWorkspace::compute_block_amd_perm(&empty, 0).unwrap();
        assert_eq!(amd_perm.as_ref().arrays().0.len(), 0);
        assert!(SparseWorkspace::compute_block_amd_perm(&empty, 1).is_err());

        let single = BlockGraph {
            offsets: vec![0],
            dims: vec![6],
            neighbors: vec![vec![]],
        };
        let perm = SparseWorkspace::compute_block_perm(&single, 6).unwrap();
        assert_eq!(perm.as_ref().arrays().0, &[0, 1, 2, 3, 4, 5]);
        let amd_perm = SparseWorkspace::compute_block_amd_perm(&single, 6).unwrap();
        assert_eq!(amd_perm.as_ref().arrays().0, &[0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn permuted_workspace_solve_and_mul_match_dense() {
        use faer::sparse::SymbolicSparseColMat;

        let dim = 3;
        let col_ptrs = vec![0usize, 3, 5, 6];
        let row_idx = vec![0usize, 1, 2, 1, 2, 2];
        let sym = SymbolicSparseColMat::new_checked(dim, dim, col_ptrs, None, row_idx);
        let smat = SparseColMat::new(sym, vec![0.0; 6]);
        // fwd[new] = old; inv[old] = new (a non-identity scrambling permutation).
        let perm = unsafe {
            faer::perm::Perm::new_unchecked(
                vec![2usize, 0, 1].into_boxed_slice(),
                vec![1usize, 2, 0].into_boxed_slice(),
            )
        };
        let (mut ws, _orig_to_factored) = SparseWorkspace::build_from_smat(smat, perm).unwrap();

        let h = [[4.0, 1.0, 2.0], [1.0, 5.0, 0.5], [2.0, 0.5, 6.0]];
        for i in 0..dim {
            for j in 0..=i {
                let idx = ws.try_get_value_index_k(i, j).unwrap();
                ws.mat.val_mut()[idx] = h[i][j];
            }
        }

        let x = na::DVector::from_column_slice(&[1.0, -2.0, 0.5]);
        let y = ws.sym_mul_lower(&x);
        let dense =
            na::DMatrix::from_row_slice(3, 3, &[4.0, 1.0, 2.0, 1.0, 5.0, 0.5, 2.0, 0.5, 6.0]);
        let y_ref = &dense * &x;
        for i in 0..dim {
            assert!((y[i] - y_ref[i]).abs() < 1e-12, "y={y:?} ref={y_ref:?}");
        }

        let b = na::DVector::from_column_slice(&[1.0, 2.0, 3.0]);
        let x_ref = dense.lu().solve(&b).unwrap();
        ws.neg_grad = b;
        ws.solve().unwrap();
        for i in 0..dim {
            assert!(
                (ws.neg_grad[i] - x_ref[i]).abs() < 1e-10,
                "solve={:?} ref={x_ref:?}",
                ws.neg_grad
            );
        }
    }

    #[test]
    fn block_perm_rejects_incomplete_block_layout() {
        let block = BlockGraph {
            offsets: vec![0, 6],
            dims: vec![6, 3],
            neighbors: vec![vec![1], vec![0]],
        };
        assert!(SparseWorkspace::expand_block_perm(&block, &[0, 1], 12).is_err());
    }
}
