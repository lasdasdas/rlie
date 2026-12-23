use std::ops::Range;

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::linalg::solvers::Solve;
use faer::sparse::SparseColMat;
use faer::sparse::SymbolicSparseColMat;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky;
use faer::sparse::linalg::cholesky::*;

use nalgebra as na;

use crate::utils::SillyTimer;

/// Fill-reducing ordering for the sparse Cholesky.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ordering {
    /// Approximate minimum degree: the better choice on 2-D-like graphs.
    Amd,
    /// METIS nested dissection: the better choice on 3-D-like graphs.
    Metis,
}

// Sparse workspace contains all necessary memory
// for sparse computation.
pub struct SparseWorkspace {
    /// Mat is the main _value gathering structure, needs to be symbolic on upper and lower. Values
    /// only need to be lower filled.
    pub mat: SparseColMat<usize, f64>,
    /// Gradient storage, its the negative of the residual acumulated over the edges.
    pub neg_grad: na::DVector<f64>,
    /// Symbolc structure of the supernodal cholesky factorization.
    sym_cho: SymbolicSupernodalCholesky<usize>,
    perm: faer::perm::Perm<usize>,
    // Buffering workspace
    /// A chunk of reusable memory for the col_ptrs in permutation.
    perm_col_ptrs: Vec<usize>,
    /// A chunk of reusable memory for the row_indices in permutation.
    perm_row_indices: Vec<usize>,
    /// A chunk of reusable memory for the values in permutation.
    perm_values: Vec<f64>,
    /// Values of the factorization for LLT. Contains the values to sym_cho representation.
    l_values: Vec<f64>,
    /// Memory buffer for permutation.
    perm_memory_buffer: MemBuffer,
    /// Memory buffer to compute the solution.
    solve_memory_buffer: MemBuffer,
}

impl SparseWorkspace {
    #[inline]
    pub fn get_value_index_k(&self, i: usize, j: usize) -> usize {
        let col_ptrs = &self.mat.as_ref().col_ptr();
        let row_indices = &self.mat.as_ref().row_idx();

        let col_start = col_ptrs[j];
        let col_end = col_ptrs[j + 1];

        // Row indices within a column are sorted, so this is a binary search
        // rather than a scan: this runs once per block column when the
        // jacobian workspace is filled.
        let column = &row_indices[col_start..col_end];
        let pos = column.partition_point(|&row| row < i);

        debug_assert_eq!(column.get(pos), Some(&i));
        col_start + pos
    }

    pub fn solve_no_workspace(&mut self) {
        let dm_nrows = self.neg_grad.nrows();
        let dm_faer =
            faer::MatMut::from_column_major_slice_mut(self.neg_grad.as_mut_slice(), dm_nrows, 1);
        let hessian = self.mat.as_dyn_mut();

        hessian
            .sp_cholesky(faer::Side::Upper)
            .expect("Failed to create sp_cholesky")
            .solve_in_place(dm_faer);
    }

    pub fn solve(&mut self) {
        let mut s = SillyTimer::new("in_solve_iter");
        let dim = self.neg_grad.nrows();

        let smat = self.mat.as_ref();

        let mat_perm = {
            faer::sparse::utils::permute_self_adjoint_to_unsorted(
                self.perm_values.as_mut_slice(),
                self.perm_col_ptrs.as_mut_slice(),
                self.perm_row_indices.as_mut_slice(),
                smat.as_ref(),
                self.perm.as_ref(),
                faer::Side::Lower,
                faer::Side::Lower,
                MemStack::new(self.perm_memory_buffer.as_mut()),
            );

            faer::sparse::SparseColMatRef::<_, f64>::new(
                unsafe {
                    faer::sparse::SymbolicSparseColMatRef::new_unchecked(
                        dim,
                        dim,
                        self.perm_col_ptrs.as_ref(),
                        None,
                        self.perm_row_indices.as_ref(),
                    )
                },
                self.perm_values.as_ref(),
            )
        };

        s.now_and_reset("find_perm");

        // numerical factorization
        {
            let stack = MemStack::new(self.solve_memory_buffer.as_mut());
            let par = faer::Par::rayon(0);
            supernodal::factorize_supernodal_numeric_llt::<usize, f64>(
                self.l_values.as_mut_slice(),
                mat_perm.as_ref(),
                LltRegularization::default(),
                &self.sym_cho,
                // Parallelism loses on these problem sizes: rayon scheduling
                // per supernode costs more than the factor work it splits.
                faer::Par::Seq,
                stack,
                Default::default(),
            )
            .expect("numerical factorization failed");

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
        }
        s.now_and_reset("solve_block");
    }

    // This operation runs once before starting the LM loop.
    // Created from a SymbolicSparseColMat that has both sides
    // filled
    pub fn new(spmap: SymbolicSparseColMat<usize>) -> Self {
        Self::new_with_ordering(spmap, Ordering::Metis)
    }

    /// Build the workspace, choosing the fill-reducing ordering explicitly:
    /// no graph inspection, the caller knows whether its data is 2-D or 3-D.
    pub fn new_with_ordering(spmap: SymbolicSparseColMat<usize>, ordering: Ordering) -> Self {
        // Size constants
        let rows = spmap.ncols();
        let dim = spmap.nrows();
        let nnz = spmap.compute_nnz();

        // A value vector to upgrade the symbolic to full sparsecolmatfull sparsecolmat
        let vec = vec![0.0; nnz];
        let smat = SparseColMat::new(spmap, vec);

        // Fill-reducing ordering. faer only consumes the permuted matrix, so
        // the ordering does not have to come from faer.
        let metis_perm = if ordering == Ordering::Metis {
            let col_ptrs = smat.symbolic().col_ptr();
            let row_indices = smat.symbolic().row_idx();
            // Symmetric adjacency of the lower-triangular pattern, in CSR.
            let mut degrees = vec![0_i32; dim];
            for j in 0..dim {
                for k in col_ptrs[j]..col_ptrs[j + 1] {
                    let i = row_indices[k];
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
                for k in col_ptrs[j]..col_ptrs[j + 1] {
                    let i = row_indices[k];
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
                    &mut n,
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
                Some(unsafe {
                    faer::perm::Perm::new_unchecked(
                        perm.into_boxed_slice(),
                        iperm.into_boxed_slice(),
                    )
                })
            } else {
                None
            }
        } else {
            None
        };
        let perm = metis_perm.unwrap_or_else(|| {
            let mut perm = Vec::with_capacity(dim);
            let mut perm_inv = Vec::with_capacity(dim);

            unsafe {
                perm.set_len(dim);
                perm_inv.set_len(dim);
            }

            let mut mem = MemBuffer::try_new(amd::order_scratch::<usize>(dim, nnz)).unwrap();
            amd::order(
                &mut perm,
                &mut perm_inv,
                smat.symbolic(),
                amd::Control::default(),
                MemStack::new(&mut mem),
            )
            .unwrap();

            unsafe {
                faer::perm::Perm::new_unchecked(
                    perm.into_boxed_slice(),
                    perm_inv.into_boxed_slice(),
                )
            }
        });

        let mut perm_col_ptrs = vec![0; dim + 1];

        let mut perm_row_indices = Vec::with_capacity(nnz);
        let mut perm_values = Vec::with_capacity(nnz);

        unsafe {
            perm_row_indices.set_len(nnz);
            perm_values.set_len(nnz);
        }

        let mat_perm_upper = {
            let mut mem = MemBuffer::try_new(faer::sparse::utils::permute_self_adjoint_scratch::<
                usize,
            >(dim))
            .unwrap();

            faer::sparse::utils::permute_self_adjoint_to_unsorted(
                &mut perm_values,
                &mut perm_col_ptrs,
                &mut perm_row_indices,
                smat.as_ref(),
                perm.as_ref(),
                faer::Side::Lower,
                faer::Side::Upper,
                MemStack::new(&mut mem),
            );

            faer::sparse::utils::sort_indices::<usize, f64>(
                &perm_col_ptrs,
                None,
                &mut perm_row_indices,
                &mut perm_values,
            );

            SparseColMat::<usize, f64>::new(
                unsafe {
                    SymbolicSparseColMat::new_unchecked(
                        dim,
                        dim,
                        perm_col_ptrs,
                        None,
                        perm_row_indices,
                    )
                },
                perm_values,
            )
        };

        // Symbolic decomposition
        let symbolic = {
            let mut mem = MemBuffer::try_new(StackReq::any_of(&[
                simplicial::prefactorize_symbolic_cholesky_scratch::<usize>(dim, nnz),
                supernodal::factorize_supernodal_symbolic_cholesky_scratch::<usize>(dim),
            ]))
            .unwrap();
            let stack = MemStack::new(&mut mem);

            let mut etree = Vec::with_capacity(dim);
            let mut col_counts = Vec::with_capacity(dim);
            unsafe {
                etree.set_len(dim);
                col_counts.set_len(dim);
            }

            simplicial::prefactorize_symbolic_cholesky(
                &mut etree,
                &mut col_counts,
                mat_perm_upper.symbolic().as_ref(),
                stack,
            );

            supernodal::factorize_supernodal_symbolic_cholesky(
                mat_perm_upper.symbolic().as_ref(),
                unsafe { simplicial::EliminationTreeRef::from_inner(&etree) },
                &col_counts,
                stack,
                faer::sparse::linalg::SymbolicSupernodalParams {
                    relax: Some(&[(usize::MAX, 1.0)]),
                },
            )
            .unwrap()
        };

        // Allocate memory for working buffers
        let solve_mem = MemBuffer::try_new(StackReq::any_of(&[
            supernodal::factorize_supernodal_numeric_llt_scratch::<usize, f64>(
                &symbolic,
                faer::Par::Seq,
                Default::default(),
            ),
            supernodal::factorize_supernodal_numeric_ldlt_scratch::<usize, f64>(
                &symbolic,
                faer::Par::Seq,
                Default::default(),
            ),
            supernodal::factorize_supernodal_numeric_intranode_lblt_scratch::<usize, f64>(
                &symbolic,
                faer::Par::Seq,
                Default::default(),
            ),
            faer::perm::permute_rows_in_place_scratch::<usize, f64>(dim, 1),
            symbolic.solve_in_place_scratch::<f64>(dim, faer::Par::Seq),
        ]))
        .unwrap();

        let perm_mem = MemBuffer::try_new(
            faer::sparse::utils::permute_self_adjoint_scratch::<usize>(dim),
        )
        .unwrap();

        // Rest of allocations
        // Grab back the row and col vector to use as permutation memory
        let (sym_part, val_part) = mat_perm_upper.into_parts();
        let (_, _, out_col_ptrs, _, out_row_indices) = sym_part.into_parts();

        // Chunk of memory to allocate permuted values
        // TODO: review if this size is correct
        let l_values = vec![0.0; symbolic.len_val()];
        SparseWorkspace {
            mat: smat,
            neg_grad: na::DVector::zeros(rows),
            sym_cho: symbolic,
            perm: perm.to_owned(),
            perm_col_ptrs: out_col_ptrs,
            perm_row_indices: out_row_indices,
            perm_values: val_part,
            l_values,
            solve_memory_buffer: solve_mem,
            perm_memory_buffer: perm_mem,
        }
    }

    // Clear cache after LM loop
    pub fn reset_val(&mut self) {
        self.mat.val_mut().iter_mut().for_each(|f| {
            *f = 0.0;
        });

        self.neg_grad.iter_mut().for_each(|f| {
            *f = 0.0;
        });
    }

    // Insert a matrix block into the offset position
    // Used on each LM loop to load the linearized system.
    #[deprecated(since = "0.0.0", note = "use insert_matrix_lut")]
    pub fn insert_matrix_optim(
        &mut self,
        offset: (usize, usize),
        size: (usize, usize),
        m: &na::DMatrix<f64>,
    ) {
        for i in 0..size.0 {
            if i + offset.0 > offset.1 {
                continue;
            }
            let addr = self.get_value_index_k(offset.0 + i, offset.1);
            for j in 0..size.1 {
                if i + offset.0 > j + offset.1 {
                    continue;
                }
                let val_mut = self.mat.val_mut();
                val_mut[addr + j] += m[(i, j)];
            }
        }
    }

    /// Generic over the storage so a stack-matrix view can be inserted without
    /// materializing a dynamic matrix first.
    pub fn insert_matrix_lut<R: na::Dim, C: na::Dim, S>(
        &mut self,
        m: &na::Matrix<f64, R, C, S>,
        m_lut: &(bool, Vec<usize>),
    ) where
        S: na::Storage<f64, R, C>,
    {
        let (rows, cols) = m.shape();
        let val_mut = self.mat.val_mut();
        let is_diag_block = m_lut.0;

        if is_diag_block {
            for j in 0..cols {
                let col_start_idx = m_lut.1[j];
                for i in j..rows {
                    val_mut[col_start_idx + (i - j)] += m[(i, j)];
                }
            }
        } else {
            for j in 0..cols {
                let col_start_idx = m_lut.1[j];
                for i in 0..rows {
                    val_mut[col_start_idx + i] += m[(i, j)];
                }
            }
        }
    }

    #[deprecated(since = "0.0.0", note = "use insert_matrix_lut")]
    pub fn insert_matrix(
        &mut self,
        offset: (usize, usize),
        size: (usize, usize),
        m: &na::DMatrix<f64>,
    ) {
        for i in 0..size.0 {
            for j in 0..size.1 {
                if offset.0 + i < offset.1 + j {
                    continue;
                }

                let addr = self.get_value_index_k(i + offset.0, j + offset.1);
                let val_mut = self.mat.val_mut();
                val_mut[addr] += m[(i, j)];
            }
        }
    }
}
