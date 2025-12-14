#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]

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

use crate::rsophus::utils::SillyTimer;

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
    // TODO review order
    #[inline]
    pub fn get_value_index_k(&self, i: usize, j: usize) -> usize {
        let col_ptrs = &self.mat.as_ref().col_ptr();
        let row_indices = &self.mat.as_ref().row_idx();

        let col_start = col_ptrs[j];
        let col_end = col_ptrs[j + 1];

        let search_range = Range {
            start: col_start,
            end: col_end,
        };

        search_range
            .into_iter()
            .find(|&k| row_indices[k] == i)
            .unwrap()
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
                // par, // Sequential is actually faster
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
        let rows = spmap.ncols();
        let dim = spmap.nrows();
        let nnz = spmap.compute_nnz();
        let vec = vec![0.0; nnz];
        let smat = SparseColMat::new(spmap, vec);

        // optional: fill reducing permutation
        let (perm, perm_inv) = {
            let mut perm = Vec::new();
            let mut perm_inv = Vec::new();
            perm.try_reserve_exact(dim).unwrap();
            perm_inv.try_reserve_exact(dim).unwrap();
            perm.resize(dim, 0usize);
            perm_inv.resize(dim, 0usize);

            let mut mem = MemBuffer::try_new(amd::order_scratch::<usize>(dim, nnz)).unwrap();
            amd::order(
                &mut perm,
                &mut perm_inv,
                smat.symbolic(),
                amd::Control::default(),
                MemStack::new(&mut mem),
            )
            .unwrap();
            (perm, perm_inv)
        };

        let perm = unsafe {
            faer::perm::Perm::new_unchecked(perm.into_boxed_slice(), perm_inv.into_boxed_slice())
        };

        let mat_perm_upper = {
            let mut perm_col_ptrs = Vec::new();
            let mut perm_row_indices = Vec::new();
            let mut perm_values = Vec::new();

            perm_col_ptrs.try_reserve_exact(dim + 1).unwrap();
            perm_col_ptrs.resize(dim + 1, 0usize);
            perm_row_indices.try_reserve_exact(nnz).unwrap();
            perm_row_indices.resize(nnz, 0usize);
            perm_values.try_reserve_exact(nnz).unwrap();
            perm_values.resize(nnz, 0.0f64);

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

        // symbolic analysis
        let symbolic = {
            let mut mem = MemBuffer::try_new(StackReq::any_of(&[
                simplicial::prefactorize_symbolic_cholesky_scratch::<usize>(dim, nnz),
                supernodal::factorize_supernodal_symbolic_cholesky_scratch::<usize>(dim),
            ]))
            .unwrap();
            let stack = MemStack::new(&mut mem);

            let mut etree = Vec::new();
            let mut col_counts = Vec::new();
            etree.try_reserve_exact(dim).unwrap();
            etree.resize(dim, 0isize);
            col_counts.try_reserve_exact(dim).unwrap();
            col_counts.resize(dim, 0usize);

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

        // Allocate memory for our perm sym matrix
        let mut perm_col_ptrs = Vec::new();
        let mut perm_row_indices = Vec::new();
        let mut perm_values = Vec::new();

        perm_col_ptrs.try_reserve_exact(dim + 1).unwrap();
        perm_col_ptrs.resize(dim + 1, 0usize);
        perm_row_indices.try_reserve_exact(nnz).unwrap();
        perm_row_indices.resize(nnz, 0usize);
        perm_values.try_reserve_exact(nnz).unwrap();
        perm_values.resize(nnz, 0.0f64);

        // Allocate memory LLT matrices
        let mut L_values = Vec::new();
        L_values.try_reserve_exact(symbolic.len_val()).unwrap();
        L_values.resize(symbolic.len_val(), 0.0f64);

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

        SparseWorkspace {
            mat: smat,
            neg_grad: na::DVector::zeros(rows),
            sym_cho: symbolic,
            perm: perm.to_owned(),
            perm_col_ptrs,
            perm_row_indices,
            perm_values,
            l_values: L_values,
            solve_memory_buffer: solve_mem,
            perm_memory_buffer: perm_mem,
        }
    }

    // Clear cache after LM loop
    pub fn reset_val(&mut self) {
        let values_slice: &mut [f64] = self.mat.val_mut();
        values_slice.fill(0.0);
        self.neg_grad.fill(0.0);
    }

    // Insert a matrix block into the offset position
    // Used on each LM loop to load the linearized system.
    pub fn insert_matrix_optim(
        &mut self,
        offset: (usize, usize),
        size: (usize, usize),
        m: &na::DMatrix<f64>,
    ) {
        for i in 0..size.0 {
            let addr = self.get_value_index_k(offset.1, i + offset.0);
            for j in 0..size.1 {
                if i + offset.0 > j + offset.1 {
                    continue;
                }
                let val_mut = self.mat.val_mut();
                val_mut[addr + j] += m[(i, j)];
            }
        }
    }

    pub fn insert_matrix_lut(&mut self, m: &na::DMatrix<f64>, m_lut: &na::DMatrix<usize>) {
        let size = m.shape();
        let val_mut = self.mat.val_mut();
        for i in 0..size.0 {
            let index = m_lut[(i, 0)];
            let m_row = m.row(i);
            val_mut[index..index + size.1]
                .iter_mut()
                .zip(m_row.iter())
                .for_each(|(dest, src)| {
                    *dest += *src;
                });
        }
    }
    // pub fn insert_matrix_lut(&mut self, m: &na::DMatrix<f64>, m_lut: &na::DMatrix<usize>) {
    //     let size = m.shape();
    //     let val_mut = self.mat.val_mut();
    //     for i in 0..size.0 {
    //         let index = m_lut[(i, 0)];
    //         for j in 0..size.1 {
    //             val_mut[index + j] += m[(i, j)];
    //         }
    //     }
    // }
    pub fn insert_matrix(
        &mut self,
        offset: (usize, usize),
        size: (usize, usize),
        m: &na::DMatrix<f64>,
    ) {
        for i in 0..size.0 {
            for j in 0..size.1 {
                let addr = self.get_value_index_k(i + offset.0, j + offset.1);
                let val_mut = self.mat.val_mut();
                val_mut[addr] += m[(i, j)];
            }
        }
    }
}

#[test]
fn tdpm() {
    use faer::perm::PermRef;
    use faer::sparse::{SparseColMat, SymbolicSparseColMat, Triplet};
    use std::collections::HashMap;

    // ----- Original matrix -----
    let triplets = vec![
        Triplet::new(0, 0, 10.0),
        Triplet::new(1, 1, 11.0),
        Triplet::new(2, 2, 12.0),
        Triplet::new(0, 2, 1.5),
    ];

    let dim = 3;

    // ----- Define a permutation -----
    // forward = [2, 0, 1]
    // inverse = [1, 2, 0]
    let forward = vec![2usize, 0, 1].into_boxed_slice();
    let inverse = vec![1usize, 2, 0].into_boxed_slice();

    let perm = PermRef::new_checked(&forward, &inverse, dim);

    // Get slices
    let (fwd, _inv) = perm.arrays();

    // ----- Build permuted symbolic CSC structure -----
    let mut cols = vec![Vec::<usize>::new(); dim];

    for t in &triplets {
        let mut ip = fwd[t.row];
        let mut jp = fwd[t.col];
        if ip > jp {
            std::mem::swap(&mut ip, &mut jp);
        }
        cols[jp].push(ip);
    }

    // Build col_ptrs + row_indices
    let mut col_ptrs = vec![0usize];
    for c in &cols {
        col_ptrs.push(col_ptrs.last().unwrap() + c.len());
    }

    let mut row_indices = Vec::new();
    for c in &mut cols {
        c.sort_unstable();
        row_indices.extend(c.iter().copied());
    }

    let nnz = row_indices.len();

    // ----- Build lookup table for direct indexing -----
    let mut value_pos = vec![HashMap::new(); dim];
    for jp in 0..dim {
        for idx in col_ptrs[jp]..col_ptrs[jp + 1] {
            let ip = row_indices[idx];
            value_pos[jp].insert(ip, idx);
        }
    }

    // ----- Allocate value array -----
    let mut values = vec![0.0f64; nnz];

    // ----- Direct insert function -----
    fn insert_direct(
        fwd: &[usize],
        i: usize,
        j: usize,
        val: f64,
        value_pos: &Vec<HashMap<usize, usize>>,
        values: &mut [f64],
    ) {
        let mut ip = fwd[i];
        let mut jp = fwd[j];
        if ip > jp {
            std::mem::swap(&mut ip, &mut jp);
        }
        let idx = value_pos[jp][&ip];
        values[idx] = val;
    }

    // Insert the values
    for t in &triplets {
        insert_direct(fwd, t.row, t.col, t.val, &value_pos, &mut values);
    }

    // ----- Build sparse matrix -----
    let A_perm = SparseColMat::new(
        unsafe { SymbolicSparseColMat::new_unchecked(dim, dim, col_ptrs, None, row_indices) },
        values.clone(),
    );

    // ----- Assertions -----
    for t in &triplets {
        let mut ip = fwd[t.row];
        let mut jp = fwd[t.col];
        if ip > jp {
            std::mem::swap(&mut ip, &mut jp);
        }
        let idx = value_pos[jp][&ip];
        assert!(
            (values[idx] - t.val).abs() < 1e-12,
            "Incorrect direct insertion"
        );
    }
}

#[test]
fn tdi() {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::{
        perm::PermRef,
        sparse::{SparseColMat, SymbolicSparseColMat, Triplet, linalg::amd},
    };
    use std::collections::HashMap;

    let dim = 3;

    // ----- Small symmetric matrix -----
    // Upper triangle triplets:
    let triplets = vec![
        Triplet::new(0, 0, 10.0),
        Triplet::new(1, 1, 11.0),
        Triplet::new(2, 2, 12.0),
        Triplet::new(0, 1, 1.5),
    ];

    let A = SparseColMat::<usize, f64>::try_new_from_triplets(dim, dim, &triplets).unwrap();
    let nnz = A.compute_nnz();

    // ----- 1. Run AMD to obtain permutation -----
    let mut perm = vec![0usize; dim];
    let mut perm_inv = vec![0usize; dim];

    let mut mem = MemBuffer::new(amd::order_scratch::<usize>(dim, nnz));
    amd::order(
        &mut perm,
        &mut perm_inv,
        A.symbolic(),
        amd::Control::default(),
        MemStack::new(&mut mem),
    )
    .unwrap();

    let perm = PermRef::new_checked(&perm, &perm_inv, dim);
    let (fwd, _inv) = perm.arrays();

    // ----- 2. Build the permuted symbolic CSC pattern -----
    let mut cols = vec![Vec::<usize>::new(); dim];

    for t in &triplets {
        let mut ip = fwd[t.row];
        let mut jp = fwd[t.col];
        if ip > jp {
            std::mem::swap(&mut ip, &mut jp);
        }
        cols[jp].push(ip);
    }

    // col_ptrs + row_indices
    let mut col_ptrs = vec![0usize];
    for c in &cols {
        col_ptrs.push(col_ptrs.last().unwrap() + c.len());
    }

    let mut row_indices = Vec::new();
    for c in &mut cols {
        c.sort_unstable();
        row_indices.extend(c.iter().copied());
    }

    let nnz_perm = row_indices.len();

    // ----- 3. Build value_pos lookup -----
    let mut value_pos = vec![HashMap::new(); dim];
    for jp in 0..dim {
        for idx in col_ptrs[jp]..col_ptrs[jp + 1] {
            let ip = row_indices[idx];
            value_pos[jp].insert(ip, idx);
        }
    }

    // ----- 4. Allocate values -----
    let mut values = vec![0.0f64; nnz_perm];

    // ----- 5. Direct insertion helper -----
    fn insert_direct(
        fwd: &[usize],
        i: usize,
        j: usize,
        val: f64,
        pos: &Vec<HashMap<usize, usize>>,
        values: &mut [f64],
    ) {
        let mut ip = fwd[i];
        let mut jp = fwd[j];
        if ip > jp {
            std::mem::swap(&mut ip, &mut jp);
        }
        let idx = pos[jp][&ip];
        values[idx] = val;
    }

    // Insert all matrix entries
    for t in &triplets {
        insert_direct(fwd, t.row, t.col, t.val, &value_pos, &mut values);
    }

    // ----- 6. Build actual permuted matrix -----
    let A_perm = SparseColMat::new(
        unsafe { SymbolicSparseColMat::new_unchecked(dim, dim, col_ptrs, None, row_indices) },
        values.clone(),
    );

    // ----- 7. Assertion: every value must match -----
    for t in &triplets {
        let mut ip = fwd[t.row];
        let mut jp = fwd[t.col];
        if ip > jp {
            std::mem::swap(&mut ip, &mut jp);
        }
        let idx = value_pos[jp][&ip];
        assert!(
            (values[idx] - t.val).abs() < 1e-12,
            "Incorrect direct insertion"
        );
    }
}
