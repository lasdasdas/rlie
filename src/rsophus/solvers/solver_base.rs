#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::linalg::solvers::{Solve, SolveLstsq};
use faer::perm::Own;
use faer::perm::generic::Perm;
use faer::sparse::SparseColMat;
use faer::sparse::SymbolicSparseColMat;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::simplicial::SymbolicSimplicialCholesky;
use faer::sparse::linalg::cholesky::*;
use nalgebra as na;
extern crate nalgebra;

use std::collections::BTreeSet;
// use nalgebra as na;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;

use crate::assert_no_nan;
use crate::rsophus::edges::rsophus_edge::EdgeTrait;
use crate::rsophus::vertices::rsophus_vertex::VertexTrait;
use std::ops::Range;

#[derive(Default)]
pub struct SolverBase {
    pub edges: BTreeMap<usize, Box<dyn EdgeTrait>>,
    pub vertices: BTreeMap<usize, Box<dyn VertexTrait>>,
    pub spmat: SparsityMatrix,
}

#[derive(Default, Clone, Debug)]
pub struct SparsityMap {
    pub col_index: Vec<usize>,
    pub row_index: Vec<usize>,
    pub ncols: usize,
    pub nrows: usize,
}

#[derive(Default)]
pub struct SparsityMatrix {
    pub spmat_faer: Option<SparseColMat<usize, f64>>,
    pub spmat_faer_perm: Option<SparseColMat<usize, f64>>,
    pub neg_grad: na::DVector<f64>,
    pub sym_cho: Option<SymbolicSimplicialCholesky<usize>>,
    pub sparsity_map: Option<SparsityMap>,
    pub perm: Option<faer::perm::Perm<usize>>,
}

impl SparsityMap {
    pub fn get_value_index_k(&self, i: usize, j: usize) -> Option<usize> {
        let col_ptrs = &self.col_index;
        let row_indices = &self.row_index;

        let col_start = col_ptrs[j];
        let col_end = col_ptrs[j + 1];

        let search_range = Range {
            start: col_start,
            end: col_end,
        };

        search_range.into_iter().find(|&k| row_indices[k] == i)
        // .expect(
        //     "Address not found in SparsityMap. This element should be structurally non-zero.",
        // )
    }
}

impl SparsityMatrix {
    pub fn solve(&mut self) {
        let dm_nrows = self.neg_grad.nrows();
        let dm_faer =
            faer::MatMut::from_column_major_slice_mut(self.neg_grad.as_mut_slice(), dm_nrows, 1);
        let hessian = self.spmat_faer.as_mut().unwrap();

        hessian
            .sp_cholesky(faer::Side::Lower)
            .unwrap()
            // .solve_in_place_with_conj(faer::Conj::No, dm.as_mat_mut());
            .solve_in_place(dm_faer);
    }

    pub fn solve2(&mut self) {
        let dm_nrows = self.neg_grad.nrows();
        let dim = dm_nrows;
        let mut dm_faer =
            faer::MatMut::from_column_major_slice_mut(self.neg_grad.as_mut_slice(), dm_nrows, 1);

        let symbolic = self.sym_cho.as_ref().unwrap();

        let spmat_faer = self.spmat_faer.as_ref().unwrap();
        // let spmat_faer_perm = self.spmat_faer_perm.as_ref().unwrap();

        let mut L_values = Vec::new();
        L_values.try_reserve_exact(symbolic.len_val()).unwrap();
        L_values.resize(symbolic.len_val(), 0.0f64);

        // let mut L_values = self.spmat_faer.as_mut().unwrap().val_mut().to_vec();

        let A_nnz = L_values.len();

        dbg!(dim);
        dbg!(A_nnz);
        // dbg!(spmat_faer);
        let spmat_faer_perm = {
            let mut A_perm_col_ptrs = Vec::new();
            let mut A_perm_row_indices = Vec::new();
            let mut A_perm_values = Vec::new();

            A_perm_col_ptrs.try_reserve_exact(dim + 1).unwrap();
            A_perm_col_ptrs.resize(dim + 1, 0usize);
            A_perm_row_indices.try_reserve_exact(A_nnz).unwrap();
            A_perm_row_indices.resize(A_nnz, 0usize);
            A_perm_values.try_reserve_exact(A_nnz).unwrap();
            A_perm_values.resize(A_nnz, 0.0f64);

            let mut mem = MemBuffer::try_new(faer::sparse::utils::permute_self_adjoint_scratch::<
                usize,
            >(dim))
            .unwrap();
            faer::sparse::utils::permute_self_adjoint_to_unsorted(
                &mut A_perm_values,
                &mut A_perm_col_ptrs,
                &mut A_perm_row_indices,
                spmat_faer.as_ref(),
                self.perm.as_ref().unwrap().as_ref(),
                faer::Side::Lower,
                faer::Side::Upper,
                MemStack::new(&mut mem),
            );

            SparseColMat::<usize, f64>::new(
                unsafe {
                    SymbolicSparseColMat::new_unchecked(
                        dim,
                        dim,
                        A_perm_col_ptrs,
                        None,
                        A_perm_row_indices,
                    )
                },
                A_perm_values,
            )
        };

        // numerical factorization
        let mut mem = MemBuffer::try_new(StackReq::all_of(&[
            simplicial::factorize_simplicial_numeric_llt_scratch::<usize, f64>(dim),
            simplicial::factorize_simplicial_numeric_ldlt_scratch::<usize, f64>(dim),
            faer::perm::permute_rows_in_place_scratch::<usize, f64>(dim, 1),
            symbolic.solve_in_place_scratch::<f64>(dim),
        ]))
        .unwrap();
        let stack = MemStack::new(&mut mem);

        // numerical llt factorization
        {
            let mut L_values = Vec::new();
            L_values.try_reserve_exact(symbolic.len_val()).unwrap();
            L_values.resize(symbolic.len_val(), 0.0f64);
            // dbg!(spmat_faer);

            match simplicial::factorize_simplicial_numeric_llt::<usize, f64>(
                &mut L_values,
                spmat_faer_perm.as_ref(),
                LltRegularization::default(),
                symbolic,
                stack,
            ) {
                Ok(_) => {}
                Err(err) => panic!("matrix is not positive definite: {err}"),
            };

            let llt = simplicial::SimplicialLltRef::<'_, usize, f64>::new(&symbolic, &L_values);

            // let mut sol = Vec::new();
            // sol.try_reserve_exact(dim).unwrap();
            // sol.resize(dim, 0.0f64);
            // let mut sol = faer::MatMut::from_column_major_slice_mut(&mut sol, dim, 1);
            //
            // sol.copy_from(rhs);
            //

            faer::perm::permute_rows_in_place(
                dm_faer.as_mut(),
                self.perm.as_ref().unwrap().as_ref(),
                stack,
            );
            let par = faer::Par::rayon(0);
            llt.solve_in_place_with_conj(faer::Conj::No, dm_faer.as_mut(), par, stack);
            llt.solve_in_place_with_conj(faer::Conj::No, dm_faer.as_mut(), par, stack);
            faer::perm::permute_rows_in_place(
                dm_faer.as_mut(),
                self.perm.as_ref().unwrap().as_ref().inverse(),
                stack,
            );
        }
    }

    pub fn new(spmap: SparsityMap) -> Self {
        let rows = spmap.nrows;
        let dim = spmap.nrows;
        let vec = spmap.new_val_vec();
        let symbolic_csc = spmap.to_faer_csc_symbolic();
        let spmat_faer = SparseColMat::new(symbolic_csc.clone(), vec.clone());
        let A_nnz = spmat_faer.compute_nnz();

        dbg!(symbolic_csc.as_ref().compute_nnz());

        // optional: fill reducing permutation
        let (perm, perm_inv) = {
            let mut perm = Vec::new();
            let mut perm_inv = Vec::new();
            perm.try_reserve_exact(dim).unwrap();
            perm_inv.try_reserve_exact(dim).unwrap();
            perm.resize(dim, 0usize);
            perm_inv.resize(dim, 0usize);

            let mut mem = MemBuffer::try_new(amd::order_scratch::<usize>(dim, A_nnz)).unwrap();
            amd::order(
                &mut perm,
                &mut perm_inv,
                spmat_faer.symbolic(),
                amd::Control::default(),
                MemStack::new(&mut mem),
            )
            .unwrap();

            (perm, perm_inv)
        };

        // dbg!(&spmat_faer);
        // panic!();

        let perm = unsafe {
            faer::perm::Perm::new_unchecked(perm.into_boxed_slice(), perm_inv.into_boxed_slice())
        };

        let spmat_faer_perm = {
            let mut A_perm_col_ptrs = Vec::new();
            let mut A_perm_row_indices = Vec::new();
            let mut A_perm_values = Vec::new();

            A_perm_col_ptrs.try_reserve_exact(dim + 1).unwrap();
            A_perm_col_ptrs.resize(dim + 1, 0usize);
            A_perm_row_indices.try_reserve_exact(A_nnz).unwrap();
            A_perm_row_indices.resize(A_nnz, 0usize);
            A_perm_values.try_reserve_exact(A_nnz).unwrap();
            A_perm_values.resize(A_nnz, 0.0f64);

            let mut mem = MemBuffer::try_new(faer::sparse::utils::permute_self_adjoint_scratch::<
                usize,
            >(dim))
            .unwrap();
            faer::sparse::utils::permute_self_adjoint_to_unsorted(
                &mut A_perm_values,
                &mut A_perm_col_ptrs,
                &mut A_perm_row_indices,
                spmat_faer.as_ref(),
                perm.as_ref(),
                faer::Side::Upper,
                faer::Side::Upper,
                MemStack::new(&mut mem),
            );

            SparseColMat::<usize, f64>::new(
                unsafe {
                    SymbolicSparseColMat::new_unchecked(
                        dim,
                        dim,
                        A_perm_col_ptrs,
                        None,
                        A_perm_row_indices,
                    )
                },
                A_perm_values,
            )
        };

        // symbolic analysis
        let symbolic = {
            let mut mem = MemBuffer::try_new(StackReq::any_of(&[
                simplicial::prefactorize_symbolic_cholesky_scratch::<usize>(dim, A_nnz),
                simplicial::factorize_simplicial_symbolic_cholesky_scratch::<usize>(dim),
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
                spmat_faer_perm.symbolic(),
                stack,
            );
            simplicial::factorize_simplicial_symbolic_cholesky(
                spmat_faer_perm.symbolic(),
                // SAFETY: `etree` was filled correctly by
                // `simplicial::prefactorize_symbolic_cholesky`.
                unsafe { simplicial::EliminationTreeRef::from_inner(&etree) },
                &col_counts,
                stack,
            )
            .unwrap()
        };

        SparsityMatrix {
            spmat_faer: Some(spmat_faer),
            spmat_faer_perm: Some(spmat_faer_perm),
            neg_grad: na::DVector::zeros(rows),
            sym_cho: Some(symbolic),
            sparsity_map: Some(spmap),
            perm: Some(perm.to_owned().clone()),
        }
    }

    pub fn reset_val(&mut self) {
        if let Some(spmat) = self.spmat_faer.as_mut() {
            let values_slice: &mut [f64] = spmat.val_mut();
            values_slice.fill(0.0);
        }
        self.neg_grad.fill(0.0);
    }

    pub fn insert_matrix(
        &mut self,
        offset: (usize, usize),
        size: (usize, usize),
        m: &na::DMatrix<f64>,
    ) {
        let spmap = self.sparsity_map.as_ref().unwrap();
        let val_mut = self.spmat_faer.as_mut().unwrap().val_mut();
        for i in 0..size.0 {
            let addr = spmap.get_value_index_k(offset.1, i + offset.0);
            if addr.is_some() {
                for j in 0..size.1 {
                    val_mut[addr.unwrap() + j] += m[(i, j)];
                }
            }
        }
    }
}

impl SparsityMap {
    pub fn from_btreeset(hm: BTreeSet<(usize, usize)>, cols: usize, rows: usize) -> Self {
        let mut row_i = Vec::<usize>::with_capacity(hm.len());
        let mut col_i = Vec::<usize>::with_capacity(cols + 1);
        col_i.push(0);
        let mut current_col = 0;

        for &(col, row) in hm.iter() {
            while current_col < col {
                col_i.push(row_i.len());
                current_col += 1;
            }
            row_i.push(row);
        }

        while current_col < cols {
            col_i.push(row_i.len());
            current_col += 1;
        }

        SparsityMap {
            col_index: col_i,
            row_index: row_i,
            ncols: cols,
            nrows: rows,
        }
    }

    pub fn to_faer_csc_symbolic(&self) -> SymbolicSparseColMat<usize> {
        SymbolicSparseColMat::<usize>::new_checked(
            self.nrows,
            self.ncols,
            self.col_index.clone(),
            None,
            self.row_index.clone(),
        )
    }

    pub fn new_val_vec(&self) -> Vec<f64> {
        // TODO check zero size
        debug_assert_eq!(
            self.col_index.last().copied().unwrap_or(0),
            self.row_index.len(),
            "col_index last must equal num vals"
        );
        vec![0.0; self.row_index.len()]
    }
}
pub trait SolverTraitsInterface {
    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize;
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize;
    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize;
    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize;
    // fn add_edge_i<T: EdgeTrait>(&mut self, i: usize, in_: T) -> usize;
    fn get_vertex_id(&self) -> usize;
    fn get_edge_id(&self) -> usize;
    fn get_edge_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait>;
    fn get_vertex_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn update_delta(&mut self, delta: &na::DVector<f64>);
    // fn get_x(&self) -> na::DVector<f64>;
    fn get_residual(&self) -> na::DVector<f64>;
    fn get_residual_i(&self) -> na::DVector<f64>;
    fn get_mahalobis(&self) -> f64;
    fn get_chi2(&self) -> f64;
    fn prune_graph_less_than(&mut self, max_vertex: usize);
}

impl SolverTraitsInterface for SolverBase {
    fn get_chi2(&self) -> f64 {
        let mut acc = 0.0;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec = self.query_vertices(&ii);
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();

            acc += (r.transpose() * i * r)[(0, 0)];
        }
        acc / 2.0
    }
    fn get_mahalobis(&self) -> f64 {
        let mut acc = 0.0;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec = self.query_vertices(&ii);
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();

            acc += (r.transpose() * i * r)[(0, 0)].sqrt();
        }
        acc
    }
    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.vertices.insert(i, in_);
        i
    }

    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        self.edges.insert(i, in_);
        i
    }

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
            vertex_map.insert(*_key, vertex_acc);
            vertex_acc += vertex.get_optim_size();
        }
        (vertex_map, vertex_acc)
    }
    fn update_delta(&mut self, delta: &na::DVector<f64>) {
        let (vertex_map, _vertex_acc) = self.get_vertex_map();

        for (_key, vertex) in self.vertices.iter_mut() {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(_key).unwrap();
            let vtx_size = vertex.get_optim_size();
            let mut curr = na::DVector::<f64>::zeros(vtx_size);
            curr.copy_from(&delta.view((*offset, 0), (vtx_size, 1)));
            assert_no_nan!(curr);
            vertex.delta_update(&curr);
        }
    }

    fn get_residual_i(&self) -> na::DVector<f64> {
        let (edge_map, edge_acc) = self.get_edge_map();
        let mut ret = na::DVector::<f64>::zeros(edge_acc);

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual_i(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.get(_key).unwrap();
            // ret.view_mut((*offset_edge, 0), residual.shape())
            //     .copy_from(&residual);

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        ret
    }

    fn get_residual(&self) -> na::DVector<f64> {
        let (edge_map, edge_acc) = self.get_edge_map();
        let mut ret = na::DVector::<f64>::zeros(edge_acc);

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.get(_key).unwrap();

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            assert!(v.norm() < 1e-2);
            v += residual;
        }
        ret
    }
    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        // TODO put prune in a function
        let num_vertices = 400;
        self.vertices.retain(|&key, _value| key < max_vertex);
        self.edges.retain(|&_key, value| {
            let ii = value.get_vertices();
            ii[0] < num_vertices && ii[1] < max_vertex
        });

        self.edges.retain(|&key, _value| key < max_vertex);
    }
}

impl SolverBase {
    pub fn faux_update_delta(
        &self,
        vertices: &mut BTreeMap<usize, Box<dyn VertexTrait>>,
        delta: &na::DVector<f64>,
    ) {
        let (vertex_map, _vertex_acc) = self.get_vertex_map();

        for (_key, vertex) in vertices.iter_mut() {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(_key).unwrap();
            let vtx_size = vertex.get_optim_size();
            let mut curr = na::DVector::<f64>::zeros(vtx_size);
            curr.copy_from(&delta.view((*offset, 0), (vtx_size, 1)));
            assert_no_nan!(curr);
            vertex.delta_update(&curr);
        }
    }

    pub fn faux_get_chi2(&self, vertices: &mut BTreeMap<usize, Box<dyn VertexTrait>>) -> f64 {
        let mut acc = 0.0;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec: Vec<&dyn VertexTrait> = ii
                .iter()
                .map(|x| vertices.get(x).unwrap().as_ref())
                .collect();
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();

            acc += (r.transpose() * i * r)[(0, 0)];
        }
        acc / 2.0
    }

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
        println!("Residual is: {}", self.get_residual().norm());
        println!("------------");
    }

    pub fn print_info_extra(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {}", n);
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        // println!("State vector is: {:.2}", self.get_x().transpose());
        println!("Residual is: {}", self.get_residual().norm());
        println!("------------");
        // for (_key, vertex) in self.vertices.iter() {
        //     println!("-------vxid: {_key}");
        //     vertex.print();
        // }
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            println!(
                "-------edge: {_key} from: {} to {} {}",
                edge.get_vertices()[0],
                edge.get_vertices()[1],
                edge.get_residual(&vvec).norm()
            );
        }
    }
}
