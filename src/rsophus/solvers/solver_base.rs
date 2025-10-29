#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]

use faer::perm::Own;
use faer::perm::generic::Perm;
use faer::sparse::SparseColMat;
use faer::sparse::SymbolicSparseColMat;
use nalgebra as na;
extern crate nalgebra;

use std::collections::BTreeSet;
// use nalgebra as na;
extern crate amd;
use std::collections::BTreeMap;
use std::rc::Rc;

use crate::assert_no_nan;
use crate::rsophus::edges::rsophus_edge::EdgeTrait;
use crate::rsophus::vertices::rsophus_vertex::VertexTrait;

#[derive(Clone, Default)]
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
type SparsityContainer = Rc<Option<SparsityMap>>;

#[derive(Default, Clone, Debug)]
pub struct SparsityMatrix {
    pub spmat_faer: Option<SparseColMat<usize, f64>>,
    pub neg_grad: na::DVector<f64>,
    pub perm: Option<Perm<Own<usize, usize>>>,
}

fn find_opt_perm(nrows: usize, col_ptr: &[usize], row_idx: &[usize]) -> Perm<Own<usize, usize>> {
    let ctl = amd::Control {
        dense: 1.0,
        aggressive: false,
    };
    let (p_vec, pinv_vec, _info) = amd::order(nrows, col_ptr, row_idx, &ctl).expect("failed amd");
    // 2. Convert Vec<usize> into Box<[usize]>
    let forward_box: Box<[usize]> = p_vec.into_boxed_slice();
    let inverse_box: Box<[usize]> = pinv_vec.into_boxed_slice();

    Perm::<Own<usize, usize>>::new_checked(forward_box, inverse_box, nrows)
}

impl SparsityMatrix {
    pub fn new(spmap: SparsityMap) -> Self {
        let rows = spmap.nrows;
        let vec = spmap.new_val_vec();
        let symbolic_csc = spmap.to_faer_csc_symbolic();

        let perm = find_opt_perm(spmap.nrows, &spmap.row_index, &spmap.col_index);
        SparsityMatrix {
            spmat_faer: Some(SparseColMat::new(symbolic_csc, vec)),
            neg_grad: na::DVector::zeros(rows),
            perm: Some(perm),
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
        if let Some(spmat) = self.spmat_faer.as_mut() {
            for i in 0..size.0 {
                for j in 0..size.1 {
                    if let Some(element) = spmat.get_mut(j + offset.1, i + offset.0) {
                        *element += m[(i, j)];
                    }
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
