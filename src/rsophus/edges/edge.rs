#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unreachable_code)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::rsophus::lie_types::lie::{LieTrait, MatrixTrait, SqMatrixTrait, ToDMatrix, Wrapper};
use crate::rsophus::utils::CastAsAny;
use crate::rsophus::vertices::vertex::VertexTrait;

use crate::assert_is_symetric_d;
use crate::assert_non_zero;
pub trait NewTupleJacobians {
    fn new_empty() -> Self;
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64>;
}

pub type DSMatrix<T, R, C> = na::Matrix<T, R, C, na::Owned<T, R, C>>;

pub trait IsWrapper: MatrixTrait {}

impl<T, M, const LFT: usize> IsWrapper for Wrapper<T, M, LFT> where Self: MatrixTrait {}

//TODO add macro
impl<T1> NewTupleJacobians for (T1,)
where
    T1: ToDMatrix + IsWrapper,
{
    fn new_empty() -> Self {
        (T1::zeros(),)
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        match idx {
            0 => self.0.to_dmv(),
            _ => panic!("Called out of range in get_jacobian"),
        }
    }
}

impl<T1, T2> NewTupleJacobians for (T1, T2)
where
    T1: ToDMatrix + IsWrapper,
    T2: ToDMatrix + IsWrapper,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        match idx {
            0 => self.0.to_dmv(),
            1 => self.1.to_dmv(),
            _ => panic!("Called out of range in get_jacobian"),
        }
    }
}

#[derive(Clone)]
pub struct BaseEdge<
    T: Copy,
    I: Copy,
    const V: usize,
    J: Copy + NewTupleJacobians,
    ImplMarkerT: Copy,
> {
    pub data: T,
    info_m: I,
    pub vertices: [usize; V],
    pub jacobians: J,
    _pd1: PhantomData<ImplMarkerT>,
}

impl<T: Copy, I: Copy, const V: usize, ImplMarkerT: Copy, J: Copy + NewTupleJacobians>
    BaseEdge<T, I, V, J, ImplMarkerT>
{
    pub fn new(d: T, v: [usize; V], info: I) -> Self {
        Self {
            data: d,
            info_m: info,
            vertices: v,
            jacobians: <J as NewTupleJacobians>::new_empty(),
            _pd1: PhantomData,
        }
    }
}

// EdgeTraitBase has:
// 1. Implementation of functions that will used as generic outside of VertexTrait
// 2. Conversions to dyn EdgeTraitBase to perform dynamic dispatch

pub trait BoxCopyEdge {
    fn clone_as_box_edge(&self) -> Box<dyn EdgeTrait>;
}

impl<T> BoxCopyEdge for T
where
    T: Clone + EdgeTrait,
{
    fn clone_as_box_edge(&self) -> Box<dyn EdgeTrait> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn EdgeTrait> {
    fn clone(&self) -> Self {
        self.clone_as_box_edge()
    }
}

pub trait EdgeTraitBase: Any + CastAsAny {
    fn get_vertices(&self) -> Vec<usize>;
    fn get_vertices_size(&self) -> usize;
    fn get_residual_size(&self) -> usize;
    fn get_info(&self) -> na::DMatrixView<'_, f64>;
    fn get_info_sqrt(&self) -> na::DMatrix<f64>;
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64>;
    fn get_hessian(&self) -> na::DMatrix<f64>;
}

use nalgebra::{Matrix, Scalar};

// Blanket implementation for any LieType with underlying square SMatrix types
// No need to have special impls as these are meant to be struct
// properties.
impl<T, LieType, Info, J, const M: usize, const V: usize, ImplMarkerT> EdgeTraitBase
    for BaseEdge<Wrapper<T, LieType, M>, Info, V, J, ImplMarkerT>
where
    LieType: LieTrait + Copy + 'static,
    T: Copy + 'static,
    J: Copy + 'static + NewTupleJacobians,
    Info: ToDMatrix + SqMatrixTrait + Copy + 'static,
    ImplMarkerT: 'static + Copy,
{
    fn get_hessian(&self) -> na::DMatrix<f64> {
        dbg!("get hessian call 2");
        let info = self.get_info(); // Measurement Information Matrix (Omega)
        //
        assert_non_zero!(info);
        let n_res = self.get_residual_size();

        // 1. Determine total dimension of all connected vertices
        let mut total_dim = 0;
        let mut dims = Vec::with_capacity(V);
        for i in 0..V {
            let dim = self.get_jacobian(i).ncols();
            println!("Jacobian {} cols: {}", i, self.get_jacobian(i).ncols());
            dims.push(dim);
            total_dim += dim;
        }

        // 2. Build the full Hessian matrix H = J^T * Omega * J
        let mut hessian = na::DMatrix::zeros(total_dim, total_dim);

        let mut row_offset = 0;
        for i in 0..V {
            let ji = self.get_jacobian(i);
            assert_non_zero!(ji);
            // dbg!(ji.into_owned());
            let row_dim = dims[i];

            let mut col_offset = 0;
            for j in 0..V {
                let jj = self.get_jacobian(j);
                let col_dim = dims[j];

                // Block H_ij = Ji^T * Omega * Jj
                // We use Ji.transpose() * (Omega * Jj)
                let block = ji.transpose() * (&info * &jj);

                hessian
                    .slice_mut((row_offset, col_offset), (row_dim, col_dim))
                    .copy_from(&block);

                col_offset += col_dim;
            }
            row_offset += row_dim;
        }
        println!("HESSIAN!!-----------{}", hessian);

        hessian
    }

    fn get_vertices_size(&self) -> usize {
        V
    }
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices.to_vec()
    }
    fn get_residual_size(&self) -> usize {
        //TODO not ideal
        Info::nrows()
    }
    fn get_info(&self) -> na::DMatrixView<'_, f64> {
        println!("fisrt get info");
        self.info_m.to_dmv()
    }
    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        self.info_m.sq_root().to_dm()
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        self.jacobians.get_jacobian(idx)
    }
}

// EdgeTrait will be implemented with different impl traits.
// Only get_jacobians and get_residuals are mandatory
pub trait EdgeTrait: EdgeTraitBase + BoxCopyEdge + Send + Sync {
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]);
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;

    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        assert_is_symetric_d!(&self.get_info());
        self.get_info() * self.get_residual(v)
    }

    fn get_b_vec(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        // 1. Get the weighted residual: Ω * r
        // Shape: (ErrorDim x 1)
        let omega_r = self.get_residual_i(v);

        // 2. Calculate the total Degrees of Freedom (DoF)
        let total_dof: usize = v.iter().map(|vertex| vertex.get_optim_size()).sum();
        let mut b = na::DVector::zeros(total_dof);

        // 3. Project the residual: b = -J^T * (Ω * r)
        let mut offset = 0;
        for i in 0..v.len() {
            let jacobian_i = self.get_jacobian(i); // Expected shape: (ErrorDim x dim_i)
            let dim_i = v[i].get_optim_size();

            // Extract the specific segment of b we are filling
            let mut b_segment = b.rows_mut(offset, dim_i);

            // Perform: b_segment = -1.0 * J_i^T * omega_r
            // .gemv (General Matrix-Vector) is more memory efficient than creating b_i
            println!("b_segment rows: {}", b_segment.nrows());
            println!(
                "Jacobian rows: {}, cols: {}",
                jacobian_i.nrows(),
                jacobian_i.ncols()
            );
            println!("omega_r rows: {}", omega_r.nrows());
            b_segment.gemv(-1.0, &jacobian_i.transpose(), &omega_r, 0.0);

            offset += dim_i;
        }

        b
    }
}
