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
    fn get_jacobian_shape(&self, idx: usize) -> (usize, usize);
    fn get_hessian_shape(&self, idx_from: usize, idx_to: usize) -> (usize, usize);
}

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
        self.info_m.to_dmv()
    }
    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        self.info_m.sq_root().to_dm()
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        self.jacobians.get_jacobian(idx)
    }

    fn get_jacobian_shape(&self, idx: usize) -> (usize, usize) {
        self.jacobians.get_jacobian(idx).shape()
    }

    fn get_hessian_shape(&self, idx_from: usize, idx_to: usize) -> (usize, usize) {
        let sh1 = self.jacobians.get_jacobian(idx_from).shape();
        let sh2 = self.jacobians.get_jacobian(idx_to).shape();
        assert!(sh1.1 == sh2.0);
        (sh1.0, sh2.1)
    }
}

// EdgeTrait will be implemented with different impl traits.
// Only get_jacobians and get_residuals are mandatory
pub trait EdgeTrait: EdgeTraitBase + BoxCopyEdge + Send + Sync {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>>;
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]);
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;
    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        assert_is_symetric_d!(&self.get_info());
        self.get_info() * self.get_residual(v)
    }
}
