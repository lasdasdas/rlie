#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unreachable_code)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::lie::matrixsqroot;
// use crate::nalgebra_lie::lie::{matrixsqroot, matrixsqroot_pd};
use crate::rsophus::lie_types::rsophus_lie::{JacobianW, LieTrait, ManifoldW};
use crate::rsophus::lie_types::se2::*;
use crate::rsophus::utils::{CastAsAny, smatrix_to_dmatrix};
use crate::rsophus::vertices::rsophus_vertex::VertexTrait;

use crate::assert_is_symetric_d;

#[derive(Clone)]
pub struct BaseEdge<T: Copy, I: Copy, const V: usize, ImplMarkerT: Copy> {
    pub data: T,
    info_m: I,
    pub vertices: [usize; V],
    _pd1: PhantomData<ImplMarkerT>,
}

impl<T: Copy, I: Copy, const V: usize, ImplMarkerT: Copy> BaseEdge<T, I, V, ImplMarkerT> {
    pub const fn new(d: T, v: [usize; V], info: I) -> Self {
        Self {
            data: d,
            info_m: info,
            vertices: v,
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
    fn get_residual_size(&self) -> usize;
    fn get_info(&self) -> na::DMatrix<f64>;
    fn get_info_sqrt(&self) -> na::DMatrix<f64>;
}

// Blanket implementation for any LieType with underlying square SMatrix types
// No need to have special impls as these are meant to be struct
// properties.
impl<LieType, const S1: usize, const S2: usize, const V: usize, ImplMarkerT> EdgeTraitBase
    for BaseEdge<ManifoldW<LieType>, JacobianW<LieType>, V, ImplMarkerT>
where
    LieType: LieTrait<ManifoldT = na::SMatrix<f64, S1, S1>, JacobianT = na::SMatrix<f64, S2, S2>>
        + 'static
        + Copy,
    ImplMarkerT: 'static + Copy,
{
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices.to_vec()
    }
    fn get_residual_size(&self) -> usize {
        <LieType as LieTrait>::OSIZE
    }
    fn get_info(&self) -> na::DMatrix<f64> {
        smatrix_to_dmatrix(self.info_m.as_inner())
    }
    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        // TODO switch to PD impl
        smatrix_to_dmatrix(&matrixsqroot(self.info_m.as_inner()))
    }
}

impl<const V: usize, ImplMarkerT> EdgeTraitBase
    for BaseEdge<ManifoldW<SE2>, JacobianW<SE2>, V, ImplMarkerT>
where
    ImplMarkerT: 'static + Copy,
{
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices.to_vec()
    }
    fn get_residual_size(&self) -> usize {
        <SE2 as LieTrait>::OSIZE
    }
    fn get_info(&self) -> na::DMatrix<f64> {
        smatrix_to_dmatrix(self.info_m.as_inner())
    }
    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        // TODO switch to PD impl
        smatrix_to_dmatrix(&matrixsqroot(self.info_m.as_inner()))
    }
}

// EdgeTrait will be implemented with different impl traits.
// Only get_jacobians and get_residuals are mandatory
pub trait EdgeTrait: EdgeTraitBase + BoxCopyEdge {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>>;
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;
    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        assert_is_symetric_d!(&self.get_info());
        self.get_info() * self.get_residual(v)
    }
    // Equation 23 in g2o paper
    fn get_hessian_i(&self, _v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        unimplemented!("I am not sure about this:");
        // let js = self.get_jacobians(_v);
        // let i = self.get_info();
        // js.iter().map(|x| x.transpose() * &i * x).collect()
    }

    // Equation 23 in g2o paper
    fn get_hessian_r(&self, _v: &[&dyn VertexTrait]) -> Vec<na::DVector<f64>> {
        unimplemented!("I am not sure about this:");
    }
}
