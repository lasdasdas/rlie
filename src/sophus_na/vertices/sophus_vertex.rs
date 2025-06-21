#![allow(dead_code)]
#![allow(non_snake_case)]

use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::sophus::sophus_base::{LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus_na::lie_types::quat::Quaternion;
use crate::sophus_na::lie_types::se3::SE3;

use super::super::utils::{CastAsAny, svec_to_dvec};

#[derive(Default, PartialEq, Clone)]
pub struct BaseVertex<T, const OSIZE: usize, const USIZE: usize, MarkerT: Clone> {
    pub data: T,
    pub optimizable: bool,
    _pd: PhantomData<MarkerT>,
}
pub trait UnderlyingFromFloats<const USIZE: usize>: Sized {
    fn underlying_from_floats(d: &[f64; USIZE]) -> Self {
        unimplemented!()
    }
}

impl<T: 'static + Clone, const OSIZE: usize, const USIZE: usize, MarkerT: Clone + 'static>
    BaseVertex<T, OSIZE, USIZE, MarkerT>
{
    pub fn new(d: T, o: bool) -> Self {
        Self {
            data: d,
            optimizable: o,
            _pd: PhantomData,
        }
    }
}

pub trait VertexTrait: CastAsAny + BoxCopy {
    fn get_optim_size(&self) -> usize;
    fn is_optimizable(&self) -> bool;
    fn optimizable(&mut self, optimizable: bool);
    fn delta_update(&mut self, d: &na::DVector<f64>);
    fn print(&self);
    //fn T_from_float([f64]);
    // fn set(&mut self, d: &na::DVector<f64>);
}

pub trait BoxCopy {
    fn clone_as_box(&self) -> Box<dyn VertexTrait>;
}

impl Clone for Box<dyn VertexTrait> {
    fn clone(&self) -> Self {
        (*self).clone_as_box()
    }
}

impl<T> BoxCopy for T
where
    T: Clone + VertexTrait + 'static,
{
    fn clone_as_box(&self) -> Box<dyn VertexTrait> {
        Box::new(self.clone())
    }
}

// Blanket euclidean implementation
impl<const OSIZE: usize, const USIZE: usize, MarkerT: 'static + Clone> VertexTrait
    for BaseVertex<na::SVector<f64, OSIZE>, OSIZE, USIZE, MarkerT>
{
    fn get_optim_size(&self) -> usize {
        // x y theta
        OSIZE
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn delta_update(&mut self, d: &na::DVector<f64>) {
        self.data += d;
    }
    fn print(&self) {
        println!("{}", self.data);
    }
    // fn set(&mut self, d: &na::DVector<f64>) {
    //     self.data.copy_from(d);
    // }
    // fn get(&self) -> na::DVector<f64> {
    //     svec_to_dvec(&self.data)
    // }
}

// Implemntation where storage type is of LieTypes generic
// SVector of any size where the vector respresents the DOF
impl<T, const OSIZE: usize, const USIZE: usize, MarkerT, const M: usize> VertexTrait
    for BaseVertex<T, OSIZE, USIZE, MarkerT>
where
    T: LieTypes<
            Ttype = na::SMatrix<f64, OSIZE, 1>,
            Pttype = na::SMatrix<f64, M, 1>,
            Ptarrtype = na::Matrix<
                f64,
                na::Dyn,
                na::Const<M>,
                na::VecStorage<f64, na::Dyn, na::Const<M>>,
            >,
            Thattype = na::SMatrix<f64, M, M>,
            Xtype = na::SMatrix<f64, M, M>,
            Adjtype = na::SMatrix<f64, OSIZE, OSIZE>,
        > + LieCommon
        + UnderlyingFromFloats<USIZE>
        + LieJacobianTrait
        + Clone
        + 'static,
    MarkerT: 'static + Clone,
{
    fn get_optim_size(&self) -> usize {
        OSIZE
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    // fn set(&mut self, d: &na::DVector<f64>) {
    //     // Copy into a static matrix of know size
    //     let a = na::SMatrix::<f64, OSIZE, 1>::from_iterator_generic(
    //         na::Const::<OSIZE>,
    //         na::Const::<1>,
    //         d.iter().copied(),
    //     );
    //     self.data.set(a);
    // }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        let deltastatic = delta.fixed_view::<OSIZE, 1>(0, 0);
        self.data.delta_update(&deltastatic.into());
    }
    fn print(&self) {
        self.data.print();
    }
    // fn get(&self) -> na::DVector<f64> {
    //     svec_to_dvec(&self.data.get())
    // }
}

//
// ------------------ CUSTOM IMPLEMENTATIONS ------------------
//

#[derive(Default, PartialEq, Clone)]
pub struct PointXYZVertexMarker;
pub type PointXYZVertex = BaseVertex<na::SMatrix<f64, 3, 1>, 3, 3, PointXYZVertexMarker>;

#[derive(Default, PartialEq, Clone)]
pub struct Point2dVertexMarker;
pub type PointXYVertex = BaseVertex<na::SMatrix<f64, 2, 1>, 2, 2, Point2dVertexMarker>;

//I can use the class on itself as a marker because this will be
//the only Vertex that implements this, I am not using generic storage na::SMatrix
impl UnderlyingFromFloats<7> for SE3 {
    fn underlying_from_floats(d: &[f64; 7]) -> SE3 {
        unimplemented!();
    }
}
impl<const M: usize> UnderlyingFromFloats<M> for na::SMatrix<f64, M, 1> {
    fn underlying_from_floats(d: &[f64; M]) -> na::SMatrix<f64, M, 1> {
        na::SMatrix::<f64, M, 1>::from_iterator(d.iter().cloned())
    }
}
pub type SE3Vertex = BaseVertex<SE3, 6, 7, SE3>;
pub type QuaternionVertex = BaseVertex<Quaternion, 6, 4, Quaternion>;
