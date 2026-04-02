#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

pub type OMatrixf<T, const M: usize, const N: usize> = na::OMatrix<T, na::Const<M>, na::Const<N>>;
pub type OVectorf<T, const M: usize> = na::OMatrix<T, na::Const<M>, na::Const<1>>;
