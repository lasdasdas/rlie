#![allow(dead_code)]
extern crate nalgebra;
use nalgebra as na;


use crate::nalgebra_lie::generic_exp;
use crate::nalgebra_lie::generic_log;
use crate::nalgebra_lie::SSMatrix;

use crate::sophus::SqMatrixTraits;
use crate::sophus::MatrixTraits;
use crate::sophus::LieTypes;
use crate::sophus::LieCommonS;
use crate::sophus::LieCommon;


impl<const M: usize> SqMatrixTraits<SSMatrix<f64, M>> for SSMatrix<f64, M> {
    fn exp_t(self) -> SSMatrix<f64, M> {
        return generic_exp(self);
    }

    fn inv(self) -> SSMatrix<f64, M> {
        return self.try_inverse().unwrap();
    }

    fn log(self) -> SSMatrix<f64, M> {
        return generic_log(self);
    }
}

impl<const M: usize, const N: usize> MatrixTraits<na::SMatrix<f64, M, N>>
    for na::SMatrix<f64, M, N>
{
    fn identity() -> na::SMatrix<f64, M, N> {
        return na::SMatrix::<f64, M, N>::identity();
    }

    fn zeros() -> na::SMatrix<f64, M, N> {
        return na::SMatrix::<f64, M, N>::zeros();
    }
}

#[derive(Default)]
pub struct SE3 {
    pub data: na::SMatrix<f64, 6, 1>,
}

impl LieTypes for SE3 {
    type Xtype = SSMatrix<f64, 4>;
    type Thattype = SSMatrix<f64, 4>;
    type Ttype = na::SMatrix<f64, 6, 1>;
    type Pttype = na::SMatrix<f64, 4, 4>;
}

pub struct SO<const N: usize> {
    pub data: na::SMatrix<f64, N, 1>,
}

impl LieCommonS for SE3 {
    fn get(&self) -> Self::Ttype {
        self.data
    }

    fn hat(a: Self::Ttype) -> Self::Thattype {
        return Self::Thattype::new(
            0.0, -a[2], a[1], a[3], a[2], 0.0, -a[0], a[4], -a[1], a[0], 0.0, a[5], 0.0, 0.0, 0.0,
            0.0,
        );
    }

    fn vee(a: Self::Thattype) -> Self::Ttype {
        return Self::Ttype::new(
            a[(1, 2)],
            a[(2, 0)],
            a[(1, 0)],
            a[(3, 0)],
            a[(3, 1)],
            a[(3, 2)],
        );
    }
    fn set(&mut self, a: Self::Ttype) -> () {
        self.data = a;
    }
}
impl LieCommon for SE3 {}


