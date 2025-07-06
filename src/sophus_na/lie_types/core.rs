#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::lie::{generic_exp, generic_log};
use crate::sophus::sophus_base::*;

// impl<T: LieTypes, const M: usize> LieAdjointTrait for T
// where
//     T: LieTypes<
//             Xtype = na::SMatrix<f64, M, M>,
//             Thattype = na::SMatrix<f64, M, M>,
//             Ttype = na::SMatrix<f64, M, 1>,
//             Adjtype = na::SMatrix<f64, M, M>,
//         >,
//     T: LieCommon,
// {
//     fn adjoint_matrix(&self) -> Self::Adjtype {
//         unimplemented!();
//         let mut adj_ret: Self::Adjtype = Self::Adjtype::zeros();
//
//         for i in 0..adj_ret.nrows() {
//             let mut v = Self::Ttype::zeros();
//             v[(i, 0)] = 1.0;
//
//             let vexp = <Self as LieCommon>::Exp(&v);
//
//             let x = self.get_x();
//
//             let tolog = x * vexp * x.try_inverse().unwrap();
//             let v2 = <Self as LieCommon>::Log(&tolog);
//
//             for j in 0..adj_ret.nrows() {
//                 adj_ret[(i, j)] = v2[(j, 0)];
//             }
//         }
//         adj_ret
//     }
// }
// First we will implement a blanket "numerical" implementation
// for square Xtypes and Xhat types i.e SO and SE
// that uses a numerical funciton for exp and log. This will offer:
// 1. A blanket implementation to bootstrap nex types
// 2. Reference for other implementations
pub struct NumericSqNa {}
impl<T: LieTypes, const M: usize> SqMatrixTrait<NumericSqNa, T::Xtype, T::Thattype> for T
where
    T: LieTypes<Xtype = na::SMatrix<f64, M, M>, Thattype = na::SMatrix<f64, M, M>>,
{
    fn log(a: &T::Xtype) -> T::Thattype {
        generic_log(a)
    }
    fn exp(a: &T::Thattype) -> T::Xtype {
        generic_exp(a)
    }
    fn inv(a: &T::Xtype) -> T::Xtype {
        a.try_inverse().unwrap()
    }

    fn identity() -> T::Xtype {
        na::SMatrix::<f64, M, M>::identity()
    }
}

// Implementation for quaternion composition:
pub struct QtnCompositionNa {}
impl<T: LieTypes> CompositionTrait<QtnCompositionNa, T::Xtype> for T
where
    T: LieTypes<Xtype = na::SMatrix<f64, 4, 1>, Thattype = na::SMatrix<f64, 3, 1>>,
{
    fn compose(a: &T::Xtype, b: &T::Xtype) -> T::Xtype {
        na::SMatrix::<f64, 4, 1>::new(
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], // w3
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2], // x3
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], // y3
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0], // z3
        )
    }
}

// Quaternion works very differently so, a brand new
// implementation is needed
pub struct QuaterionSqNa {}
impl<T: LieTypes> SqMatrixTrait<QuaterionSqNa, T::Xtype, T::Thattype> for T
where
    T: LieTypes<Xtype = na::SMatrix<f64, 4, 1>, Thattype = na::SMatrix<f64, 3, 1>>,
{
    // TODO: Is double cover needed here??
    //
    // TODO  Note from:
    // For small-angle quaternions, (105b) diverges. We then use the a truncated Taylor series
    // for the arctan() function, getting, (106)
    // implement maybe?
    //
    // This function is implemented on 105b of Quaternion
    // kinematics for the error-state Kalman filter
    // by Joan Sola
    fn log(a: &T::Xtype) -> T::Thattype {
        let a_doublecover = a * 1.0_f64.copysign(a[0]);
        let v = a_doublecover.fixed_view::<3, 1>(1, 0);
        let norm_v = v.norm();

        if norm_v < 1e-8 {
            na::SMatrix::<f64, 3, 1>::new(0.0, 0.0, 0.0)
        } else {
            let scale = norm_v.atan2(a_doublecover[0]);
            scale * v / norm_v
        }
    }
    fn exp(a: &T::Thattype) -> T::Xtype {
        let norm_v = a.norm();
        //TODO, what is a reasonable EPSILON?
        if norm_v < 1e-8 {
            Self::identity()
        } else {
            let scale = norm_v.sin() / norm_v;

            na::SMatrix::<f64, 4, 1>::new(norm_v.cos(), scale * a[0], scale * a[1], scale * a[2])
        }
    }
    fn inv(a: &T::Xtype) -> T::Xtype {
        na::SMatrix::<f64, 4, 1>::new(a[0], -a[1], -a[2], -a[3])
    }

    fn identity() -> T::Xtype {
        na::SMatrix::<f64, 4, 1>::new(1.0, 0.0, 0.0, 0.0)
    }
}

pub struct PtCompostitionQTM {}
impl<T: LieTypes> PtCompositionTrait<PtCompostitionQTM, T::Xtype, T::Pttype> for T
where
    T: LieTypes<Xtype = na::SMatrix<f64, 4, 1>, Pttype = na::SMatrix<f64, 4, 1>>,
{
    fn pt_compose(q: &T::Xtype, pt: &T::Pttype) -> T::Pttype {
        let qcc = T::Xtype::new(q[0], -q[1], -q[2], -q[3]);
        q * pt.transpose() * qcc
    }
}
