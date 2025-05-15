#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
use nalgebra as na;

//use rand::Rng;
//use rand::distributions::{Normal, Distribution};
// use rand::prelude::*;
// use rand_distr::{Distribution, Normal};

use crate::nalgebra_lie::lie::*;
use crate::sophus::sophus_base::*;
use crate::sophus_na::utils::eq;

#[derive(Default, PartialEq, Copy, Clone)]
pub struct SO3 {
    pub data: na::SMatrix<f64, 3, 1>,
}

impl LieTypes for SO3 {
    type Xtype = SSMatrix<f64, 3>;
    type Thattype = SSMatrix<f64, 3>;
    type Ttype = na::SMatrix<f64, 3, 1>;

    type Pttype = na::SMatrix<f64, 3, 1>; // {2.1, -0.14, 0.0, 1.0}
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<3>, na::VecStorage<f64, na::Dyn, na::Const<3>>>;

    type Adjtype = na::SMatrix<f64, 3, 3>;
    const TSIZE: usize = 3;

    fn get(&self) -> Self::Ttype {
        self.data
    }

    fn hat(a: &Self::Ttype) -> Self::Thattype {
        Self::Thattype::new(
            0.0, -a[2], a[1], //
            a[2], 0.0, -a[0], //
            -a[1], a[0], 0.0, //
        )
    }

    fn vee(a: &Self::Thattype) -> Self::Ttype {
        Self::Ttype::new(a[(2, 1)], a[(0, 2)], a[(1, 0)])
    }

    fn set(&mut self, a: Self::Ttype) {
        self.data = a;
    }
}

impl SO3 {
    pub fn get_rotation(&self) -> na::SMatrix<f64, 3, 3> {
        self.get_x().fixed_view::<3, 3>(0, 0).into()
    }
}

impl LieCommon for SO3 {}

#[cfg(test)]
mod tests {
    //use crate::sophus_na::SO3;3
    use super::*;

    #[test]
    fn veehat() {
        let mut X = SO3 {
            data: [0.0, 0.0, 2.0].into(),
        };
        assert_eq!(X.data, SO3::vee(&SO3::hat(&X.data)));
        X.data = [0.0, 0.0, 2.0].into();
        assert_eq!(X.data, SO3::vee(&SO3::hat(&X.data)));

        X.data = [0.0, 1.0, 2.0].into();
        assert_eq!(X.data, SO3::vee(&SO3::hat(&X.data)));

        X.data = [1.0, 2.1, 2.0].into();
        assert_eq!(X.data, SO3::vee(&SO3::hat(&X.data)));
    }
    #[test]
    fn pmlr() {
        let X = SO3 {
            data: [0.0, 0.0, 2.0].into(),
        };

        let Y = SO3 {
            data: [0.0, 0.0, 2.0].into(),
        };

        let tau_x = SO3::right_minus(&Y.get_x(), &X.get_x());
        let tau_eps = SO3::left_minus(&Y.get_x(), &X.get_x());

        let Y2 = SO3::right_plus(&X.get_x(), &tau_x);
        let Y3 = SO3::left_plus(&tau_eps, &X.get_x());

        assert!(eq(Y2, Y.get_x(), 1e-6));
        assert!(eq(Y3, Y.get_x(), 1e-6));
    }

    #[test]
    fn logexp_test() {
        let mut X = SO3 {
            data: [1.0, 1.0, 2.0].into(),
        };
        println!("{}", X.data);
        println!("{}", SO3::Log(&SO3::Exp(&X.get_t())));

        assert!(eq(X.get_t(), SO3::Log(&SO3::Exp(&X.get_t())), 1e-6));

        X.data = [1.0, 2.0, 2.0].into();
        assert!(eq(X.get_t(), SO3::Log(&SO3::Exp(&X.get_t())), 1e-6));
    }

    #[test]
    fn adjtest() {
        let X = SO3 {
            data: [0.0, 0.0, 2.0].into(),
        };

        let Y = SO3 {
            data: [0.0, 0.0, 2.0].into(),
        };

        let adj = X.adjoint_matrix();

        let tau_eps = SO3::left_minus(&Y.get_x(), &X.get_x());
        let tau_x = SO3::right_minus(&Y.get_x(), &X.get_x());

        let tau_eps2 = adj.transpose() * tau_x;

        assert!(eq(tau_eps2, tau_eps, 1e6));
    }

    #[test]
    fn sanitycheck() {
        let X = SO3 {
            data: [1.0, 2.0, 3.0].into(),
        };

        let _XporXinv = X.get_x() * X.get_x().inv();

        let Y = SO3 {
            data: [0.0, 0.0, 2.0].into(),
        };

        let adj = X.adjoint_matrix();

        let tau_eps = SO3::left_minus(&Y.get_x(), &X.get_x());
        let tau_x = SO3::right_minus(&Y.get_x(), &X.get_x());

        let tau_eps2 = adj.transpose() * tau_x;

        assert!(eq(tau_eps2, tau_eps, 1e6));
    }
}
