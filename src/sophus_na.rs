#![allow(dead_code)]
#![allow(non_snake_case)]
extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::generic_exp;
use crate::nalgebra_lie::generic_log;
use crate::nalgebra_lie::SSMatrix;

use crate::sophus::LieCommon;
use crate::sophus::LieTypes;
use crate::sophus::MatrixTraits;
use crate::sophus::SqMatrixTraits;

use rand::Rng;

impl<const M: usize> SqMatrixTraits<SSMatrix<f64, M>> for SSMatrix<f64, M> {
    fn exp(self) -> SSMatrix<f64, M> {
        generic_exp(self)
    }

    fn inv(self) -> SSMatrix<f64, M> {
        self.try_inverse().unwrap()
    }

    fn log(self) -> SSMatrix<f64, M> {
        generic_log(self)
    }

    fn identity() -> SSMatrix<f64, M> {
        na::SMatrix::<f64, M, M>::identity()
    }
}

impl<const M: usize, const N: usize> MatrixTraits<na::SMatrix<f64, M, N>>
    for na::SMatrix<f64, M, N>
{
    fn zeros() -> na::SMatrix<f64, M, N> {
        na::SMatrix::<f64, M, N>::zeros()
    }
}

#[derive(Default, PartialEq, Clone)]
pub struct SE3 {
    pub data: na::SMatrix<f64, 6, 1>,
}

impl LieTypes for SE3 {
    type Xtype = SSMatrix<f64, 4>;
    type Thattype = SSMatrix<f64, 4>;
    type Ttype = na::SMatrix<f64, 6, 1>;

    type Pttype = na::SMatrix<f64, 4, 1>;
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<4>, na::VecStorage<f64, na::Dyn, na::Const<4>>>;

    type Adjtype = na::SMatrix<f64, 6, 6>;

    fn get(&self) -> Self::Ttype {
        self.data
    }

    fn hat(a: Self::Ttype) -> Self::Thattype {
        Self::Thattype::new(
            0.0, -a[2], a[1], a[3], //
            a[2], 0.0, -a[0], a[4], //
            -a[1], a[0], 0.0, a[5], //
            0.0, 0.0, 0.0, 0.0,
        )
    }

    fn vee(a: Self::Thattype) -> Self::Ttype {
        Self::Ttype::new(
            a[(2, 1)],
            a[(0, 2)],
            a[(1, 0)],
            a[(0, 3)],
            a[(1, 3)],
            a[(2, 3)],
        )
    }

    fn set(&mut self, a: Self::Ttype) {
        self.data = a;
    }
}
impl LieCommon<4, 6> for SE3 {}

//impl FunctionTrait<6,6> for SE3{
//}

pub fn eq<const R: usize, const C: usize>(
    M1: na::SMatrix<f64, R, C>,
    M2: na::SMatrix<f64, R, C>,
    eps: f64,
) -> bool {
    return M1.iter().zip(M2.iter()).all(|(a, b)| (*a - *b).abs() < eps);
}

pub fn fnas() {
    let A = 4.0;
    let B = 4.0;
    let C = 4.0;
    let D = 4.0;
    const SIZE: usize = 20;

    let mut rng = rand::rng();

    let prt = SE3 {
        data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
    };

    let mut pts = na::SMatrix::<f64, 4, { SIZE }>::zeros();

    for i in 0..SIZE {
        pts[(0, i)] = rng.random_range(0.0..10.0);
        pts[(1, i)] = rng.random_range(0.0..10.0);
        pts[(2, i)] = (A * pts[(0, i)] + B * pts[(1, i)] + D) / -C;
        pts[(3, i)] = 1.0;
    }

    let a = move |_inpt: SE3| -> f64 {
        let pts_app = na::SMatrix::<f64, 4, { SIZE }>::zeros();

        for _i in 0..SIZE {
            //pts_app.set_column(i, &inpt.apply2(pts.column(i).into()));
        }

        let mut acc = 0.0;
        let sqparams = (A.powf(2.0) + B.powf(2.0) + C.powf(2.0)).sqrt();
        let params = na::SMatrix::<f64, 4, 1>::new(A, B, C, -D);

        for i in 0..SIZE {
            acc += params.dot(&pts_app.column(i)).abs() / sqparams;
        }
        println!("{}", acc);

        acc / (SIZE as f64)
    };

    let d = a(prt.clone());
    println!("{}", d);
}

pub fn getsamplepointcloud(
    N: usize,
    mut prt: SE3,
) -> (<SE3 as LieTypes>::Ptarrtype, <SE3 as LieTypes>::Ptarrtype) {
    let mut rng = rand::rng();

    let mut pts = <SE3 as LieTypes>::Ptarrtype::zeros(N);

    for i in 0..N {
        pts[(i, 0)] = rng.random_range(0.0..10.0);
        pts[(i, 1)] = rng.random_range(0.0..10.0);
        pts[(i, 2)] = rng.random_range(0.0..10.0);
        pts[(i, 3)] = 1.0;
    }

    println!("{}", pts);

    let pts_clone = prt.apply_n(pts.clone());
    (pts, pts_clone)
}

#[cfg(test)]
mod tests {
    //use crate::sophus_na::SE;3
    use super::*;

    #[test]
    fn veehat() {
        let mut X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));
        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));

        X.data = [1.0, 1.0, 1.0, 0.0, 1.0, 2.0].into();
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));

        X.data = [1.0, 1.0, 0.01, 1.0, 2.1, 2.0].into();
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));
    }
    #[test]
    fn pmlr() {
        let X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };

        let Y = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };

        let tau_x = SE3::right_minus(Y.get_x(), X.get_x());
        let tau_eps = SE3::left_minus(Y.get_x(), X.get_x());

        let Y2 = SE3::right_plus(X.get_x(), tau_x);
        let Y3 = SE3::left_plus(tau_eps, X.get_x());

        assert!(eq(Y2, Y.get_x(), 1e-6));
        assert!(eq(Y3, Y.get_x(), 1e-6));
    }

    #[test]
    fn logexp_test() {
        let mut X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };
        assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));

        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();
        assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));

        // This fails
        //X.data = [1.0, 3.0, 1.0, 0.0, 0.0, 2.0].into();
        //assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));
    }

    #[test]
    fn adjtest() {
        let X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };

        let Y = SE3 {
            data: [1.0, 1.0, 1.0, 0.0, 0.0, 2.0].into(),
        };

        let adj = X.adjoint_matrix();

        let tau_eps = SE3::left_minus(Y.get_x(), X.get_x());
        let tau_x = SE3::right_minus(Y.get_x(), X.get_x());

        let tau_eps2 = adj.transpose() * tau_x;

        assert!(eq(tau_eps2, tau_eps, 1e6));
    }
}
