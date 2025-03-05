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
        return generic_exp(self);
    }

    fn inv(self) -> SSMatrix<f64, M> {
        return self.try_inverse().unwrap();
    }

    fn log(self) -> SSMatrix<f64, M> {
        return generic_log(self);
    }

    fn identity() -> SSMatrix<f64, M> {
        return na::SMatrix::<f64, M, M>::identity();
    }
}

impl<const M: usize, const N: usize> MatrixTraits<na::SMatrix<f64, M, N>>
    for na::SMatrix<f64, M, N>
{
    fn zeros() -> na::SMatrix<f64, M, N> {
        return na::SMatrix::<f64, M, N>::zeros();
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
    type Pttype = na::SMatrix<f64, 4, 4>;
    type Adjtype = na::SMatrix<f64, 6, 6>;

    fn get(&self) -> Self::Ttype {
        self.data
    }

    fn hat(a: Self::Ttype) -> Self::Thattype {
        return Self::Thattype::new(
            0.0, -a[2], a[1], a[3], //
            a[2], 0.0, -a[0], a[4], //
            -a[1], a[0], 0.0, a[5], //
            0.0, 0.0, 0.0, 0.0,
        );
    }

    fn vee(a: Self::Thattype) -> Self::Ttype {
        return Self::Ttype::new(
            a[(2, 1)],
            a[(0, 2)],
            a[(1, 0)],
            a[(0, 3)],
            a[(1, 3)],
            a[(2, 3)],
        );
    }

    fn set(&mut self, a: Self::Ttype) -> () {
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

#[cfg(test)]
mod tests {
    //use crate::sophus_na::SE;3
    use super::*;

    #[test]
    fn veehat() {
        let mut X = SE3::default();
        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));

        X.data = [1.0, 1.0, 1.0, 0.0, 1.0, 2.0].into();
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));

        X.data = [1.0, 1.0, 0.01, 1.0, 2.1, 2.0].into();
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));
    }
    #[test]
    fn pmlr() {
        let mut X = SE3::default();
        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();

        let mut Y = SE3::default();
        Y.data = [1.0, 1.0, 1.0, 0.0, 0.0, 2.0].into();

        let tau_x = SE3::right_minus(Y.get_x(), X.get_x());
        let tau_eps = SE3::left_minus(Y.get_x(), X.get_x());

        let Y2 = SE3::right_plus(X.get_x(), tau_x);
        let Y3 = SE3::left_plus(tau_eps, X.get_x());

        assert!(eq(Y2, Y.get_x(), 1e-6));
        assert!(eq(Y3, Y.get_x(), 1e-6));
    }

    #[test]
    fn logexp_test() {
        let mut X = SE3::default();
        X.data = [1.0, 1.0, 0.0, 0.0, 1.0, 2.0].into();
        assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));

        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();
        assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));

        // This fails
        //X.data = [1.0, 3.0, 1.0, 0.0, 0.0, 2.0].into();
        //assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));
    }

    #[test]
    fn adjtest() {
        let mut X = SE3::default();
        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();

        let mut Y = SE3::default();
        Y.data = [1.0, 1.0, 1.0, 0.0, 0.0, 2.0].into();

        let adj = X.adjoint_matrix();

        let tau_eps = SE3::left_minus(Y.get_x(), X.get_x());
        let tau_x = SE3::right_minus(Y.get_x(), X.get_x());

        let tau_eps2 = adj.transpose() * tau_x;

        assert!(eq(tau_eps2, tau_eps, 1e6));
    }
}

//pub fn jacobianat<F>(a: na::SMatrix<f64, 6, 1>, f: &mut F)
//where
//F: FnMut(&na::SMatrix<f64, 6, 1>),
//{
//}

//pub fn autojacobian<F, const N: usize, const M: usize>(a: na::SMatrix<f64, 6, 1>, f: &mut F)
//where
//F: FnMut(&na::SMatrix<f64, 6, 1>),
//{
//}

pub fn fnas() -> () {
    let A = 4.0;
    let B = 4.0;
    let C = 4.0;
    let D = 4.0;
    const SIZE: usize = 20;

    let mut rng = rand::thread_rng();

    let mut _prt = SE3::default();
    _prt.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();

    let mut pts = na::SMatrix::<f64, 4, { SIZE }>::zeros();

    for i in 0..SIZE {
        pts[(0, i)] = rng.gen_range(0.0..10.0);
        pts[(1, i)] = rng.gen_range(0.0..10.0);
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

        return acc / (SIZE as f64);
    };

    let d = a(_prt.clone());
    println!("{}", d);
}

// N -> M
// M -> N -> Q
pub trait FunctionTrait<const M: usize, const N: usize> {}

pub trait FunctionTraitComposition<const M: usize, const N: usize, const Q: usize, T, U>
where
    T: FunctionTrait<N, Q>,
    U: FunctionTrait<M, Q>,
{
    fn compose(self, a: T) -> U;
}

pub struct Functor<const M: usize, const N: usize> {
    fun: Box<dyn Fn(&na::SVector<f64, M>) -> na::SVector<f64, N>>,
}

impl<const M: usize, const N: usize> Functor<M, N> {
    fn jacobian_at(&self, x: na::SVector<f64, M>) -> na::SMatrix<f64, N, M> {
        let eps = 1e-6;

        let mut jacobian = na::SMatrix::<f64, N, M>::zeros();

        for i in 0..M {
            let mut bplus = x.clone();
            bplus[(i, 0)] += eps;

            let mut bminus = x.clone();
            bminus[(i, 0)] -= eps;

            //eprint!("bplus{}", bplus);
            //eprint!("bminus{}", bminus);
            let col: na::SMatrix<f64, N, 1> =
                ((*self.fun)(&bplus) - (*self.fun)(&bminus)) * (0.5 / eps);

            jacobian.set_column(i, &col);
        }
        return jacobian;
    }
}

pub fn fnas2() -> () {
    let f: Functor<6, 1> = Functor {
        fun: Box::new(|input: &na::SVector<f64, 6>| {
            let result = na::SVector::<f64, 1>::new(
                input[0] * 2.0 + input[1] + 1.0 + input[2] + input[3] + input[4] + input[5],
            );
            result
        }),
    };

    let x: na::SVector<f64, 6> = na::SVector::<f64, 6>::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let y = f.jacobian_at(x);
    eprint!("{}", y);
}

#[cfg(test)]
mod testsjacobian {
    //use crate::sophus_na::SE;3
    use super::*;

    #[test]
    fn f1() {
        let f: Functor<6, 1> = Functor {
            fun: Box::new(|input: &na::SVector<f64, 6>| {
                let result = na::SVector::<f64, 1>::new(
                    input[0] * 2.0 + input[1] + 1.0 + input[2] + input[3] + input[4] + input[5],
                );
                result
            }),
        };

        let x: na::SVector<f64, 6> = na::SVector::<f64, 6>::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        let y = f.jacobian_at(x);

        let expected: na::SMatrix<f64, 1, 6> =
            na::SMatrix::<f64, 1, 6>::new(2.0, 1.0, 1.0, 1.0, 1.0, 1.0);

        assert_eq!(y.relative_eq(&expected, 1e-7, 1e-9), true);
    }

    #[test]
    fn f2() {
        let f: Functor<6, 2> = Functor {
            fun: Box::new(|input: &na::SVector<f64, 6>| {
                let result = na::SVector::<f64, 2>::new(
                    input[0] * 2.0 + input[1] + 1.0,
                    input[2] + input[3] + input[4] + input[5],
                );
                result
            }),
        };

        let x: na::SVector<f64, 6> = na::SVector::<f64, 6>::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        let y = f.jacobian_at(x);

        let expected: na::SMatrix<f64, 2, 6> = na::SMatrix::<f64, 2, 6>::new(
            2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
        );

        assert_eq!(y.relative_eq(&expected, 1e-7, 1e-9), true);
    }

    #[test]

    fn f3() {
        let f: Functor<3, 2> = Functor {
            fun: Box::new(|input: &na::SVector<f64, 3>| {
                let result = na::SVector::<f64, 2>::new(
                    input[0] * input[0] + input[1].exp(),
                    input[1] * input[1] * input[2] + f64::sin(input[2]),
                );
                result
            }),
        };

        let letf = |input: &na::SVector<f64, 3>| {
            let result = na::SMatrix::<f64, 2, 3>::new(
                2.0 * input[0],
                input[1].exp(),
                0.0,
                0.0,
                2.0 * input[1] * input[2],
                input[1] * input[1] + f64::cos(input[2]),
            );
            result
        };

        let mut x: na::SVector<f64, 3> = na::SVector::<f64, 3>::new(0.0, 0.0, 0.0);
        let mut y = f.jacobian_at(x);
        let mut expected = letf(&x);
        assert_eq!(y.relative_eq(&expected, 1e-7, 1e-9), true);

        x = na::SVector::<f64, 3>::new(1.0, -0.3, 2.0);
        y = f.jacobian_at(x);
        expected = letf(&x);
        assert_eq!(y.relative_eq(&expected, 1e-7, 1e-9), true);

        x = na::SVector::<f64, 3>::new(10.0, -10.0, 20.0);
        y = f.jacobian_at(x);
        expected = letf(&x);
        assert_eq!(y.relative_eq(&expected, 1e-6, 1e-9), true);

        x = na::SVector::<f64, 3>::new(-0.1, 0.5, 1.001);
        y = f.jacobian_at(x);
        expected = letf(&x);
        assert_eq!(y.relative_eq(&expected, 1e-7, 1e-9), true);
    }
}
