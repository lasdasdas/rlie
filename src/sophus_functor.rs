#![allow(dead_code)]
#![allow(non_snake_case)]
extern crate nalgebra;
use nalgebra as na;
use std::rc::Rc;

//pub trait FunctionTrait<const M: usize, const N: usize> {}

//pub trait FunctionTraitComposition<const M: usize, const N: usize, const Q: usize, T, U>
//where
//T: FunctionTrait<N, Q>,
//U: FunctionTrait<M, Q>,
//{
//fn compose(self, a: T) -> U;
//}

#[derive(Clone)]
pub struct Functor<const M: usize, const N: usize> {
    fun: Rc<dyn Fn(&na::SVector<f64, M>) -> na::SVector<f64, N>>,
    fun_j: Option<Rc<dyn Fn(&na::SVector<f64, M>) -> na::SMatrix<f64, N, M>>>,
}

impl<const M: usize, const N: usize> Functor<M, N> {
    fn jacobian_at(&self, x: na::SVector<f64, M>) -> na::SMatrix<f64, N, M> {
        match &self.fun_j {
            Some(p) => (*p)(&x),
            None => self.jacobian_at_auto(x),
        }
    }

    fn jacobian_at_auto(&self, x: na::SVector<f64, M>) -> na::SMatrix<f64, N, M> {
        let eps = 1e-6;

        let mut jacobian = na::SMatrix::<f64, N, M>::zeros();

        for i in 0..M {
            let mut bplus = x.clone();
            bplus[(i, 0)] += eps;

            let mut bminus = x.clone();
            bminus[(i, 0)] -= eps;

            let col: na::SMatrix<f64, N, 1> =
                ((*self.fun)(&bplus) - (*self.fun)(&bminus)) * (0.5 / eps);

            jacobian.set_column(i, &col);
        }
        jacobian
    }
}

impl<const M: usize, const N: usize> Functor<M, N> {
    fn compose<const Q: usize>(self, f: &Functor<N, Q>) -> Functor<M, Q> {
        let self_clone = self.clone();
        let f_clone = f.clone();

        // Only fill the simbolic jacobian if both have it,
        // TODO, it could be possible with autojacobians too
        // but its cheaper to autojacobian with the composition
        let fun_j_1 = match (&self.fun_j, &f.fun_j) {
            (Some(f1), Some(f2)) => {
                // We declare fr to hint the compiler for the closure to have
                // the typed signature as later expected on our functor
                let fr: Option<Rc<dyn Fn(&na::SVector<f64, M>) -> na::SMatrix<f64, Q, M>>> =
                    Some(Rc::new(move |input: &na::SVector<f64, M>| {
                        // Jfog(a) = Jf(g(a))*Jg(a)
                        f_clone.jacobian_at((*self_clone.fun)(input))
                            * self_clone.jacobian_at(*input)
                    }));
                fr
            }
            _ => None,
        };

        let self_clone2 = self.clone();
        let f_clone2 = f.clone();

        let fr: Functor<M, Q> = Functor {
            fun: Rc::new(move |input: &na::SVector<f64, M>| {
                (*f_clone2.fun)(&(*self_clone2.fun)(input))
            }),
            fun_j: fun_j_1,
        };
        fr
    }
}

#[cfg(test)]
mod testsjacobian {
    // Tests only the jacobian returs,
    // do not put Functor testing capabilities here.
    use super::*;

    #[test]
    fn f1() {
        let f: Functor<6, 1> = Functor {
            fun: Rc::new(|input: &na::SVector<f64, 6>| {
                let result = na::SVector::<f64, 1>::new(
                    input[0] * 2.0 + input[1] + 1.0 + input[2] + input[3] + input[4] + input[5],
                );
                result
            }),
            fun_j: None,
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
            fun: Rc::new(|input: &na::SVector<f64, 6>| {
                let result = na::SVector::<f64, 2>::new(
                    input[0] * 2.0 + input[1] + 1.0,
                    input[2] + input[3] + input[4] + input[5],
                );
                result
            }),
            fun_j: None,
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
            fun: Rc::new(|input: &na::SVector<f64, 3>| {
                let result = na::SVector::<f64, 2>::new(
                    input[0] * input[0] + input[1].exp(),
                    input[1] * input[1] * input[2] + f64::sin(input[2]),
                );
                result
            }),
            fun_j: Some(Rc::new(|input: &na::SVector<f64, 3>| {
                let result = na::SMatrix::<f64, 2, 3>::new(
                    2.0 * input[0],
                    input[1].exp(),
                    0.0,
                    0.0,
                    2.0 * input[1] * input[2],
                    input[1] * input[1] + f64::cos(input[2]),
                );
                result
            })),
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

    #[test]
    fn f4() {
        let f: Functor<3, 2> = Functor {
            fun: Rc::new(|input: &na::SVector<f64, 3>| {
                let result = na::SVector::<f64, 2>::new(
                    input[0] * input[0] + input[1].exp(),
                    input[1] * input[1] * input[2] + f64::sin(input[2]),
                );
                result
            }),
            fun_j: None,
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

#[cfg(test)]
mod compositiontest {
    // Tests only the jacobian returs,
    // do not put Functor testing capabilities here.
    use super::*;

    #[test]
    fn ctf1() {
        let f: Functor<6, 2> = Functor {
            fun: Rc::new(|input: &na::SVector<f64, 6>| {
                let result = na::SVector::<f64, 2>::new(
                    input[0] * 2.0 + input[1] + 1.0,
                    input[2] + input[3] + input[4] + input[5],
                );
                result
            }),
            fun_j: None,
        };

        let f2: Functor<2, 1> = Functor {
            fun: Rc::new(|input: &na::SVector<f64, 2>| {
                let result = na::SVector::<f64, 1>::new(input[0] * 2.0 + input[1] + 1.0 + input[1]);
                result
            }),
            fun_j: None,
        };

        let f3: Functor<6, 1> = f.clone().compose(&f2);

        let mut x: na::SVector<f64, 6> = na::SVector::<f64, 6>::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        let mut y = f3.jacobian_at(x);

        x = na::SVector::<f64, 6>::new(1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        y = f3.jacobian_at(x);

        x = na::SVector::<f64, 6>::new(0.0, 0.0, 1.0, 0.0, 1.0, 1.0);
        let mut _q = f.jacobian_at(x);

        x = na::SVector::<f64, 6>::new(0.0, 0.0, 1.0, 0.0, 1.0, 1.0);
        _q = f.jacobian_at(x);

        assert_eq!(1, 1);
    }

    #[test]
    fn ctf2() {
        let f: Functor<6, 2> = Functor {
            fun: Rc::new(|input: &na::SVector<f64, 6>| {
                let result = na::SVector::<f64, 2>::new(
                    input[0] * 2.0 + input[1] + 1.0,
                    input[2] + input[3] + input[4] + input[5],
                );
                result
            }),
            fun_j: None,
        };

        let f2: Functor<2, 1> = Functor {
            fun: Rc::new(|input: &na::SVector<f64, 2>| {
                let result = na::SVector::<f64, 1>::new(input[0] * 2.0 + input[1] + 1.0 + input[1]);
                result
            }),
            fun_j: None,
        };

        let f3: Functor<6, 1> = f.clone().compose(&f2);

        let mut x: na::SVector<f64, 6> = na::SVector::<f64, 6>::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        let mut y = f3.jacobian_at(x);

        x = na::SVector::<f64, 6>::new(1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        y = f3.jacobian_at(x);

        x = na::SVector::<f64, 6>::new(0.0, 0.0, 1.0, 0.0, 1.0, 1.0);
        let mut _q = f.jacobian_at(x);

        x = na::SVector::<f64, 6>::new(0.0, 0.0, 1.0, 0.0, 1.0, 1.0);
        _q = f.jacobian_at(x);

        assert_eq!(1, 1);
    }

    #[test]
    fn ctf3() {
        let f1: Functor<3, 2> = Functor {
            fun: Rc::new(|input: &na::SVector<f64, 3>| {
                let result = na::SVector::<f64, 2>::new(
                    input[0] * input[0] + input[1].exp(),
                    input[1] * input[1] * input[2] + f64::sin(input[2]),
                );
                result
            }),
            fun_j: Some(Rc::new(|input: &na::SVector<f64, 3>| {
                let result = na::SMatrix::<f64, 2, 3>::new(
                    2.0 * input[0],
                    input[1].exp(),
                    0.0,
                    0.0,
                    2.0 * input[1] * input[2],
                    input[1] * input[1] + f64::cos(input[2]),
                );
                result
            })),
        };

        let f2: Functor<2, 1> = Functor {
            fun: Rc::new(|input: &na::SVector<f64, 2>| {
                let result = na::SVector::<f64, 1>::new(input[0] + input[1]);
                result
            }),
            fun_j: Some(Rc::new(|input: &na::SVector<f64, 2>| {
                let result = na::SMatrix::<f64, 1, 2>::new(1.0, 1.0);
                result
            })),
        };

        let f = f1.clone().compose(&f2);

        let mut x: na::SVector<f64, 3> = na::SVector::<f64, 3>::new(0.0, 0.0, 0.0);
        let mut y_auto = f.jacobian_at_auto(x);
        let mut y_man = f.jacobian_at(x);
        assert_eq!(y_auto.relative_eq(&y_man, 1e-7, 1e-9), true);

        x = na::SVector::<f64, 3>::new(1.0, 0.1, -0.1);
        y_auto = f.jacobian_at_auto(x);
        y_man = f.jacobian_at(x);
        assert_eq!(y_auto.relative_eq(&y_man, 1e-7, 1e-9), true);

        x = na::SVector::<f64, 3>::new(3.0, 3.14159, -0.0);
        y_auto = f.jacobian_at_auto(x);
        y_man = f.jacobian_at(x);
        assert_eq!(y_auto.relative_eq(&y_man, 1e-7, 1e-9), true);
    }
}
