#![allow(dead_code)]
#![allow(non_snake_case)]
extern crate nalgebra;
use nalgebra as na;
use std::rc::Rc;

use crate::sophus::LieCommon;
use crate::sophus::SqMatrixTraits;
use crate::sophus_na::getsamplepointcloud;

use levenberg_marquardt::LeastSquaresProblem;
use levenberg_marquardt::LevenbergMarquardt;

use crate::sophus_na::SE3;

use crate::sophus_functor::Functor;

struct FunctorProblem {
    p: na::Vector6<f64>,
    intial_guess: na::Vector6<f64>,
    f: Functor<6, 3>,
}

// TODO look for a possible SSMatrix implementation
impl LeastSquaresProblem<f64, na::U3, na::U6> for FunctorProblem {
    type ParameterStorage = na::Owned<f64, na::U6>;
    type ResidualStorage = na::Owned<f64, na::U3>;
    type JacobianStorage = na::Owned<f64, na::U3, na::U6>;

    fn set_params(&mut self, p: &na::OVector<f64, na::U6>) {
        self.p.copy_from(p);
    }

    fn params(&self) -> na::SVector<f64, 6> {
        self.p
    }

    fn residuals(&self) -> Option<na::Vector3<f64>> {
        Some((self.f.fun)(&self.p))
    }

    fn jacobian(&self) -> Option<na::SMatrix<f64, 3, 6>> {
        Some(self.f.jacobian_at(self.p))
    }
}

pub fn distance_reduce_test() {
    let prt_pre = SE3 {
        data: na::Vector6::new(2.0, 1.0, 2.0, 0.0, 0.0, 0.0),
    };

    const N: usize = 1;

    let (pts, pts_target) = getsamplepointcloud(N, prt_pre.clone());
    println!("{}", pts);
    println!("{}", pts_target);

    let ptsf = (pts - pts_target)
        .map(|x| x * x)
        .row_iter()
        .fold(na::SMatrix::<f64, 1, 4>::zeros(), |acc, val| acc + val)
        .fixed_view_mut::<1, 3>(0, 0)
        .transpose();
    println!("{}", ptsf / (N as f64));
}

pub fn SE3example_point_cloud() {
    // Original point

    // Guess transformation
    let prt_pre = SE3 {
        data: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1),
    };

    const N: usize = 1;

    let (mut pts, mut pts_target) = getsamplepointcloud(N, prt_pre.clone());
    pts.fixed_view_mut::<1, 4>(0, 0)
        .copy_from(&na::SVector::<f64, 4>::new(1.0, 1.0, 1.1, 1.0).transpose());

    {
        pts_target = prt_pre.apply_n(pts.clone());
    }

    {
        assert!(pts_target.relative_eq(&prt_pre.apply_n(pts.clone()), 1e-7, 1e-9));
    }

    let pts_target_c = pts_target.clone();
    let pts_c = pts.clone();

    // Only SE3 apply + apply jacobian
    let functor1: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let prt_local = SE3 { data: *input };
            let pts_local = prt_local.apply_n(pts.clone()) - pts_target.clone();

            let mut acc = na::SVector::<f64, 3>::zeros();

            //dbg!(&pts_local);

            for i in 0..N {
                acc += pts_local
                    .row(i)
                    .map(|x| x * x)
                    .fixed_view_mut::<1, 3>(0, 0)
                    .transpose();
            }
            //dbg!(acc);
            acc / (N as f64)
        }),
        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 6>| -> na::SMatrix<f64, 3, 6> {
                let prt_local = SE3 { data: *input };
                let pts_local = prt_local.apply_n(pts_c.clone()) - pts_target_c.clone();

                let mut ret = na::SMatrix::<f64, 3, 6>::zeros();

                for i in 0..N {
                    //             let prt_local = SE3 { data: *input };
                    //             let mut pt = prt_local.apply(pt1) - pt2;
                    //             let ptret = pt.fixed_view_mut::<3, 1>(0, 0);
                    //
                    //             let j1 = na::SMatrix::<f64, 3, 3>::from_diagonal(&ptret.scale(2.0));
                    //
                    //             j1 * prt_local.app_jacobian(pt1)
                    let ptret = pts_local.row(i).fixed_view::<1, 3>(0, 0).map(|x| x);

                    let jnorm =
                        na::SMatrix::<f64, 3, 3>::from_diagonal(&ptret.transpose().scale(2.0));

                    ret += jnorm * prt_local.app_jacobian(pts_c.row(i).transpose()) / (N as f64)
                }

                ret
            },
        )),
    };

    // let functor: Functor<6, 3> = Functor {
    //     fun: Rc::new(move |input: &na::SVector<f64, 6>| {
    //         let prt_local = SE3 { data: *input };
    //         let mut pt = prt_local.apply(pt1) - pt2;
    //         let ptret = pt.fixed_view_mut::<3, 1>(0, 0);
    //
    //         ptret.map(|x| x * x)
    //     }),
    //     fun_j: Some(Rc::new(
    //         move |input: &na::SVector<f64, 6>| -> na::SMatrix<f64, 3, 6> {
    //             let prt_local = SE3 { data: *input };
    //             let mut pt = prt_local.apply(pt1) - pt2;
    //             let ptret = pt.fixed_view_mut::<3, 1>(0, 0);
    //
    //             let j1 = na::SMatrix::<f64, 3, 3>::from_diagonal(&ptret.scale(2.0));
    //
    //             j1 * prt_local.app_jacobian(pt1)
    //         },
    //     )),
    // };
    // functor1.fun_j = None;
    let x = na::Vector6::new(2.0, 1.0, 0.0, 1.0, 0.0, 0.0);
    println!("functor1.{:.4}", functor1.jacobian_at(x));
    println!("auto functor1.{:.4}", functor1.jacobian_at_auto(x));

    panic!();

    let noise = na::Vector6::new(0.01, 0.01, 0.01, 0.0, 0.0, 0.01);
    let problem = FunctorProblem {
        p: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1) + noise,
        intial_guess: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0) + noise,
        f: functor1,
    };

    let (result, report) = LevenbergMarquardt::new().minimize(problem);

    let prt_from_optim = SE3 {
        data: result.params(),
    };

    println!("prt_pre -- {:.2}", prt_pre.data);
    println!("solution -- {:.2}", prt_from_optim.data);

    println!("loss -- {:.7}", report.objective_function.abs());
    println!("sucess -- {:.2}", report.termination.was_successful());
}

pub fn se3example_initial_guess3() {
    // Original point
    let pt1 = na::SVector::<f64, 4>::new(1.0, 1.0, 1.1, 1.0);

    // Guess transformation
    let prt_pre = SE3 {
        data: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1),
    };

    // Rotated point
    let pt2 = prt_pre.apply(pt1);

    // Only SE3 apply + jnorm
    let functor: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let prt_local = SE3 { data: *input };
            let mut pt = prt_local.apply(pt1) - pt2;
            let ptret = pt.fixed_view_mut::<3, 1>(0, 0);

            ptret.map(|x| x * x)
        }),
        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 6>| -> na::SMatrix<f64, 3, 6> {
                let prt_local = SE3 { data: *input };
                let mut pt = prt_local.apply(pt1) - pt2;
                let ptret = pt.fixed_view_mut::<3, 1>(0, 0);

                let j1 = na::SMatrix::<f64, 3, 3>::from_diagonal(&ptret.scale(2.0));

                j1 * prt_local.app_jacobian(pt1)
            },
        )),
    };

    // Initial guess
    let x = na::Vector6::new(1.0, 3.0, 1.0, 0.70710678118, 0.0, 1.70710678118);

    let j1 = functor.jacobian_at(x);
    let j2 = functor.jacobian_at_auto(x);

    println!("manual fn_comp{j1:.4}");
    println!("auto fn_comp{j2:.4}");
    println!("diff {:.4}", j1 - j2);
    panic!();

    let problem = FunctorProblem {
        p: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        intial_guess: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        f: functor,
    };

    let (result, report) = LevenbergMarquardt::new().minimize(problem);

    let prt_from_optim = SE3 {
        data: result.params(),
    };

    let ptcmp_og = prt_pre.apply(pt1);
    let ptcmp_optim = prt_from_optim.apply(pt1);

    println!("pt og trans{}", ptcmp_og);
    println!("pt optim {:.2}", ptcmp_optim);

    println!("se3pre{}", prt_pre.data);
    println!("se3fromo_optim{:.2}", prt_from_optim.data);

    println!("loss{}", report.objective_function.abs());
    println!("sucess{}", report.termination.was_successful());
    assert!(report.termination.was_successful());
    assert!(report.objective_function.abs() < 1e-10);
}

pub fn se3example_initial_guess2() {
    // original point
    let pt1 = na::SVector::<f64, 4>::new(1.0, 1.0, 1.1, 1.0);

    // original transformation
    let prt_pre = SE3 {
        data: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1), //x y z r p y
    };

    // Rotated point
    let pt2 = prt_pre.apply(pt1);

    // Only SE3 apply + jnorm
    let functor1: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let prt_local = SE3 { data: *input };
            let mut pt = prt_local.apply(pt1) - pt2;
            let ptret = pt.fixed_view_mut::<3, 1>(0, 0); // 2,3,4,1 -> 2,3,4

            ptret.into()
        }),
        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 6>| -> na::SMatrix<f64, 3, 6> {
                let se3 = SE3 { data: *input };
                se3.app_jacobian(pt1)
            },
        )),
    };

    let functor2: Functor<3, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 3>| input.map(|x| x * x)), // 1,2,3 -> 1,4,9
        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 3>| -> na::SMatrix<f64, 3, 3> {
                na::SMatrix::<f64, 3, 3>::from_diagonal(&input.scale(2.0))
            },
        )),
    };

    let functor = functor1.compose(&functor2); //functor2(fuctor1(input))

    // Initial guess
    let x = na::Vector6::new(1.0, 1.0, 0.0, 1.0, 1.0, 0.0);

    let j1 = functor.jacobian_at(x);
    let j2 = functor.jacobian_at_auto(x);

    println!("manual fn_comp{j1:.4}");
    println!("auto fn_comp{j2:.4}");
    println!("diff {:4}", j1 - j2);
    panic!();

    let problem = FunctorProblem {
        p: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        intial_guess: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        f: functor,
    };

    let (result, report) = LevenbergMarquardt::new().minimize(problem);

    let prt_from_optim = SE3 {
        data: result.params(),
    };

    let ptcmp_og = prt_pre.apply(pt1);
    let ptcmp_optim = prt_from_optim.apply(pt1);

    println!("pt og trans{}", ptcmp_og);
    println!("pt optim {:.2}", ptcmp_optim);

    println!("se3pre{}", prt_pre.data);
    println!("se3fromo_optim{:.2}", prt_from_optim.data);

    println!("loss{}", report.objective_function.abs());
    println!("sucess{}", report.termination.was_successful());
    assert!(report.termination.was_successful());
    assert!(report.objective_function.abs() < 1e-10);
}
pub fn se3example_initial_guess() {
    // Original point
    let pt1 = na::SVector::<f64, 4>::new(1.0, 1.0, 1.1, 1.0);

    // Guess transformation
    let prt_pre = SE3 {
        data: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1),
    };

    // Rotated point
    let pt2 = prt_pre.apply(pt1);

    // Only SE3 apply + apply jacobian
    let functor: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let prt_local = SE3 { data: *input };
            let mut pt = prt_local.apply(pt1) - pt2;
            let ptret = pt.fixed_view_mut::<3, 1>(0, 0);

            ptret.into()
        }),
        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 6>| -> na::SMatrix<f64, 3, 6> {
                let se3 = SE3 { data: *input };
                se3.app_jacobian(pt1)
            },
        )),
    };

    // Initial guess
    let x = na::Vector6::new(1.0, 1.0, 0.0, 1.0, 1.0, 0.0);

    let j1 = functor.jacobian_at(x);
    let j2 = functor.jacobian_at_auto(x);

    println!("manual fn_comp{j1:.4}");
    println!("auto fn_comp{j2:.4}");
    println!("{:.4}", j1 - j2);

    panic!();

    let problem = FunctorProblem {
        p: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        intial_guess: na::Vector6::new(1.0, 1.0, 0.0, 1.0, 0.0, 2.0),
        f: functor,
    };

    let (result, report) = LevenbergMarquardt::new().minimize(problem);

    let prt_from_optim = SE3 {
        data: result.params(),
    };

    let ptcmp_og = prt_pre.apply(pt1);
    let ptcmp_optim = prt_from_optim.apply(pt1);

    println!("pt og trans{}", ptcmp_og);
    println!("pt optim {:.2}", ptcmp_optim);

    println!("se3pre{}", prt_pre.data);
    println!("se3fromo_optim{:.2}", prt_from_optim.data);

    println!("loss{}", report.objective_function.abs());
    println!("sucess{}", report.termination.was_successful());
    assert!(report.termination.was_successful());
    assert!(report.objective_function.abs() < 1e-10);
}

#[cfg(test)]
mod test1 {
    use super::*;

    #[test]
    fn ctf1() {
        // use nalgebra::*;
        // let a = Matrix::<f64, Dyn, Const<3>, VecStorage<f64, Dyn, Const<3>>>::zeros(4);
    }

    #[test]
    fn sample1() {
        // SE3example();
        // SE3example2();
        // SE3example_single_point();
        // SE3example_point_cloud();
        // distance_reduce_test();
        se3example_initial_guess();
        // se3example_initial_guess2();
    }
}
