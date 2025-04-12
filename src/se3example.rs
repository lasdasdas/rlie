#![allow(dead_code)]
#![allow(non_snake_case)]
extern crate nalgebra;
use nalgebra as na;
use std::rc::Rc;

use crate::sophus::LieCommon;
use crate::sophus::LieTypes;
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

pub fn SE3example() {
    let prt = SE3 {
        data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
    };

    let (pts, pts_clone) = getsamplepointcloud(5, prt.clone());

    let functor: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let mut prt_local = SE3 { data: *input };

            let mut x = 0.0;
            let mut y = 0.0;
            let mut z = 0.0;

            let pts_clone_local = prt_local.apply_n(pts_clone.clone());

            for i in 0..5 {
                x += pts[(i, 0)] - pts_clone_local[(i, 0)];
                y += pts[(i, 1)] - pts_clone_local[(i, 1)];
                z += pts[(i, 2)] - pts_clone_local[(i, 2)];
            }

            na::SVector::<f64, 3>::new(x, y, z)
        }),
        fun_j: None,
    };

    let problem = FunctorProblem {
        p: na::Vector6::new(0.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        intial_guess: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        f: functor,
    };

    let (result, report) = LevenbergMarquardt::new().minimize(problem);

    assert!(report.termination.was_successful());
    assert!(report.objective_function.abs() < 1e-10);

    let prt_from_optim = SE3 {
        data: result.params(),
    };

    println!("{}", prt_from_optim.data);
    println!("{}", prt.data);
    println!("{}", prt_from_optim.get_x() * prt.get_x().inv());
}

pub fn SE3example2() {
    struct FunctorProblem {
        p: na::Vector6<f64>,
        f: Functor<6, 3>,
    }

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

    let prt = SE3 {
        data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
    };

    let (pts, pts_trans) = getsamplepointcloud(5, prt.clone());
    let pts_c = pts.clone();
    let pts_trans_c = pts_trans.clone();
    // let pts_average = pts.clone().row_sum() / (pts.nrows() as f64);

    na::Matrix::<f64, na::Dyn, na::Const<4>, na::VecStorage<f64, na::Dyn, na::Const<4>>>::zeros(50);

    let functor: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let prt_local = SE3 { data: *input };
            println!("ptout{}", prt_local.get_x());

            let mut x = 0.0;
            let mut y = 0.0;
            let mut z = 0.0;

            let pts_clone_local = prt_local.apply_n(pts.clone());

            for i in 0..5 {
                x += (pts_trans_c[(i, 0)] - pts_clone_local[(i, 0)]).powf(2.0);
                y += (pts_trans_c[(i, 1)] - pts_clone_local[(i, 1)]).powf(2.0);
                z += (pts_trans_c[(i, 2)] - pts_clone_local[(i, 2)]).powf(2.0);
            }
            let ptout = na::SVector::<f64, 3>::new(x, y, z);
            println!("ptout{}", ptout);
            ptout
        }),
        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 6>| -> na::SMatrix<f64, 3, 6> {
                let se3 = SE3 { data: *input };
                let mut r2 = na::SMatrix::<f64, 3, 6>::zeros();
                for i in 0..5 {
                    let pt: na::SVector<f64, 4> = pts_c.row(i).transpose();
                    let m = se3.app_jacobian(pt) / 5.0;
                    r2 += m;
                }
                r2
            },
        )),
    };
    //functor.fun_j = None;

    let x: na::SVector<f64, 6> = na::SVector::<f64, 6>::new(0.0, 1.0, 1.0, 1.0, 1.0, 1.0);
    let y_auto = functor.jacobian_at_auto(x);
    let y_man = functor.jacobian_at(x);

    println!("y_auto{}", y_auto);
    println!("yman{}", y_man);

    let problem = FunctorProblem {
        p: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        f: functor,
    };

    let (result, report) = LevenbergMarquardt::new().minimize(problem);

    println!("params{}", result.params());

    let prt_from_optim = SE3 {
        data: result.params(),
    };

    println!("optimSE{}", prt_from_optim.data);
    println!("ogSE{}", prt.data);
    println!("TRANSFORM{}", prt_from_optim.get_x() * prt.get_x().inv());
    assert!(report.termination.was_successful());
    println!("{}", report.objective_function.abs());
    assert!(report.objective_function.abs() < 1e-3);
    //assert!(y_auto.relative_eq(&y_man, 1e-7, 1e-9));
}

pub fn SE3example_single_point() {
    // Original point
    let pt1 = na::SVector::<f64, 4>::new(1.0, 1.0, 1.1, 1.0);

    //let noise = na::Vector6::new(0.001, 0.001, 0.001, 0.0, 0.0, 0.01);
    // Guess transformation
    let prt_pre = SE3 {
        data: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1),
    };

    // Target point
    let pt2 = prt_pre.apply(pt1);

    // Only SE3 apply + apply jacobian
    let functor1: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            //println!("{}", input);
            let prt_local = SE3 { data: *input };
            let mut pt = prt_local.apply(pt1);
            let ptret = pt.fixed_view_mut::<3, 1>(0, 0);

            ptret.into()
        }),
        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 6>| -> na::SMatrix<f64, 3, 6> {
                let se3 = SE3 { data: *input };
                se3.pointJacobian(pt1)
            },
        )),
    };

    // L2 norm functor + jacobian
    let functor2: Functor<3, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 3>| {
            let pt: na::SVector<f64, 3> = pt2.clone().fixed_view_mut::<3, 1>(0, 0) - *input;
            na::SVector::<f64, 3>::from_iterator((pt).iter().map(|&x| x * x))
        }),
        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 3>| -> na::SMatrix<f64, 3, 3> {
                let pt: na::SVector<f64, 3> = pt2.clone().fixed_view_mut::<3, 1>(0, 0).into();
                na::SMatrix::<f64, 3, 3>::from_diagonal(&pt.scale(-2.0))
            },
        )),
    };

    // Apply + norm, no jacobian
    let functor3: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let prt_local = SE3 { data: *input };

            let mut pt = pt2 - prt_local.apply(pt1);
            let ptret: na::SVector<f64, 3> = pt.fixed_view_mut::<3, 1>(0, 0).into();
            na::SVector::<f64, 3>::from_iterator((ptret).iter().map(|&x| x * x))
        }),
        fun_j: None,
    };

    // Initial guess
    let xtmp = na::Vector6::new(0.001, 0.001, 0.001, 0.001, -0.001, 0.001);
    let x = na::Vector6::new(0.3, 0.3, 0.3, 0.3, -0.3, 1.0);
    // Symbocic composition
    let mut fn_comp = functor1.clone().compose(&functor2);

    // Compare the auto and sym jacobian: TODO not working
    let j1 = functor1.jacobian_at(x);
    let j3 = functor1.jacobian_at_auto(x);

    // Compare the one pass function
    let j2 = functor1.jacobian_at_auto(x);

    println!("manual fn_comp{j1:.4}");
    println!("auto fn_comp{j3:.4}");
    println!("~~auto one pass{j2:.4}");

    panic!();
    let problem = FunctorProblem {
        p: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        intial_guess: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        f: fn_comp,
    };

    let (result, report) = LevenbergMarquardt::new().minimize(problem);

    let prt_from_optim = SE3 {
        data: result.params(),
    };

    println!("prt_pre{}", prt_pre.data);
    println!("solution{:.2}", prt_from_optim.data);

    println!("diff{}", prt_from_optim.apply(pt1) - pt2);
    println!("loss{}", report.objective_function.abs());
    println!("sucess{}", report.termination.was_successful());
    assert!(report.termination.was_successful());
    assert!(report.objective_function.abs() < 1e-10);
}

pub fn SE3example_point_cloud() {
    // Original point

    // Guess transformation
    let prt_pre = SE3 {
        data: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1),
    };

    const N: usize = 5;

    let (pts, pts_target) = getsamplepointcloud(N, prt_pre.clone());
    let pts_target_c = pts_target.clone();
    let pts_c = pts.clone();
    // let check = pts_target_c.clone() - prt_pre.apply_n(pts_c.clone());
    //
    // println!("{check}");
    // assert!(false);

    let pt1 = pts.row(0).transpose().clone();
    let pt2 = pts_target_c.row(0).transpose().clone();

    // Only SE3 apply + apply jacobian
    let mut functor1: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            //println!("{}", *input);
            let prt_local = SE3 { data: *input };
            let pts = (-prt_local.apply_n(pts.clone()) + pts_target.clone());

            let ptsf = pts
                .map(|x| x * x)
                .row_iter()
                .fold(na::SMatrix::<f64, 1, 4>::zeros(), |acc, val| acc + val)
                .fixed_view_mut::<1, 3>(0, 0)
                .transpose();
            //println!("pts pp {ptsf}");
            ptsf
        }),

        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 6>| -> na::SMatrix<f64, 3, 6> {
                let mut ret = na::SMatrix::<f64, 3, 6>::zeros();

                let prt_local = SE3 { data: *input };
                let pts_local = prt_local.apply_n(pts_c.clone());

                for i in 0..N {
                    println!("{i:.2}");
                    println!("{pts_c:.2}");
                    println!("{pts_target_c:.2}");
                    //let pt = pts_local.row(i);
                    let pt = prt_local.apply(pts_c.row(i).transpose());
                    let pt_target = pts_target_c.row(i).transpose();

                    //println!("ptis{pt:.2}");

                    let jtransform = prt_local.pointJacobian(pt);

                    let pt_t: na::SVector<f64, 3> =
                        (pt_target - pt).fixed_view::<3, 1>(0, 0).map(|x| x);

                    let jnorm = na::SMatrix::<f64, 3, 3>::from_diagonal(&pt_t.scale(-2.0));

                    ret += jnorm * jtransform / (N as f64);
                }
                println!("{ret:.2}");
                ret
            },
        )),
    };

    //functor1.fun_j = None;
    let x = na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1);
    println!("{}functor1.", functor1.jacobian_at(x));
    println!("{}auto functor1.", functor1.jacobian_at_auto(x));
    panic!();
    //functor1.fun_j = None;

    let noise = na::Vector6::new(0.01, 0.01, 0.01, 0.0, 0.0, 0.01);
    let problem = FunctorProblem {
        p: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1) + noise,
        intial_guess: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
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

    println!("diff{}", prt_from_optim.apply(pt1) - pt2);
    println!("loss{}", report.objective_function.abs());
    println!("sucess{}", report.termination.was_successful());
    // assert!(report.termination.was_successful());
    // assert!(report.objective_function.abs() < 1e-10);
    // assert!(report.termination.was_successful());
    // assert!(report.objective_function.abs() < 1e-10);
}

pub fn se3example_initial_guess() {
    // Original point
    let pt1 = na::SVector::<f64, 4>::new(1.0, 0.0, 0.0, 1.0);

    let noise = na::Vector6::new(0.001, 0.001, 0.001, 0.0, 0.0, 0.01);

    // // Guess transformation
    // let prt_pre = SE3 {
    //     data: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1),
    // };
    //
    // let intial_guess = prt_pre.data + noise;
    //
    // // Target point
    // let pt2 = prt_pre.apply(pt1);

    // Only SE3 apply + apply jacobian
    let functor: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            println!("{}", input);
            let prt_local = SE3 { data: *input };
            let mut pt = prt_local.apply(pt1);
            // println!("pt{:.4}", pt.clone());
            let ptret = pt.fixed_view_mut::<3, 1>(0, 0);
            // println!("ptret{:.4}", ptret);
            // println!("getx{:.4}", prt_local.get_x());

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
    let xtmp = na::Vector6::new(0.001, 0.001, 0.001, 0.001, -0.001, 0.001);
    let x = na::Vector6::new(1.0, 0.0, 0.0, 1.0, -0.0, 0.0);
    let prt_pre = SE3 { data: x.clone() };

    //    Symbocic composition

    // Compare the auto and sym jacobian: TODO not working
    let j3 = functor.jacobian_at_auto(x);
    println!("b4run");
    let j1 = functor.jacobian_at(x);

    // Compare the one pass function
    let j2 = functor.jacobian_at_auto2(x);

    println!("manual fn_comp{j1:.4}");
    println!("auto fn_comp{j3:.4}");
    println!("~~auto one pass{j2:.4}");
    println!("exp{:.4}", prt_pre.get_x());
    println!("that{:.4}", prt_pre.get_that());
    panic!();

    let problem = FunctorProblem {
        p: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        intial_guess: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        f: functor,
    };

    // let (result, report) = LevenbergMarquardt::new().minimize(problem);
    //
    // let prt_from_optim = SE3 {
    //     data: result.params(),
    // };
    //
    // println!("prt_pre{}", prt_pre.data);
    // println!("solution{:.2}", prt_from_optim.data);
    //
    // println!("diff{}", prt_from_optim.apply(pt1) - pt2);
    // println!("loss{}", report.objective_function.abs());
    // println!("sucess{}", report.termination.was_successful());
    // assert!(report.termination.was_successful());
    // assert!(report.objective_function.abs() < 1e-10);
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
        se3example_initial_guess();
    }
}
