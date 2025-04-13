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

pub fn SE3example() {
    let prt = SE3 {
        data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
    };

    let (pts, pts_clone) = getsamplepointcloud(5, prt.clone());

    let functor: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let prt_local = SE3 { data: *input };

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

    // Only SE3 apply + apply jacobian
    let functor1: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let prt_local = SE3 { data: *input };
            let pts = -prt_local.apply_n(pts.clone()) + pts_target.clone();

            let ptsf = pts
                .map(|x| x * x)
                .row_iter()
                .fold(na::SMatrix::<f64, 1, 4>::zeros(), |acc, val| acc + val)
                .fixed_view_mut::<1, 3>(0, 0)
                .transpose();
            ptsf
        }),

        fun_j: Some(Rc::new(
            move |input: &na::SVector<f64, 6>| -> na::SMatrix<f64, 3, 6> {
                let mut ret = na::SMatrix::<f64, 3, 6>::zeros();

                let prt_local = SE3 { data: *input };
                //let pts_local = prt_local.apply_n(pts_c.clone());

                for i in 0..N {
                    let pt = prt_local.apply(pts_c.row(i).transpose());
                    let pt_target = pts_target_c.row(i).transpose();

                    let jtransform = prt_local.app_jacobian(pt);

                    let pt_t: na::SVector<f64, 3> =
                        (pt_target - pt).fixed_view::<3, 1>(0, 0).map(|x| x);

                    let jnorm = na::SMatrix::<f64, 3, 3>::from_diagonal(&pt_t.scale(-2.0));

                    ret += jnorm * jtransform / (N as f64);
                }
                ret
            },
        )),
    };

    //functor1.fun_j = None;
    let x = na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1);
    println!("{}functor1.", functor1.jacobian_at(x));
    println!("{}auto functor1.", functor1.jacobian_at_auto(x));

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
}

pub fn se3example_initial_guess() {
    // Original point
    let pt1 = na::SVector::<f64, 4>::new(1.0, 1.0, 1.1, 1.0);

    // Guess transformation
    let prt_pre = SE3 {
        data: na::Vector6::new(1.0, 1.0, 0.1, 1.0, 2.0, 0.1),
    };

    // Only SE3 apply + apply jacobian
    let functor: Functor<6, 3> = Functor {
        fun: Rc::new(move |input: &na::SVector<f64, 6>| {
            let prt_local = SE3 { data: *input };
            let mut pt = prt_local.apply(pt1);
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
    let x = na::Vector6::new(1.0, 1.0, 0.0, 1.0, -0.0, 0.0);

    // Compare the auto and sym jacobian: TODO not working
    let j1 = functor.jacobian_at(x);
    let j3 = functor.jacobian_at_auto(x);

    // Compare the one pass function
    let j2 = functor.jacobian_at_auto(x);

    println!("manual fn_comp{j1:.4}");
    println!("auto fn_comp{j3:.4}");
    println!("~~auto one pass{j2:.4}");

    let problem = FunctorProblem {
        p: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        intial_guess: na::Vector6::new(1.0, 1.0, 0.0, 0.0, 0.0, 2.0),
        f: functor,
    };

    let (result, report) = LevenbergMarquardt::new().minimize(problem);

    let prt_from_optim = SE3 {
        data: result.params(),
    };

    println!("prt_pre{}", prt_pre.data);
    println!("solution{:.2}", prt_from_optim.data);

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
        se3example_initial_guess();
    }
}
