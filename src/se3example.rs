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

pub fn SE3example() {
    struct ExampleProblem {
        p: na::Vector6<f64>,
        f: Functor<6, 3>,
    }

    // TODO look for a possible SSMatrix implementation
    impl LeastSquaresProblem<f64, na::U3, na::U6> for ExampleProblem {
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

    let problem = ExampleProblem {
        p: na::Vector6::new(0.0, 1.0, 0.0, 0.0, 0.0, 2.0),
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

#[cfg(test)]
mod test1 {
    use super::*;

    #[test]
    fn ctf1() {
        use nalgebra::*;
        let a = Matrix::<f64, Dyn, Const<3>, VecStorage<f64, Dyn, Const<3>>>::zeros(4);
        println!("{a}");
    }

    #[test]
    fn sample1() {
        SE3example();
    }
}
