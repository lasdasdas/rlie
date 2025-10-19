#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use crate::sophus::sophus_base::LieCommon;
use crate::sophus_na::lie_types::se3::SE3;
use crate::sophus_na::utils::skew;

pub fn manifold_optim() {
    // Handy shortcuts
    let I3 = na::SMatrix::<f64, 3, 3>::identity();
    let I4 = na::SMatrix::<f64, 4, 4>::identity();

    // Original point
    let pt1 = na::SVector::<f64, 4>::new(
        7.311134158637045,
        7.7346018435323804,
        0.25844634233354924,
        1.0,
    );
    let p1_3: na::SVector<f64, 3> = pt1.fixed_view::<3, 1>(0, 0).into();
    // Guess transformation
    let prt_pre = SE3 {
        data: na::Vector6::new(1.0, 1.0, 0.1, 0.1, 0.1, 0.1),
    };

    // Rotated point
    let pt2 = prt_pre.apply(&pt1);

    // Initial guess
    let prt_initial_guess = SE3 {
        data: na::Vector6::new(1.0, 1.1, 0.1, 1.0, 1.0, 0.2),
    };
    let mut optim = prt_initial_guess.get_x();

    for _i in 0..60 {
        // Result of of the point difference function
        let funct: na::SVector<f64, 3> = (optim * pt1 - pt2).fixed_view::<3, 1>(0, 0).into();

        // Stop condition residual.
        let residual = funct.norm();
        if residual < 1e-6 {
            println!("Optimization achieved with residual: {:.4}", residual);
            break;
        }

        // Rotation matrix
        let R: na::SMatrix<f64, 3, 3> = optim.fixed_view::<3, 3>(0, 0).into();

        let mut J = na::SMatrix::<f64, 3, 6>::zeros();
        J.fixed_view_mut::<3, 3>(0, 0).copy_from(&(R * I3));
        J.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(R * -skew(&p1_3)));

        // Solving for:
        // Jt * J * d = -Jt*f(x)
        // to find step
        let svd = na::linalg::SVD::new(J.transpose() * J, true, true);
        let delta = svd
            .solve(&(-J.transpose() * funct), 1e-5)
            .expect("SVD failed to find any valid solution");

        // Extract v and w
        let deltarot = delta.fixed_view::<3, 1>(3, 0);
        let deltatrans = delta.fixed_view::<3, 1>(0, 0);

        // Increment assuming I + skew(w) + t
        let mut e = I4;
        e.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(I3 + skew(&deltarot.into())));
        e.fixed_view_mut::<3, 1>(0, 3).copy_from(&deltatrans);

        // rhs update
        optim *= SE3::Exp(&SE3::Log(&e));
        // optim *= e; // Both should be possible

        let Q = SE3 {
            data: SE3::Log(&optim),
        };
        println!("X {}", Q.data);
    }
}

#[cfg(test)]
mod test1 {
    use super::*;

    #[test]
    fn sample1() {
        manifold_optim();
    }
}
