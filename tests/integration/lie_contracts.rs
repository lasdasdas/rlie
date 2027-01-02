#![allow(clippy::cast_precision_loss)]

use nalgebra as na;

use rlie::io::G2oParse;
pub use rlie::lie_types::groups::se2::SE2;
pub use rlie::lie_types::groups::se3::SE3;
pub use rlie::lie_types::groups::so3::SO3;
use rlie::lie_types::lie::{LieTrait, ManifoldW, TangentW};

#[path = "../support/assertions.rs"]
mod assertions;
#[path = "../support/lie_contract.rs"]
#[macro_use]
mod lie_contract;

lie_group_contract_tests!(
    so3_contract,
    rlie::lie_types::groups::so3::SO3,
    fixture = rlie::lie_types::groups::so3::SO3
);
lie_group_contract_tests!(
    se2_contract,
    rlie::lie_types::groups::se2::SE2,
    fixture = rlie::lie_types::groups::se2::SE2
);
lie_group_contract_tests!(
    se3_contract,
    rlie::lie_types::groups::se3::SE3,
    fixture = rlie::lie_types::groups::se3::SE3
);

#[test]
fn so3_near_pi_axis_sign_regression() {
    let axis = na::Vector3::new(1.0, 2.0, -3.0).normalize();
    let theta = std::f64::consts::PI - 1e-7;
    let t = TangentW::<SO3>::new(na::SVector::<f64, 3>::new(
        axis.x * theta,
        axis.y * theta,
        axis.z * theta,
    ));
    let back = t.eexp().llog();
    let err = (t.as_inner() - back.as_inner()).norm();
    assert!(err <= 1e-6, "SO3 near-pi axis/sign err={err:e}");
}

#[test]
fn se2_hat_vee_does_not_wrap_angle() {
    for theta in [4.0, -4.0, 10.0] {
        let t = TangentW::<SE2>::na_new([0.5, -0.25, theta]);
        let back = t.hat().vee();
        let err = (t.as_inner() - back.as_inner()).norm();
        assert!(err <= 1e-12, "SE2 hat/vee wrap err={err:e} theta={theta}");
        assert_eq!(back.as_inner()[2], theta);
    }
}

#[test]
fn se3_small_angle_stability_regression() {
    for &theta in &[1e-8, 2e-8, 1e-6, 1e-4, 1e-3] {
        let t = TangentW::<SE3>::na_new([0.1, -0.2, 0.3, theta, 0.0, 0.0]);
        let back = t.eexp().llog();
        let err = (t.as_inner() - back.as_inner()).norm();
        assert!(
            err <= 1e-9,
            "SE3 small-angle roundtrip err={err:e} theta={theta}"
        );
        let jl = SE3::left_jacobian(&t);
        let jli = SE3::left_jacobian_inv(&t);
        let id = na::SMatrix::<f64, 6, 6>::identity();
        let err_inv = (jl.as_inner() * jli.as_inner() - id).norm();
        assert!(
            err_inv <= 1e-8,
            "SE3 small-angle Jl*Jl_inv err={err_inv:e} theta={theta}"
        );
    }
}

#[test]
fn se3_g2o_roundtrip() {
    let samples = [
        TangentW::<SE3>::na_new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        TangentW::<SE3>::na_new([0.1, -0.2, 0.3, 0.05, -0.02, 0.03]),
        TangentW::<SE3>::na_new([1.0, 0.5, -0.3, 0.2, -0.1, 0.15]),
    ];
    for t in &samples {
        let g = t.eexp();
        let tr = g.as_inner().fixed_view::<3, 1>(0, 3).into_owned();
        let rot = na::Rotation3::from_matrix_unchecked(
            g.as_inner().fixed_view::<3, 3>(0, 0).into_owned(),
        );
        let q = na::UnitQuaternion::from_rotation_matrix(&rot);
        let vals = [tr[0], tr[1], tr[2], q.i, q.j, q.k, q.w];
        let g2 = <ManifoldW<SE3> as G2oParse>::try_from_iterator(&vals).unwrap();
        let err = (g.inverse() * g2).llog().as_inner().norm();
        assert!(err <= 1e-10, "SE3 g2o roundtrip err={err:e}");
    }
}

#[test]
fn so3_dual_lane_parity() {
    lie_contract::check_dual_lane_parity::<SO3>();
}

#[test]
fn se2_dual_lane_parity() {
    lie_contract::check_dual_lane_parity::<SE2>();
}

#[test]
fn se3_dual_lane_parity() {
    lie_contract::check_dual_lane_parity::<SE3>();
}
