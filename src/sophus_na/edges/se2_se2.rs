#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{SE2Vertex, VertexTrait};

use crate::sophus::sophus_base::{LieAdjointTrait, LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus::sophus_functor::*;
use crate::sophus_na::lie_types::se2::SE2;
use std::rc::Rc;

pub fn right_multiply_jacobian(A: &SE2) -> <SE2 as LieTypes>::Xtype {
    let theta = A.get_t()[2];

    let ret = <SE2 as LieTypes>::Xtype::new(
        theta.cos(),
        -theta.sin(),
        0.0, //
        theta.sin(),
        theta.cos(),
        0.0, //
        0.0,
        0.0,
        1.0,
    );
    // println!("{ret}");
    ret
}

pub fn pose_composition_jacobian(A: &SE2, B: &SE2) -> <SE2 as LieTypes>::Xtype {
    let x_b = B.get_t()[0];
    let y_b = B.get_t()[1];
    let theta_a = A.get_t()[2];

    let theta_a = A.get_t()[2];
    let x_b = B.get_translation()[0];
    let y_b = B.get_translation()[1];

    assert!((theta_a - A.data.rotation.angle()).abs() < 1e-3);
    assert!((x_b - B.get_translation()[0]).abs() < 1e-3);
    assert!((y_b - B.get_translation()[1]).abs() < 1e-3);

    let mut ret = <SE2 as LieTypes>::Xtype::identity();
    ret[(0, 2)] = -x_b * theta_a.sin() - y_b * theta_a.cos();
    ret[(1, 2)] = x_b * theta_a.cos() - y_b * theta_a.sin();
    ret
}
#[derive(Clone)]
pub struct EdgeSE2SE2Marker;
pub type EdgeSE2SE2 = BaseEdge<SE2, 3, 3, 2, EdgeSE2SE2Marker>;
impl EdgeTrait for EdgeSE2SE2 {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let measinv = self.data.inverse();
        let E = SE2::from_x(&(measinv.get_x() * v1.data.inverse().get_x() * v2.data.get_x()));

        let A = self.data.inverse();
        let B = SE2::from_x(&(v1.data.inverse().get_x() * v2.data.get_x()));
        let j1 = -E.adjoint_matrix()
            * pose_composition_jacobian(&A, &B)
            * (-right_multiply_jacobian(&A));

        let A = SE2::from_x(
            &(self.data.inverse().get_x() * v1.data.inverse().get_x() * v2.data.get_x()),
        );
        let j2 = -E.adjoint_matrix() * right_multiply_jacobian(&A);

        assert_no_nan!(j1);
        assert_no_nan!(j2);

        vec![smatrix_to_dmatrix(&j1), smatrix_to_dmatrix(&j2)]

        // let measinv = self.data.inverse();
        // let E = SE2::from_x(&(measinv.get_x() * v1.data.inverse().get_x() * v2.data.get_x()));
        //
        // let J1 = -E.left_jacobian_inv() * measinv.adjoint_matrix();
        // let J2 = E.right_jacobian_inv();
        //
        // vec![smatrix_to_dmatrix(&(J1)), smatrix_to_dmatrix(&(J2))]
        // G2O implementation

        // let thetai = v1.data.data.rotation.angle();
        //
        // assert!((thetai - v1.data.get_t()[2]).abs() < 1e-4);
        // let dt = v2.data.data.translation.vector - v1.data.data.translation.vector;
        //
        // let si = thetai.sin();
        // let ci = thetai.cos();
        //
        // let Xi = <SE2 as LieTypes>::Adjtype::new(
        //     -ci,
        //     -si,
        //     -si * dt[0] + ci * dt[1],
        //     si,
        //     -ci,
        //     -ci * dt[0] - si * dt[1],
        //     0.0,
        //     0.0,
        //     -1.0,
        // );
        // let Xj = <SE2 as LieTypes>::Adjtype::new(
        //     ci, si, 0.0, //
        //     -si, ci, 0.0, //
        //     0.0, 0.0, 1.0,
        // );
        //
        // let rmean = self.data.inverse();
        // let rot = rmean.data.rotation.to_rotation_matrix().into_inner();
        //
        // let mut z = <SE2 as LieTypes>::Adjtype::zeros();
        // z.fixed_view_mut::<2, 2>(0, 0).copy_from(&rot);
        // z[(2, 2)] = 1.0;
        // let m = smatrix_to_dmatrix(&(z * Xi));
        // println!("jac1{m}");
        // vec![smatrix_to_dmatrix(&(z * Xi)), smatrix_to_dmatrix(&(z * Xj))]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let val = self.data.get_x().try_inverse().unwrap()
            * (v1.data.get_x().try_inverse().unwrap() * v2.data.get_x());
        assert_no_nan!(val);
        //println!("{val}");
        let E = SE2::Log(&val);
        svec_to_dvec(&E)
    }
}

// A silly autodiff implementation:
//
//
impl EdgeSE2SE2 {
    fn get_jacobians_auto(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let e_inv = self.data.inverse().get_x();
        let v1x_inv = v1.data.get_x().try_inverse().unwrap();
        let v2x = v2.data.get_x();

        let fv1: Functor<3, 3> = Functor {
            fun: Rc::new(move |input: &na::SVector<f64, 3>| {
                let x1_inv = SE2::Exp(input).try_inverse().unwrap();
                SE2::Log(&(e_inv * x1_inv * v2x))
            }),
            fun_j: None,
        };

        let fv2: Functor<3, 3> = Functor {
            fun: Rc::new(move |input: &na::SVector<f64, 3>| {
                let x2 = SE2::Exp(input);
                SE2::Log(&(e_inv * v1x_inv * x2))
            }),
            fun_j: None,
        };

        let v1t = v1.data.get_t();
        let v2t = v2.data.get_t();

        vec![
            smatrix_to_dmatrix(&fv1.jacobian_at_auto(v1t)),
            smatrix_to_dmatrix(&fv2.jacobian_at_auto(v2t)),
        ]
    }
}
