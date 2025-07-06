#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{SE3Vertex, VertexTrait};

use crate::sophus::sophus_base::{LieAdjointTrait, LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus_na::lie_types::se3::SE3;

use crate::sophus::sophus_functor::*;
use std::rc::Rc;

#[derive(Clone)]
pub struct EdgeSE3SE3Marker;
pub type EdgeSE3SE3 = BaseEdge<SE3, 6, 7, 2, EdgeSE3SE3Marker>;
impl EdgeTrait for EdgeSE3SE3 {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let se3_vertex1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let se3_vertex2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let E = SE3::from_x(
            &(self.data.inverse().get_x()
                * (se3_vertex1.data.inverse().get_x() * se3_vertex2.data.get_x())),
        );

        let d = SE3::from_x(&(se3_vertex2.data.inverse().get_x() * se3_vertex1.data.get_x()));
        let Erjinv = E.right_jacobian_inv();
        assert_no_nan!(E.get_x());
        assert_no_nan!(d.get_x());
        assert_no_nan!(Erjinv);
        assert_no_nan!(d.adjoint_matrix());

        let j1 = -d.adjoint_matrix() * E.right_jacobian_inv();
        let j2 = E.right_jacobian_inv();

        assert_no_nan!(j1);
        assert_no_nan!(j2);
        vec![smatrix_to_dmatrix(&j1), smatrix_to_dmatrix(&j2)]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let se3_vertex1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let se3_vertex2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("PointVertex failed to cast");

        let E = SE3::Log(
            &(self.data.inverse().get_x()
                * (se3_vertex1.data.inverse().get_x() * se3_vertex2.data.get_x())),
        );
        svec_to_dvec(&E)
    }
}
impl EdgeSE3SE3 {
    fn get_jacobians_auto(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE2 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE2 vertex failed to cast");

        let e_inv = self.data.inverse().get_x();
        let v1x_inv = v1.data.get_x().try_inverse().unwrap();
        let v2x = v2.data.get_x();

        let fv1: Functor<6, 6> = Functor {
            fun: Rc::new(move |input: &na::SVector<f64, 6>| {
                let x1_inv = SE3::Exp(input).try_inverse().unwrap();
                SE3::Log(&(e_inv * x1_inv * v2x))
            }),
            fun_j: None,
        };

        let fv2: Functor<6, 6> = Functor {
            fun: Rc::new(move |input: &na::SVector<f64, 6>| {
                let x2 = SE3::Exp(input);
                SE3::Log(&(e_inv * v1x_inv * x2))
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
impl EdgeSE3SE3 {
    fn get_jacobians_auto2(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE2 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE2 vertex failed to cast");

        let e_inv = self.data.inverse().get_x();
        let v1x_inv = v1.data.get_x().try_inverse().unwrap();
        let v1x = v1.data.get_x();
        let v2x = v2.data.get_x();

        let fv1: Functor<6, 6> = Functor {
            fun: Rc::new(move |input: &na::SVector<f64, 6>| {
                let x1_inv = (v1x * SE3::Exp(input)).try_inverse().unwrap();
                SE3::Log(&(e_inv * x1_inv * v2x))
            }),
            fun_j: None,
        };

        let fv2: Functor<6, 6> = Functor {
            fun: Rc::new(move |input: &na::SVector<f64, 6>| {
                let x2 = v2x * SE3::Exp(input);
                SE3::Log(&(e_inv * v1x_inv * x2))
            }),
            fun_j: None,
        };

        let mut v1t = v1.data.get_t();
        let mut v2t = v2.data.get_t();

        v1t.fill(0.0);
        v2t.fill(0.0);

        vec![
            smatrix_to_dmatrix(&fv1.jacobian_at_auto(v1t)),
            smatrix_to_dmatrix(&fv2.jacobian_at_auto(v2t)),
        ]
    }
}
