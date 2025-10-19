#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{SE3Vertex, VertexTrait};

use crate::sophus::sophus_base::{LieAdjointTrait, LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus::sophus_functor::Functor;
use crate::sophus_na::lie_types::se3::SE3;

use std::rc::Rc;

#[derive(Clone)]
pub struct EdgeSE3SE3ExpMarker;
pub type EdgeSE3SE3Exp = BaseEdge<SE3, 6, 7, 2, EdgeSE3SE3ExpMarker>;
impl EdgeTrait for EdgeSE3SE3Exp {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let (A, B) = EdgeSE3SE3Exp::eval_jac(&self.data, &v1.data, &v2.data);

        vec![smatrix_to_dmatrix(&A), smatrix_to_dmatrix(&B)]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("PointVertex failed to cast");

        let e = EdgeSE3SE3Exp::eval_residual(&self.data, &v1.data, &v2.data);
        svec_to_dvec(&e)
    }
}

impl EdgeSE3SE3Exp {
    fn eval_residual(meas: &SE3, v1: &SE3, v2: &SE3) -> na::SMatrix<f64, 6, 1> {
        let E = meas.inverse() * v1.inverse() * (*v2);
        E.LogD()
    }
    fn eval_jac(
        meas: &SE3,
        v1: &SE3,
        v2: &SE3,
    ) -> (na::SMatrix<f64, 6, 6>, na::SMatrix<f64, 6, 6>) {
        let v1 = *v1;
        let v2 = *v2;
        let meas = *meas;

        let f1: Functor<6, 6> = Functor {
            fun: Rc::new(move |input: &na::SVector<f64, 6>| {
                let d = SE3::from_x(&SE3::Exp(input));

                EdgeSE3SE3Exp::eval_residual(&meas, &(v1 * d), &v2)
            }),
            fun_j: None,
        };

        let f2: Functor<6, 6> = Functor {
            fun: Rc::new(move |input: &na::SVector<f64, 6>| {
                let d = SE3::from_x(&SE3::Exp(input));

                EdgeSE3SE3Exp::eval_residual(&meas, &v1, &(v2 * d))
            }),
            fun_j: None,
        };

        let A = f1.jacobian_at_auto(na::SVector::<f64, 6>::zeros());
        let B = f2.jacobian_at_auto(na::SVector::<f64, 6>::zeros());
        (A, B)
    }
}
