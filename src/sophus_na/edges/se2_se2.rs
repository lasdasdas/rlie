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

#[derive(Clone)]
pub struct EdgeSE2SE2Marker;
pub type EdgeSE2SE2 = BaseEdge<SE2, 3, 3, 2, EdgeSE2SE2Marker>;
impl EdgeTrait for EdgeSE2SE2 {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE3 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE3 vertex failed to cast");

        let measinv = self.data.inverse();
        let E = SE2::from_x(&(measinv.get_x() * v1.data.inverse().get_x() * v2.data.get_x()));

        let J1 = -E.left_jacobian_inv() * measinv.adjoint_matrix();
        let J2 = E.right_jacobian_inv();

        let a = vec![smatrix_to_dmatrix(&(J1)), smatrix_to_dmatrix(&(J2))];
        return a;
        // double thetai = vi->estimate().rotation().angle();
        //
        // Vector2 dt = vj->estimate().translation() - vi->estimate().translation();
        // double si = std::sin(thetai), ci = std::cos(thetai);
        //
        // _jacobianOplusXi <<
        // -ci, -si, -si * dt.x() + ci * dt.y(), si, -ci,
        //     -ci * dt.x() - si * dt.y(), 0, 0, -1;
        //
        // _jacobianOplusXj << ci, si, 0, -si, ci, 0, 0, 0, 1;
        //
        // const SE2& rmean = _inverseMeasurement;
        // Matrix3 z;
        // z.block<2, 2>(0, 0) = rmean.rotation().toRotationMatrix();
        // z.col(2) << cst(0.), cst(0.), cst(1.);
        // z.row(2).head<2>() << cst(0.), cst(0.);
        // _jacobianOplusXi = z * _jacobianOplusXi;
        // _jacobianOplusXj = z * _jacobianOplusXj;

        let thetai = v1.data.data.rotation.angle();
        let dt = v2.data.data.translation.vector - v1.data.data.translation.vector;

        let si = thetai.sin();
        let ci = thetai.cos();

        let Xi = <SE2 as LieTypes>::Adjtype::new(
            -ci,
            -si,
            -si * dt[0] + ci * dt[1],
            si,
            -ci,
            -ci * dt[0] - si * dt[1],
            0.0,
            0.0,
            -1.0,
        );
        let Xj = <SE2 as LieTypes>::Adjtype::new(
            ci, si, 0.0, //
            -si, ci, 0.0, //
            0.0, 0.0, 1.0,
        );

        let rmean = self.data.inverse();
        let rot = rmean.data.rotation.to_rotation_matrix().into_inner();

        let mut z = <SE2 as LieTypes>::Adjtype::zeros();
        z.fixed_view_mut::<2, 2>(0, 0).copy_from(&rot);
        z[(2, 2)] = 1.0;

        let a = vec![smatrix_to_dmatrix(&(z * Xi)), smatrix_to_dmatrix(&(z * Xj))];
        // let a = vec![
        //     smatrix_to_dmatrix(&(self.data.right_jacobian_inv())),
        //     smatrix_to_dmatrix(&(<SE2 as LieTypes>::Adjtype::identity())),
        // ];
        // let b = self.get_jacobians_auto(v);
        //
        // let b = self.get_jacobians_auto(v);
        // // println!("a{}", a[0]);
        // // println!("b{}", b[0]);
        a
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("PointVertex failed to cast");

        assert_no_nan!(
            &(self.data.inverse().get_x() * (v1.data.inverse().get_x() * v2.data.get_x()))
        );
        let E = SE2::Log(
            &(self.data.inverse().get_x() * (v1.data.inverse().get_x() * v2.data.get_x())),
        );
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
        //println!("einv{e_inv}");
        let v1x_inv = v1.data.get_x().try_inverse().unwrap();
        let v2x = v2.data.get_x();
        //println!("vx1inv{v1x_inv}");
        //println!("vx2{v2x}");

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
// fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
//     let se2_vertex1 = v[0]
//         .as_any()
//         .downcast_ref::<SE2Vertex>()
//         .expect("SE2 vertex failed to cast");
//
//     let se2_vertex2 = v[1]
//         .as_any()
//         .downcast_ref::<SE2Vertex>()
//         .expect("SE2 vertex failed to cast");
//
//     let E = SE2::from_x(
//         &(self.data.inverse().get_x()
//             * (se2_vertex1.data.inverse().get_x() * se2_vertex2.data.get_x())),
//     );
//
//     let d = SE2::from_x(
//         &(se2_vertex1.data.inverse().get_x()
//             * se2_vertex2.data.get_x()
//             * self.data.inverse().get_x()),
//     );
//     // let Erjinv = E.right_jacobian_inv();
//     assert_no_nan!(E.get_x());
//     assert_no_nan!(d.get_x());
//     // assert_no_nan!(Erjinv);
//     assert_no_nan!(d.adjoint_matrix());
//
//     let j1 = -d.right_jacobian_inv();
//     let j2 = E.right_jacobian_inv();
//
//     assert_no_nan!(j1);
//     assert_no_nan!(j2);
//
//     vec![smatrix_to_dmatrix(&j1), smatrix_to_dmatrix(&j2)]
// }
