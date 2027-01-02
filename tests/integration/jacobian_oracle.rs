#![allow(clippy::cast_precision_loss)] // Test RNG/index casts are intentional.
#![allow(clippy::unreadable_literal)] // Test seeds use compact hex literals.

#[path = "../support/assertions.rs"]
mod assertions;
#[path = "../support/fd.rs"]
mod fd;

mod tests {
    use nalgebra as na;

    use rlie::edges::edge::ComputeJacobianTrait;
    use rlie::edges::impls::binary_lie_between::{
        BetweenSE2EdgeAnalytic, BetweenSE3EdgeAnalytic, BetweenSE3EdgeAutodiff,
    };
    use rlie::edges::impls::pt_lie::{PointLieSE3EdgeAnalytic, PointLieSE3EdgeAutodiff};
    use rlie::lie_types::groups::se2::SE2;
    use rlie::lie_types::groups::se3::SE3;
    use rlie::lie_types::lie::{LieTrait, TangentW};
    use rlie::vertices::vertex::{LieVertex, PointLieVertex, VertexTrait};

    const FD_EPS: f64 = 1e-6;

    fn lcg(seed: &mut u64) -> f64 {
        // deterministic [ -1, 1 )
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = ((*seed >> 11) as f64) / ((1u64 << 53) as f64); // [0,1)
        v * 2.0 - 1.0
    }

    fn tangent6(seed: &mut u64, scale_t: f64, scale_r: f64) -> [f64; 6] {
        [
            lcg(seed) * scale_t,
            lcg(seed) * scale_t,
            lcg(seed) * scale_t,
            lcg(seed) * scale_r,
            lcg(seed) * scale_r,
            lcg(seed) * scale_r,
        ]
    }
    fn tangent3(seed: &mut u64, scale_t: f64, scale_r: f64) -> [f64; 3] {
        [
            lcg(seed) * scale_t,
            lcg(seed) * scale_t,
            lcg(seed) * scale_r,
        ]
    }

    fn dm<const R: usize, const C: usize>(m: &na::SMatrix<f64, R, C>) -> na::DMatrix<f64> {
        na::DMatrix::from_iterator(R, C, m.iter().copied())
    }

    #[test]
    fn between_se3_seeded_large_error_jacobians() {
        let mut seed = 0xC0FFEEu64;
        for case in 0..5 {
            let x0 = TangentW::<SE3>::na_new(tangent6(&mut seed, 2.0, 0.8)).eexp();
            let x1 = TangentW::<SE3>::na_new(tangent6(&mut seed, 2.0, 0.8)).eexp();
            let z = TangentW::<SE3>::na_new(tangent6(&mut seed, 2.0, 0.8)).eexp();
            let v0 =
                Box::new(LieVertex::<SE3>::new(x0, true)) as rlie::vertices::vertex::BoxedVertex;
            let v1 =
                Box::new(LieVertex::<SE3>::new(x1, true)) as rlie::vertices::vertex::BoxedVertex;
            let verts = vec![v0, v1];
            let vrefs: Vec<&dyn VertexTrait> = verts
                .iter()
                .map(|v| v.as_ref() as &dyn VertexTrait)
                .collect();
            let info = <SE3 as LieTrait>::JacobianT::identity();
            let mut analytic = BetweenSE3EdgeAnalytic::try_new_raw(z, [0, 1], info).unwrap();
            let mut autodiff = BetweenSE3EdgeAutodiff::try_new_raw(z, [0, 1], info).unwrap();
            let j_num = crate::fd::numerical_jacobian(&analytic, &verts, FD_EPS);
            analytic.compute_jacobians(&vrefs);
            autodiff.compute_jacobians(&vrefs);
            let j_a = vec![
                dm(analytic.jacobians().0.as_inner()),
                dm(analytic.jacobians().1.as_inner()),
            ];
            let j_d = vec![
                dm(autodiff.jacobians().0.as_inner()),
                dm(autodiff.jacobians().1.as_inner()),
            ];
            crate::assertions::assert_blocks_close(
                &format!("BetweenSE3 seeded/large-{case}/analytic-vs-num"),
                &j_a,
                &j_num,
                5e-4,
                0.0,
            );
            crate::assertions::assert_blocks_close(
                &format!("BetweenSE3 seeded/large-{case}/autodiff-vs-num"),
                &j_d,
                &j_num,
                5e-4,
                0.0,
            );
            crate::assertions::assert_blocks_close(
                &format!("BetweenSE3 seeded/large-{case}/analytic-vs-autodiff"),
                &j_a,
                &j_d,
                1e-7,
                0.0,
            );
        }
    }

    #[test]
    fn between_se2_seeded_large_error_jacobians() {
        let mut seed = 0xBEEF1234u64;
        for case in 0..5 {
            let x0 = TangentW::<SE2>::na_new(tangent3(&mut seed, 3.0, 2.5)).eexp();
            let x1 = TangentW::<SE2>::na_new(tangent3(&mut seed, 3.0, 2.5)).eexp();
            let z = TangentW::<SE2>::na_new(tangent3(&mut seed, 3.0, 2.5)).eexp();
            let v0 =
                Box::new(LieVertex::<SE2>::new(x0, true)) as rlie::vertices::vertex::BoxedVertex;
            let v1 =
                Box::new(LieVertex::<SE2>::new(x1, true)) as rlie::vertices::vertex::BoxedVertex;
            let verts = vec![v0, v1];
            let vrefs: Vec<&dyn VertexTrait> = verts
                .iter()
                .map(|v| v.as_ref() as &dyn VertexTrait)
                .collect();
            let info = <SE2 as LieTrait>::JacobianT::identity();
            let mut analytic = BetweenSE2EdgeAnalytic::try_new_raw(z, [0, 1], info).unwrap();
            let j_num = crate::fd::numerical_jacobian(&analytic, &verts, FD_EPS);
            analytic.compute_jacobians(&vrefs);
            let j_a = vec![
                dm(analytic.jacobians().0.as_inner()),
                dm(analytic.jacobians().1.as_inner()),
            ];
            crate::assertions::assert_blocks_close(
                &format!("BetweenSE2 seeded/large-{case}/analytic-vs-num"),
                &j_a,
                &j_num,
                5e-4,
                0.0,
            );
        }
    }

    #[test]
    fn point_lie_se3_seeded_large_error_jacobians() {
        let mut seed = 0x12345678u64;
        for case in 0..5 {
            let pose = TangentW::<SE3>::na_new(tangent6(&mut seed, 2.0, 0.8)).eexp();
            let p = na::Vector3::new(
                lcg(&mut seed) * 3.0,
                lcg(&mut seed) * 3.0,
                lcg(&mut seed) * 3.0,
            );
            let m = na::Vector3::new(
                lcg(&mut seed) * 3.0,
                lcg(&mut seed) * 3.0,
                lcg(&mut seed) * 3.0,
            );
            let v0 =
                Box::new(LieVertex::<SE3>::new(pose, true)) as rlie::vertices::vertex::BoxedVertex;
            let v1 = Box::new(PointLieVertex::<SE3>::new(
                rlie::lie_types::lie::PointW::<SE3>::new(p),
                true,
            )) as rlie::vertices::vertex::BoxedVertex;
            let verts = vec![v0, v1];
            let vrefs: Vec<&dyn VertexTrait> = verts
                .iter()
                .map(|v| v.as_ref() as &dyn VertexTrait)
                .collect();
            let meas = rlie::lie_types::lie::PointW::<SE3>::new(m);
            let info =
                rlie::lie_types::lie::ActJacobianPointW::<SE3>::new(na::Matrix3::<f64>::identity());
            let mut analytic = PointLieSE3EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
            let mut autodiff = PointLieSE3EdgeAutodiff::try_new_raw(meas, [0, 1], info).unwrap();
            let j_num = crate::fd::numerical_jacobian(&analytic, &verts, FD_EPS);
            analytic.compute_jacobians(&vrefs);
            autodiff.compute_jacobians(&vrefs);
            let j_a = vec![
                dm(analytic.jacobians().0.as_inner()),
                dm(analytic.jacobians().1.as_inner()),
            ];
            let j_d = vec![
                dm(autodiff.jacobians().0.as_inner()),
                dm(autodiff.jacobians().1.as_inner()),
            ];
            crate::assertions::assert_blocks_close(
                &format!("PointLieSE3 seeded/large-{case}/analytic-vs-num"),
                &j_a,
                &j_num,
                5e-4,
                0.0,
            );
            crate::assertions::assert_blocks_close(
                &format!("PointLieSE3 seeded/large-{case}/autodiff-vs-num"),
                &j_d,
                &j_num,
                5e-4,
                0.0,
            );
            crate::assertions::assert_blocks_close(
                &format!("PointLieSE3 seeded/large-{case}/analytic-vs-autodiff"),
                &j_a,
                &j_d,
                1e-7,
                0.0,
            );
        }
    }
}

#[cfg(test)]
mod assertion_self_tests {
    use nalgebra as na;

    use crate::assertions::{
        assert_blocks_close, assert_matrix_close, assert_scalar_close, assert_vector_close,
    };

    #[test]
    fn scalar_close_passes_at_boundary() {
        assert_scalar_close("boundary", 1.0 + 1e-6, 1.0, 1e-6, 0.0);
    }

    #[test]
    fn matrix_close_passes_within_tolerance() {
        let a = na::DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let b = na::DMatrix::from_row_slice(2, 2, &[1.0 + 1e-7, 2.0, 3.0, 4.0 - 1e-7]);
        assert_matrix_close("ok", &a.as_view(), &b.as_view(), 1e-6, 0.0);
    }

    #[test]
    #[should_panic(expected = "matrix mismatch")]
    fn matrix_close_fails_on_tolerance() {
        let a = na::DMatrix::from_row_slice(1, 2, &[1.0, 2.0]);
        let b = na::DMatrix::from_row_slice(1, 2, &[1.0, 2.1]);
        assert_matrix_close("bad", &a.as_view(), &b.as_view(), 1e-3, 0.0);
    }

    #[test]
    #[should_panic(expected = "shape mismatch")]
    fn matrix_close_fails_on_shape() {
        let a = na::DMatrix::zeros(1, 2);
        let b = na::DMatrix::zeros(2, 1);
        assert_matrix_close("shape", &a.as_view(), &b.as_view(), 1e-6, 0.0);
    }

    #[test]
    fn vector_and_blocks_close_pass() {
        let v = na::DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let v2 = na::DVector::from_vec(vec![1.0, 2.0 + 1e-9, 3.0]);
        assert_vector_close("vec", &v.as_view(), &v2.as_view(), 1e-8, 0.0);

        let blocks_a = vec![na::DMatrix::identity(2, 2)];
        let blocks_b = vec![na::DMatrix::identity(2, 2)];
        assert_blocks_close("blocks", &blocks_a, &blocks_b, 0.0, 0.0);
    }
}
