#![allow(clippy::cast_precision_loss)] // Test RNG/index casts are intentional.
#![allow(clippy::unreadable_literal)] // Test seeds use compact hex literals.

#[path = "../support/assertions.rs"]
mod assertions;

mod tests {
    use nalgebra as na;

    use rlie::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait};
    use rlie::edges::impls::binary_lie_between::{
        BetweenSE2EdgeAnalytic, BetweenSE3EdgeAnalytic, BetweenSE3EdgeAutodiff,
    };
    use rlie::edges::impls::cam_edge::{PointCam3dEdgeAnalytic, PointCam3dEdgeAutodiff};
    use rlie::edges::impls::cam_relative_edge::CamRelativeSE3EdgeAnalytic;
    use rlie::edges::impls::cam_relative_scale_free_edge::{
        CamRelativeScaleFreeSE3EdgeAnalytic, CamRelativeScaleFreeSE3EdgeAutodiff,
    };
    use rlie::edges::impls::pt_lie::{
        PointLieSE2EdgeAnalytic, PointLieSE2EdgeAutodiff, PointLieSE3EdgeAnalytic,
        PointLieSE3EdgeAutodiff,
    };
    use rlie::edges::impls::unary_lie::{UnarySE2EdgeAnalytic, UnarySE3EdgeAnalytic};
    use rlie::lie_types::groups::se2::SE2;
    use rlie::lie_types::groups::se3::SE3;
    use rlie::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use rlie::lie_types::matrix::SqMatrixTrait;
    use rlie::vertices::vertex::{CamVertex, LieVertex, PointLieVertex, VertexTrait};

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

    fn eval_residual<E: EdgeEvaluateTrait + ?Sized>(
        edge: &E,
        vertices: &[&dyn VertexTrait],
    ) -> na::DVector<f64> {
        edge.get_residual(vertices)
    }

    fn numerical_jacobian<E: EdgeEvaluateTrait + ?Sized>(
        edge: &E,
        vertices: &[rlie::vertices::vertex::BoxedVertex],
    ) -> Vec<na::DMatrix<f64>> {
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = vertices
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let r0 = eval_residual(edge, &vrefs);
        let m = r0.len();
        let mut blocks = Vec::with_capacity(vertices.len());
        for (vi, v) in vertices.iter().enumerate() {
            let n = v.get_optim_size();
            let mut j = na::DMatrix::<f64>::zeros(m, n);
            for k in 0..n {
                let mut vp = v.clone_as_box();
                let mut vm = v.clone_as_box();
                let mut dp = na::DVector::<f64>::zeros(n);
                let mut dm = na::DVector::<f64>::zeros(n);
                dp[k] = FD_EPS;
                dm[k] = -FD_EPS;
                vp.delta_update(&dp);
                vm.delta_update(&dm);

                let mut refs_p: Vec<&dyn rlie::vertices::vertex::VertexTrait> = vertices
                    .iter()
                    .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
                    .collect();
                let mut refs_m: Vec<&dyn rlie::vertices::vertex::VertexTrait> = vertices
                    .iter()
                    .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
                    .collect();
                refs_p[vi] = vp.as_ref();
                refs_m[vi] = vm.as_ref();
                let rp = eval_residual(edge, &refs_p);
                let rm = eval_residual(edge, &refs_m);
                let col = (rp - rm) / (2.0 * FD_EPS);
                j.set_column(k, &col);
            }
            blocks.push(j);
        }
        blocks
    }

    fn dm<const R: usize, const C: usize>(m: &na::SMatrix<f64, R, C>) -> na::DMatrix<f64> {
        na::DMatrix::from_iterator(R, C, m.iter().copied())
    }

    #[test]
    fn between_se2_jacobians_match_oracle() {
        let v0 = Box::new(LieVertex::<SE2>::new(ManifoldW::<SE2>::identity(), true))
            as rlie::vertices::vertex::BoxedVertex;
        let v1 = Box::new(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([0.5, -0.2, 0.3]).eexp(),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = vec![v0, v1];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = TangentW::<SE2>::na_new([0.4, -0.1, 0.25]).eexp();
        let info = <SE2 as LieTrait>::JacobianT::identity();
        let mut analytic = BetweenSE2EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        let j_num = numerical_jacobian(&analytic, &verts);
        analytic.compute_jacobians(&vrefs);
        let j_a = vec![
            dm(analytic.jacobians().0.as_inner()),
            dm(analytic.jacobians().1.as_inner()),
        ];
        crate::assertions::assert_blocks_close(
            "BetweenSE2 normal/analytic-vs-num",
            &j_a,
            &j_num,
            2e-5,
            0.0,
        );
    }

    #[test]
    fn between_se3_jacobians_match_oracle() {
        let v0 = Box::new(LieVertex::<SE3>::new(ManifoldW::<SE3>::identity(), true))
            as rlie::vertices::vertex::BoxedVertex;
        let v1 = Box::new(LieVertex::<SE3>::new(
            TangentW::<SE3>::na_new([0.2, -0.1, 0.3, 0.05, -0.02, 0.1]).eexp(),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = vec![v0, v1];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = TangentW::<SE3>::na_new([0.18, -0.12, 0.28, 0.04, -0.03, 0.09]).eexp();
        let info = <SE3 as LieTrait>::JacobianT::identity();
        let mut analytic = BetweenSE3EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        let mut autodiff = BetweenSE3EdgeAutodiff::try_new_raw(meas, [0, 1], info).unwrap();
        let j_num = numerical_jacobian(&analytic, &verts);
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
            "BetweenSE3 normal/analytic-vs-num",
            &j_a,
            &j_num,
            3e-5,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "BetweenSE3 normal/autodiff-vs-num",
            &j_d,
            &j_num,
            3e-5,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "BetweenSE3 normal/analytic-vs-autodiff",
            &j_a,
            &j_d,
            1e-8,
            0.0,
        );
    }

    #[test]
    fn point_lie_se2_jacobians_match_oracle() {
        // vertex order is (LieVertex, PointLieVertex)
        let v0 = Box::new(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([0.3, -0.1, 0.2]).eexp(),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let v1 = Box::new(PointLieVertex::<SE2>::new(
            rlie::lie_types::lie::PointW::<SE2>::new(na::Vector2::new(1.0, 2.0)),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = vec![v0, v1];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = rlie::lie_types::lie::PointW::<SE2>::new(na::Vector2::new(0.7, 1.8));
        let info =
            rlie::lie_types::lie::ActJacobianPointW::<SE2>::new(na::Matrix2::<f64>::identity());
        let mut analytic = PointLieSE2EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        let mut autodiff = PointLieSE2EdgeAutodiff::try_new_raw(meas, [0, 1], info).unwrap();
        let j_num = numerical_jacobian(&analytic, &verts);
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
            "PointLieSE2 normal/analytic-vs-num",
            &j_a,
            &j_num,
            2e-5,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "PointLieSE2 normal/autodiff-vs-num",
            &j_d,
            &j_num,
            2e-5,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "PointLieSE2 normal/analytic-vs-autodiff",
            &j_a,
            &j_d,
            1e-8,
            0.0,
        );
    }

    #[test]
    fn point_lie_se3_jacobians_match_oracle() {
        // vertex order is (LieVertex, PointLieVertex)
        let v0 = Box::new(LieVertex::<SE3>::new(
            TangentW::<SE3>::na_new([0.1, -0.2, 0.3, 0.05, 0.02, -0.03]).eexp(),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let v1 = Box::new(PointLieVertex::<SE3>::new(
            rlie::lie_types::lie::PointW::<SE3>::new(na::Vector3::new(1.0, 2.0, 3.0)),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = vec![v0, v1];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = rlie::lie_types::lie::PointW::<SE3>::new(na::Vector3::new(0.8, 2.2, 2.7));
        let info =
            rlie::lie_types::lie::ActJacobianPointW::<SE3>::new(na::Matrix3::<f64>::identity());
        let mut analytic = PointLieSE3EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        let mut autodiff = PointLieSE3EdgeAutodiff::try_new_raw(meas, [0, 1], info).unwrap();
        let j_num = numerical_jacobian(&analytic, &verts);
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
            "PointLieSE3 normal/analytic-vs-num",
            &j_a,
            &j_num,
            2e-5,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "PointLieSE3 normal/autodiff-vs-num",
            &j_d,
            &j_num,
            2e-5,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "PointLieSE3 normal/analytic-vs-autodiff",
            &j_a,
            &j_d,
            1e-8,
            0.0,
        );
    }

    #[test]
    fn unary_se3_jacobian_matches_oracle() {
        let v0 = Box::new(LieVertex::<SE3>::new(
            TangentW::<SE3>::na_new([0.2, 0.0, -0.1, 0.1, -0.05, 0.2]).eexp(),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = vec![v0];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = TangentW::<SE3>::na_new([0.18, 0.02, -0.12, 0.09, -0.04, 0.18]).eexp();
        let info = <SE3 as LieTrait>::JacobianT::identity();
        let mut analytic = UnarySE3EdgeAnalytic::try_new_raw(meas, [0], info).unwrap();
        let j_num = numerical_jacobian(&analytic, &verts);
        analytic.compute_jacobians(&vrefs);
        let j_a = vec![dm(analytic.jacobians().0.as_inner())];
        crate::assertions::assert_blocks_close(
            "UnarySE3 normal/analytic-vs-num",
            &j_a,
            &j_num,
            3e-5,
            0.0,
        );
    }

    #[test]
    fn unary_se2_jacobian_matches_oracle() {
        let v0 = Box::new(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([0.2, -0.1, 0.3]).eexp(),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = vec![v0];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = TangentW::<SE2>::na_new([0.18, -0.08, 0.28]).eexp();
        let info = <SE2 as LieTrait>::JacobianT::identity();
        let mut analytic = UnarySE2EdgeAnalytic::try_new_raw(meas, [0], info).unwrap();
        let j_num = numerical_jacobian(&analytic, &verts);
        analytic.compute_jacobians(&vrefs);
        let j_a = vec![dm(analytic.jacobians().0.as_inner())];
        crate::assertions::assert_blocks_close(
            "UnarySE2 normal/analytic-vs-num",
            &j_a,
            &j_num,
            2e-5,
            0.0,
        );
    }

    #[test]
    fn unary_se3_analytic_matches_autodiff() {
        let v0 = Box::new(LieVertex::<SE3>::new(
            TangentW::<SE3>::na_new([0.2, 0.0, -0.1, 0.1, -0.05, 0.2]).eexp(),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = [v0];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = TangentW::<SE3>::na_new([0.18, 0.02, -0.12, 0.09, -0.04, 0.18]).eexp();
        let info = <SE3 as LieTrait>::JacobianT::identity();
        let mut analytic = UnarySE3EdgeAnalytic::try_new_raw(meas, [0], info).unwrap();
        let mut autodiff = rlie::edges::impls::unary_lie::UnaryEdgeAutodiff::<
            rlie::lie_types::groups::se3::SE3,
        >::try_new_raw(meas, [0], info)
        .unwrap();
        analytic.compute_jacobians(&vrefs);
        autodiff.compute_jacobians(&vrefs);
        let j_a = vec![dm(analytic.jacobians().0.as_inner())];
        let j_d = vec![dm(autodiff.jacobians().0.as_inner())];
        crate::assertions::assert_blocks_close(
            "UnarySE3 normal/analytic-vs-autodiff",
            &j_a,
            &j_d,
            1e-8,
            0.0,
        );
    }

    #[test]
    fn unary_se2_analytic_matches_autodiff() {
        let v0 = Box::new(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([0.2, -0.1, 0.3]).eexp(),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = [v0];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = TangentW::<SE2>::na_new([0.18, -0.08, 0.28]).eexp();
        let info = <SE2 as LieTrait>::JacobianT::identity();
        let mut analytic = UnarySE2EdgeAnalytic::try_new_raw(meas, [0], info).unwrap();
        let mut autodiff = rlie::edges::impls::unary_lie::UnaryEdgeAutodiff::<
            rlie::lie_types::groups::se2::SE2,
        >::try_new_raw(meas, [0], info)
        .unwrap();
        analytic.compute_jacobians(&vrefs);
        autodiff.compute_jacobians(&vrefs);
        let j_a = vec![dm(analytic.jacobians().0.as_inner())];
        let j_d = vec![dm(autodiff.jacobians().0.as_inner())];
        crate::assertions::assert_blocks_close(
            "UnarySE2 normal/analytic-vs-autodiff",
            &j_a,
            &j_d,
            1e-8,
            0.0,
        );
    }

    #[test]
    fn point_cam_jacobians_match_oracle() {
        let intr = rlie::vertices::vertex::CameraIntrinsics {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            baseline: 0.0,
        };
        let cam = CamVertex::new_with_storage(ManifoldW::<SE3>::identity(), false, intr);
        let v_cam = Box::new(cam) as rlie::vertices::vertex::BoxedVertex;
        let v_pt = Box::new(PointLieVertex::<SE3>::new(
            rlie::lie_types::lie::PointW::<SE3>::new(na::Vector3::new(0.2, -0.1, 2.0)),
            true,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = vec![v_pt, v_cam];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = rlie::lie_types::lie::PointW::<SE2>::new(na::Vector2::new(370.0, 215.0));
        let info = na::Matrix2::<f64>::identity();
        let mut analytic = PointCam3dEdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        let mut autodiff = PointCam3dEdgeAutodiff::try_new_raw(meas, [0, 1], info).unwrap();
        let j_num = numerical_jacobian(&analytic, &verts);
        analytic.compute_jacobians(&vrefs);
        autodiff.compute_jacobians(&vrefs);
        let j_a = vec![
            na::DMatrix::from_iterator(2, 3, analytic.jacobians().0.iter().copied()),
            na::DMatrix::from_iterator(2, 6, analytic.jacobians().1.iter().copied()),
        ];
        let j_d = vec![
            na::DMatrix::from_iterator(2, 3, autodiff.jacobians().0.iter().copied()),
            na::DMatrix::from_iterator(2, 6, autodiff.jacobians().1.iter().copied()),
        ];
        crate::assertions::assert_blocks_close(
            "PointCam3d normal/analytic-vs-num",
            &j_a,
            &j_num,
            2e-3,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "PointCam3d normal/autodiff-vs-num",
            &j_d,
            &j_num,
            2e-3,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "PointCam3d normal/analytic-vs-autodiff",
            &j_a,
            &j_d,
            1e-8,
            0.0,
        );
    }

    #[test]
    fn cam_relative_se3_jacobian_matches_oracle() {
        let intr = rlie::vertices::vertex::CameraIntrinsics {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            baseline: 0.0,
        };
        let v0 = Box::new(CamVertex::new_with_storage(
            ManifoldW::<SE3>::identity(),
            true,
            intr,
        )) as rlie::vertices::vertex::BoxedVertex;
        let v1 = Box::new(CamVertex::new_with_storage(
            TangentW::<SE3>::na_new([0.2, -0.1, 0.4, 0.05, -0.02, 0.1]).eexp(),
            true,
            intr,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = vec![v0, v1];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = TangentW::<SE3>::na_new([0.18, -0.09, 0.39, 0.04, -0.02, 0.09]).eexp();
        let info = <SE3 as LieTrait>::JacobianT::identity();
        let mut analytic = CamRelativeSE3EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        let j_num = numerical_jacobian(&analytic, &verts);
        analytic.compute_jacobians(&vrefs);
        let j_a = vec![
            dm(analytic.jacobians().0.as_inner()),
            dm(analytic.jacobians().1.as_inner()),
        ];
        crate::assertions::assert_blocks_close(
            "CamRelativeSE3 normal/analytic-vs-num",
            &j_a,
            &j_num,
            3e-5,
            0.0,
        );
    }

    #[test]
    fn cam_relative_se3_analytic_matches_autodiff() {
        let intr = rlie::vertices::vertex::CameraIntrinsics {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            baseline: 0.0,
        };
        let v0 = Box::new(CamVertex::new_with_storage(
            ManifoldW::<SE3>::identity(),
            true,
            intr,
        )) as rlie::vertices::vertex::BoxedVertex;
        let v1 = Box::new(CamVertex::new_with_storage(
            TangentW::<SE3>::na_new([0.2, -0.1, 0.4, 0.05, -0.02, 0.1]).eexp(),
            true,
            intr,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = [v0, v1];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = TangentW::<SE3>::na_new([0.18, -0.09, 0.39, 0.04, -0.02, 0.09]).eexp();
        let info = <SE3 as LieTrait>::JacobianT::identity();
        let mut analytic = CamRelativeSE3EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        let mut autodiff =
            rlie::edges::impls::cam_relative_edge::CamRelativeSE3EdgeAutodiff::try_new_raw(
                meas,
                [0, 1],
                info,
            )
            .unwrap();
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
            "CamRelativeSE3 normal/analytic-vs-autodiff",
            &j_a,
            &j_d,
            1e-8,
            0.0,
        );
    }

    #[test]
    fn cam_relative_scalefree_se3_jacobians_match_oracle() {
        let intr = rlie::vertices::vertex::CameraIntrinsics {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            baseline: 0.0,
        };
        let v0 = Box::new(CamVertex::new_with_storage(
            ManifoldW::<SE3>::identity(),
            true,
            intr,
        )) as rlie::vertices::vertex::BoxedVertex;
        let v1 = Box::new(CamVertex::new_with_storage(
            TangentW::<SE3>::na_new([0.3, -0.1, 0.8, 0.02, -0.01, 0.05]).eexp(),
            true,
            intr,
        )) as rlie::vertices::vertex::BoxedVertex;
        let verts = vec![v0, v1];
        let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
            .iter()
            .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
            .collect();
        let meas = TangentW::<SE3>::na_new([0.28, -0.12, 0.75, 0.02, -0.01, 0.05]).eexp();
        let info = <SE3 as LieTrait>::JacobianT::identity();
        let mut analytic =
            CamRelativeScaleFreeSE3EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        let mut autodiff =
            CamRelativeScaleFreeSE3EdgeAutodiff::try_new_raw(meas, [0, 1], info).unwrap();
        let j_num = numerical_jacobian(&analytic, &verts);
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
            "CamRelativeScaleFreeSE3 normal/analytic-vs-num",
            &j_a,
            &j_num,
            5e-4,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "CamRelativeScaleFreeSE3 normal/autodiff-vs-num",
            &j_d,
            &j_num,
            5e-4,
            0.0,
        );
        crate::assertions::assert_blocks_close(
            "CamRelativeScaleFreeSE3 normal/analytic-vs-autodiff",
            &j_a,
            &j_d,
            1e-6,
            0.0,
        );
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
            let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
                .iter()
                .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
                .collect();
            let info = <SE3 as LieTrait>::JacobianT::identity();
            let mut analytic = BetweenSE3EdgeAnalytic::try_new_raw(z, [0, 1], info).unwrap();
            let mut autodiff = BetweenSE3EdgeAutodiff::try_new_raw(z, [0, 1], info).unwrap();
            let j_num = numerical_jacobian(&analytic, &verts);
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
            let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
                .iter()
                .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
                .collect();
            let info = <SE2 as LieTrait>::JacobianT::identity();
            let mut analytic = BetweenSE2EdgeAnalytic::try_new_raw(z, [0, 1], info).unwrap();
            let j_num = numerical_jacobian(&analytic, &verts);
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
            let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts
                .iter()
                .map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait)
                .collect();
            let meas = rlie::lie_types::lie::PointW::<SE3>::new(m);
            let info =
                rlie::lie_types::lie::ActJacobianPointW::<SE3>::new(na::Matrix3::<f64>::identity());
            let mut analytic = PointLieSE3EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
            let mut autodiff = PointLieSE3EdgeAutodiff::try_new_raw(meas, [0, 1], info).unwrap();
            let j_num = numerical_jacobian(&analytic, &verts);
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
