use crate::io::{G2oParse, ParseError};
use crate::lie_types::composition::CompositionSE3;
use crate::lie_types::groups::so3::SO3;
use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, JacobianW, LieTrait, ManifoldW, PointW,
    TangentW, assert_lie_shapes_all,
};
use crate::lie_types::matrix::ScalarMatrix;
use crate::lie_types::scalar::{LieScalar, RealLift, RealPart};
use crate::na::types::{OMatrixf, OVectorf};

#[derive(Debug, Copy, Clone)]
pub struct SE3<S: LieScalar + RealLift + RealPart + 'static = f64>(
    core::marker::PhantomData<fn() -> S>,
);

impl<S: LieScalar + RealLift + RealPart + 'static> SE3<S> {
    fn skew3(v: OVectorf<S, 3>) -> OMatrixf<S, 3, 3> {
        TangentW::<SO3<S>>::new(v).hat().into_inner()
    }
}

impl<S: LieScalar + RealLift + RealPart + 'static> ManifoldW<SE3<S>> {
    #[must_use]
    pub fn get_rotation(&self) -> ActJacobianPointW<SE3<S>> {
        ActJacobianPointW::<SE3<S>>::new(self.as_inner().fixed_view::<3, 3>(0, 0).into_owned())
    }

    #[must_use]
    pub fn get_translation(&self) -> PointW<SE3<S>> {
        PointW::<SE3<S>>::new(self.as_inner().fixed_view::<3, 1>(0, 3).into_owned())
    }
}

//JLBlanco 2.20: A tutorial on SE(3) transformation parameterizations and on-manifold optimization
// quaternion is in  x y z w
#[allow(clippy::similar_names)]
fn xyzquat_to_manifold(a: &OVectorf<f64, 7>) -> ManifoldW<SE3> {
    let x = a[0];
    let y = a[1];
    let z = a[2];

    let qw = a[6];
    let qx = a[3];
    let qy = a[4];
    let qz = a[5];
    let n2 = qw * qw + qx * qx + qy * qy + qz * qz;
    let inv_n = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 1.0 };
    let (qw, qx, qy, qz) = (qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n);

    let qw2 = qw * qw;
    let qx2 = qx * qx;
    let qy2 = qy * qy;
    let qz2 = qz * qz;
    let qxqy = qx * qy;
    let qxqz = qx * qz;
    let qyqz = qy * qz;
    let qwqx = qw * qx;
    let qwqy = qw * qy;
    let qwqz = qw * qz;

    #[rustfmt::skip]
    let ret = OMatrixf::<f64, 4, 4>::new(
        qw2 + qx2 - qy2 - qz2 , 2.0 * (qxqy - qwqz)   , 2.0 * (qxqz + qwqy)   , x,    //
        2.0 * (qxqy + qwqz)   , qw2 - qx2 + qy2 - qz2 , 2.0 * (qyqz - qwqx)   , y,    //
        2.0 * (qxqz - qwqy)   , 2.0 * (qyqz + qwqx)   , qw2 - qx2 - qy2 + qz2 , z,    //
        0.0                   , 0.0                   , 0.0                   , 1.0,  //
    );
    ManifoldW::<SE3>::na_new(ret)
}
impl G2oParse for ManifoldW<SE3> {
    fn try_from_iterator(i: &[f64]) -> Result<Self, ParseError> {
        if i.len() != 7 {
            return Err(ParseError::WrongValueCount {
                expected: 7,
                actual: i.len(),
            });
        }
        let d = OVectorf::<f64, 7>::from_column_slice(i);
        let qn2 = d[3] * d[3] + d[4] * d[4] + d[5] * d[5] + d[6] * d[6];
        if qn2 == 0.0 {
            return Err(ParseError::InvalidValue {
                message: "SE3 quaternion has zero norm".to_string(),
            });
        }
        Ok(xyzquat_to_manifold(&d))
    }
}

impl<S: LieScalar + RealLift + RealPart + 'static> SE3<S> {
    /// The `Q` block of the SE3 left Jacobian.
    #[allow(clippy::useless_let_if_seq)]
    fn get_q(inpt: &OVectorf<S, 6>) -> OMatrixf<S, 3, 3> {
        let p = OVectorf::<S, 3>::new(inpt[0], inpt[1], inpt[2]);
        let theta = OVectorf::<S, 3>::new(inpt[3], inpt[4], inpt[5]);

        let p_x = Self::skew3(p);
        let t_x = Self::skew3(theta);
        let t_x_2 = t_x * t_x;
        let t_p_t = t_x * p_x * t_x;

        let t_norm = theta.dot(&theta).sqrt();
        let t2 = t_norm * t_norm;
        let t3 = t2 * t_norm;
        let t4 = t3 * t_norm;
        let t5 = t4 * t_norm;

        let a_arg = S::from_f64(0.5);
        let b_arg;
        let c_arg;
        let d_arg;
        // Use series below ~1e-2 to avoid catastrophic cancellation in the
        // closed-form coefficients (which subtract nearly-equal terms).
        if t_norm.real_f64().abs() < 1e-2 {
            // Taylor series in theta^2:
            // b = 1/6 - theta^2/120 + theta^4/5040
            // c = 1/24 - theta^2/720 + theta^4/40320
            // d = 1/120 - theta^2/2520 + theta^4/120960
            let t4 = t2 * t2;
            b_arg = S::from_f64(1.0 / 6.0) - t2 / S::from_f64(120.0) + t4 / S::from_f64(5040.0);
            c_arg = S::from_f64(1.0 / 24.0) - t2 / S::from_f64(720.0) + t4 / S::from_f64(40320.0);
            d_arg =
                S::from_f64(1.0 / 120.0) - t2 / S::from_f64(2520.0) + t4 / S::from_f64(120_960.0);
        } else {
            b_arg = (t_norm - t_norm.sin()) / t3;
            c_arg = -((S::one() - t2 / S::from_f64(2.0) - t_norm.cos()) / t4);
            d_arg = -S::from_f64(0.5)
                * ((S::one() - t2 / S::from_f64(2.0) - t_norm.cos()) / t4
                    - S::from_f64(3.0) * (t_norm - t_norm.sin() - t3 / S::from_f64(6.0)) / t5);
        }

        #[rustfmt::skip]
        let ret =
            p_x * a_arg +
            (t_x * p_x + p_x * t_x + t_p_t) * b_arg +
            (t_x_2 * p_x + p_x * t_x_2 - t_p_t * S::from_f64(3.0)) * c_arg +
            (t_p_t * t_x + t_x * t_p_t) * d_arg;

        ret
    }
}

impl<S: LieScalar + RealLift + RealPart + 'static> LieTrait for SE3<S> {
    type Scalar = S;
    type Of<S2: LieScalar + RealLift + RealPart + 'static> = SE3<S2>;

    type ActJacobianManifoldT = OMatrixf<S, 3, 6>;
    type ActJacobianPointT = OMatrixf<S, 3, 3>;

    type AlgebraT = OMatrixf<S, 4, 4>;
    type JacobianT = OMatrixf<S, 6, 6>;
    type ManifoldT = OMatrixf<S, 4, 4>;
    type PointT = OVectorf<S, 3>;
    type TangentT = OMatrixf<S, 6, 1>;

    type ODim = nalgebra::Const<6>;
    type UDim = nalgebra::Const<7>;
    type PtDim = nalgebra::Const<3>;
    type PtODim = nalgebra::Const<3>;

    type CompositionT = CompositionSE3<S>;

    const SHAPE_CONTRACT: () = assert_lie_shapes_all::<Self>();

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        let m = inpt.as_inner();
        let rotation = m.fixed_view::<3, 3>(0, 0).into_owned();
        let translation = m.fixed_view::<3, 1>(0, 3).into_owned();
        let phi = ManifoldW::<SO3<S>>::new(rotation).llog().into_inner();
        let jl_inv = SO3::<S>::left_jacobian_inv(&TangentW::<SO3<S>>::new(phi)).into_inner();
        let rho = jl_inv * translation;
        let xi = OVectorf::<S, 6>::from_fn(|i, _| if i < 3 { rho[i] } else { phi[i - 3] });
        let phi2 = OVectorf::<S, 3>::new(xi[3], xi[4], xi[5]);
        let mut alg = OMatrixf::<S, 4, 4>::zeros();
        alg.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&Self::skew3(phi2));
        alg[(0, 3)] = xi[0];
        alg[(1, 3)] = xi[1];
        alg[(2, 3)] = xi[2];
        AlgebraW::<Self>::new(alg)
    }

    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        let m = inpt.as_inner();
        let rho = OVectorf::<S, 3>::new(m[(0, 3)], m[(1, 3)], m[(2, 3)]);
        let phi = OVectorf::<S, 3>::new(m[(2, 1)], m[(0, 2)], m[(1, 0)]);
        // Pure-dual fast path: when all real parts of phi and rho are zero, eps_i*eps_j == 0
        // implies exp(a) = I + hat6(phi,rho): identity + rotation skew + translation rho.
        // Guard on extracted rotation/translation real parts only; diagonal/bottom row ignored.
        if phi[0].real_f64() == 0.0
            && phi[1].real_f64() == 0.0
            && phi[2].real_f64() == 0.0
            && rho[0].real_f64() == 0.0
            && rho[1].real_f64() == 0.0
            && rho[2].real_f64() == 0.0
        {
            let mut out = OMatrixf::<S, 4, 4>::identity();
            out.fixed_view_mut::<3, 3>(0, 0)
                .copy_from(&(OMatrixf::<S, 3, 3>::identity() + Self::skew3(phi)));
            out.fixed_view_mut::<3, 1>(0, 3).copy_from(&rho);
            return ManifoldW::<Self>::new(out);
        }
        let phi_so3 = TangentW::<SO3<S>>::new(phi);
        let rotation = phi_so3.eexp().into_inner();
        let jacobian = SO3::<S>::left_jacobian(&phi_so3).into_inner();
        let translation = jacobian * rho;
        let mut out = OMatrixf::<S, 4, 4>::identity();
        out.fixed_view_mut::<3, 3>(0, 0).copy_from(&rotation);
        out.fixed_view_mut::<3, 1>(0, 3).copy_from(&translation);
        ManifoldW::<Self>::new(out)
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let m = inpt.as_inner();
        TangentW::<Self>::new(OVectorf::<S, 6>::new(
            m[(0, 3)],
            m[(1, 3)],
            m[(2, 3)],
            m[(2, 1)],
            m[(0, 2)],
            m[(1, 0)],
        ))
    }

    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let xi = inpt.as_inner();
        let phi = OVectorf::<S, 3>::new(xi[3], xi[4], xi[5]);
        let mut m = OMatrixf::<S, 4, 4>::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&Self::skew3(phi));
        m[(0, 3)] = xi[0];
        m[(1, 3)] = xi[1];
        m[(2, 3)] = xi[2];
        AlgebraW::<Self>::new(m)
    }

    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        let xi = a.as_inner();
        let phi = OVectorf::<S, 3>::new(xi[3], xi[4], xi[5]);
        let jl = SO3::<S>::left_jacobian(&TangentW::<SO3<S>>::new(phi));
        let ql = Self::get_q(xi);

        let mut j = OMatrixf::<S, 6, 6>::zeros();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(jl.as_inner());
        j.fixed_view_mut::<3, 3>(3, 3).copy_from(jl.as_inner());
        j.fixed_view_mut::<3, 3>(0, 3).copy_from(&ql);
        JacobianW::<Self>::new(j)
    }

    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        let xi = a.as_inner();
        let phi = OVectorf::<S, 3>::new(xi[3], xi[4], xi[5]);
        let jl_inv = SO3::<S>::left_jacobian_inv(&TangentW::<SO3<S>>::new(phi)).into_inner();
        let q = Self::get_q(xi);

        let mut j = OMatrixf::<S, 6, 6>::zeros();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(&jl_inv);
        j.fixed_view_mut::<3, 3>(3, 3).copy_from(&jl_inv);
        let block = -jl_inv * q * jl_inv;
        j.fixed_view_mut::<3, 3>(0, 3).copy_from(&block);
        JacobianW::<Self>::new(j)
    }

    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian_inv(&-*a)
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        let m = a.as_inner();
        let r = m.fixed_view::<3, 3>(0, 0).into_owned();
        let t = m.fixed_view::<3, 1>(0, 3).into_owned();
        let t_sk = Self::skew3(OVectorf::<S, 3>::new(t[0], t[1], t[2]));

        let mut adj = OMatrixf::<S, 6, 6>::zeros();
        adj.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        adj.fixed_view_mut::<3, 3>(3, 3).copy_from(&r);
        adj.fixed_view_mut::<3, 3>(0, 3).copy_from(&(t_sk * r));
        JacobianW::<Self>::new(adj)
    }

    fn point_jacobian_wrt_manifold(
        a: &ManifoldW<Self>,
        pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self> {
        let r = a.as_inner().fixed_view::<3, 3>(0, 0).into_owned();
        let sk = Self::skew3(*pt.as_inner());

        let mut ret = OMatrixf::<S, 3, 6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-r * sk));
        ActJacobianManifoldW::<Self>::new(ret)
    }

    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        // Micro Lie Theory 166.
        ActJacobianPointW::<Self>::new(a.as_inner().fixed_view::<3, 3>(0, 0).into_owned())
    }

    fn manifold_inverse(a: &ManifoldW<Self>) -> ManifoldW<Self> {
        // SE(3) homogeneous inverse: [R^T, -R^T*t; 0, 1].
        let r = a.as_inner().fixed_view::<3, 3>(0, 0).into_owned();
        let t = a.as_inner().fixed_view::<3, 1>(0, 3).into_owned();
        let rt = r.transpose();
        let mut out = OMatrixf::<S, 4, 4>::identity();
        out.fixed_view_mut::<3, 3>(0, 0).copy_from(&rt);
        out.fixed_view_mut::<3, 1>(0, 3).copy_from(&(-rt * t));
        ManifoldW::new(out)
    }
}

// Storage/shape metadata must match the actual nalgebra storage.
const _: () = {
    // Matrix-group manifold representation is a 4x4 homogeneous matrix.
    assert!(<<SE3<f64> as LieTrait>::ManifoldT as ScalarMatrix>::NROWS == 4);
    assert!(<<SE3<f64> as LieTrait>::ManifoldT as ScalarMatrix>::NCOLS == 4);
};

impl SE3<f64> {
    /// Build an SE3 pose from translation + roll/pitch/yaw (radians).
    ///
    /// Rotation uses the RPY convention `R = Rz(yaw) * Ry(pitch) * Rx(roll)`.
    /// Translation is placed directly in the pose (not exponential coordinates).
    #[must_use]
    pub fn from_xyzrpy(x: f64, y: f64, z: f64, roll: f64, pitch: f64, yaw: f64) -> ManifoldW<Self> {
        let rot = nalgebra::Rotation3::from_euler_angles(roll, pitch, yaw).into_inner();
        let mut out = OMatrixf::<f64, 4, 4>::identity();
        out.fixed_view_mut::<3, 3>(0, 0).copy_from(&rot);
        out[(0, 3)] = x;
        out[(1, 3)] = y;
        out[(2, 3)] = z;
        ManifoldW::<Self>::new(out)
    }
}

const _: () = <SE3<f64> as LieTrait>::SHAPE_CONTRACT;

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    #![allow(clippy::similar_names)] // Math variables use conventional jl/jr/pt names.
    use core::f64;

    use super::*;
    use crate::assert_matrices_approx_eq;
    use crate::lie_types::matrix::SqMatrixTrait;

    const CMP_E: f64 = 1e-5;

    const EPS_DOUBLE: f64 = crate::lie_types::scalar::LIE_EPS_F64 * 2.0;
    const EPS_HALF: f64 = crate::lie_types::scalar::LIE_EPS_F64 * 0.5;

    fn test_log_exp_back_and_forth(t: TangentW<SE3>, tol: f64) {
        let new_t = t.eexp().llog();
        assert_matrices_approx_eq!(t.as_inner(), new_t.as_inner(), tol);
    }

    fn test_log_exp(t: TangentW<SE3>, index: usize, tol: f64) {
        let mut tplus_before_eps = t;
        tplus_before_eps.as_inner_mut()[index] += EPS_HALF;

        let mut tplus_after_eps = t;
        tplus_after_eps.as_inner_mut()[index] += EPS_DOUBLE;

        let mut tminus_before_eps = t;
        tminus_before_eps.as_inner_mut()[index] -= EPS_HALF;

        let mut tminus_after_eps = t;
        tminus_after_eps.as_inner_mut()[index] -= EPS_DOUBLE;

        let t_center = t;

        test_log_exp_back_and_forth(tplus_before_eps, tol);
        test_log_exp_back_and_forth(tplus_after_eps, tol);
        test_log_exp_back_and_forth(tminus_before_eps, tol);
        test_log_exp_back_and_forth(tminus_after_eps, tol);
        test_log_exp_back_and_forth(t_center, tol);
    }

    #[test]
    fn se3_left_jacobian_inv() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 1.0, 1.0, 0.5, 0.5, 0.5]);
        let jl = t1.left_jacobian();
        let jl_inv = SE3::left_jacobian_inv(&t1);
        let identity = OMatrixf::<f64, 6, 6>::identity();
        assert_matrices_approx_eq!(jl_inv.as_inner() * jl.as_inner(), identity, 1e-5);
    }

    #[test]
    fn test_around_0() {
        let z: TangentW<SE3> = TangentW::new(<SE3 as LieTrait>::TangentT::zeros());
        test_log_exp(z, 3, CMP_E);
        test_log_exp(z, 4, CMP_E);
        test_log_exp(z, 5, CMP_E);
    }

    #[test]
    fn test_around_ones() {
        let z: TangentW<SE3> = TangentW::na_new([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        test_log_exp(z, 3, CMP_E);
        test_log_exp(z, 4, CMP_E);
        test_log_exp(z, 5, CMP_E);
    }

    #[test]
    fn test_around_pi() {
        let z: TangentW<SE3> = TangentW::na_new([1.0, 1.0, 1.0, f64::consts::PI, 0.0, 0.0]);
        test_log_exp(z, 3, CMP_E);
        test_log_exp(z, 4, CMP_E);
        test_log_exp(z, 5, CMP_E);
    }

    #[test]
    fn se3_na_new() {
        let t = TangentW::<SE3>::na_new([1.0, 1.0, 2.0, 3.0, 0.1, 0.2]);
        assert!((t.as_inner()[0] - 1.0).abs() < 1e-12);
        assert!((t.as_inner()[5] - 0.2).abs() < 1e-12);
    }

    #[test]
    fn se3_small_angle_jacobians() {
        // Covers the get_q small-angle series/closed-form boundary.
        let mags = [1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 2e-3, 1e-2];
        for &mag in &mags {
            let t = TangentW::<SE3>::na_new([
                0.2 * mag,
                -0.3 * mag,
                0.1 * mag,
                mag,
                -0.5 * mag,
                0.25 * mag,
            ]);
            let jl = <SE3 as LieTrait>::left_jacobian(&t);
            let jl_inv = <SE3 as LieTrait>::left_jacobian_inv(&t);
            let jr = <SE3 as LieTrait>::right_jacobian(&t);
            let jr_inv = <SE3 as LieTrait>::right_jacobian_inv(&t);
            let i = <SE3 as LieTrait>::JacobianT::identity();
            let jl_jl_inv = jl.as_inner() * jl_inv.as_inner();
            let jr_jr_inv = jr.as_inner() * jr_inv.as_inner();
            let jl_neg = <SE3 as LieTrait>::left_jacobian(&(-t));
            assert_matrices_approx_eq!(jl_jl_inv, i, 1e-8);
            assert_matrices_approx_eq!(jr_jr_inv, i, 1e-8);
            assert_matrices_approx_eq!(jr.as_inner(), jl_neg.as_inner(), 1e-10);

            // Adjoint/Jacobian consistency: Jl = Ad(Exp(t)) * Jr
            let ad = t.eexp().adjoint();
            let ad_jr = ad.as_inner() * jr.as_inner();
            assert_matrices_approx_eq!(jl.as_inner(), ad_jr, 1e-8);

            // Finite-difference right Jacobian:
            // (Exp(t)^-1 * Exp(t + h*e_k)).log() / h ~= Jr(t) * e_k
            let inv_exp_t = t.eexp().inverse();
            let h = 1e-7_f64.max(mag * 1e-3);
            for k in 0..6 {
                let mut delta = [0.0_f64; 6];
                delta[k] = h;
                let t_plus =
                    TangentW::<SE3>::new(t.as_inner() + OVectorf::<f64, 6>::from_row_slice(&delta));
                let dlog = (inv_exp_t * t_plus.eexp()).llog();
                let num_col = *dlog.as_inner() / h;
                for r in 0..6 {
                    assert!(
                        (num_col[r] - jr.as_inner()[(r, k)]).abs() < 1e-4,
                        "jr fd mismatch mag={mag} ({r},{k}): num={} ana={}",
                        num_col[r],
                        jr.as_inner()[(r, k)]
                    );
                }
            }
        }
    }

    #[test]
    fn se3_small_angle_jacobians_dual() {
        use crate::lie_types::scalar::Dual;
        let mags = [1e-10, 1e-6, 1e-4, 1e-3, 1e-2];
        for &mag in &mags {
            let t = TangentW::<SE3>::na_new([
                0.2 * mag,
                -0.3 * mag,
                0.1 * mag,
                mag,
                -0.5 * mag,
                0.25 * mag,
            ]);
            let t_dual = TangentW::<SE3<Dual>>::new(OVectorf::<Dual, 6>::from_fn(|r, _| {
                crate::lie_types::scalar::RealLift::from_f64(t.as_inner()[r])
            }));
            let jl = <SE3<Dual> as LieTrait>::left_jacobian(&t_dual);
            let jl_inv = <SE3<Dual> as LieTrait>::left_jacobian_inv(&t_dual);
            let prod = jl.as_inner().map(|v| v.re) * jl_inv.as_inner().map(|v| v.re);
            let i = <SE3 as LieTrait>::JacobianT::identity();
            assert_matrices_approx_eq!(prod, i, 1e-8);
        }
    }

    #[test]
    fn se3_vee_hat() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
        let t2 = t1.hat().vee();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-6);
    }

    #[test]
    fn se3_hat_vee() {
        let algebra: AlgebraW<SE3> = AlgebraW::na_new(OMatrixf::<f64, 4, 4>::new(
            0.0, -0.3, 0.2, 1.0, 0.3, 0.0, -0.1, 2.0, -0.2, 0.1, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0,
        ));
        let algebra2 = algebra.vee().hat();
        assert_matrices_approx_eq!(algebra.as_inner(), algebra2.as_inner(), 1e-6);
    }

    #[test]
    fn se3_adjoint() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 1.2, 1.3, 0.1, 0.2, 0.3]);
        let se3 = t1.eexp();
        let adj = se3.adjoint();
        // Ad_g * xi corresponds to conjugation: g * Exp(xi) * g^{-1} = Exp(Ad_g * xi)
        let xi = TangentW::<SE3>::na_new([0.2, -0.1, 0.3, 0.05, -0.02, 0.04]);
        let lhs = (se3 * xi.eexp() * se3.inverse()).llog();
        let adj_xi_vec = adj.as_inner() * xi.as_inner();
        let rhs = TangentW::<SE3>::new(adj_xi_vec);
        assert_matrices_approx_eq!(lhs.as_inner(), rhs.as_inner(), 1e-9);
    }

    #[test]
    fn se3_point_jacobians() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 1.2, 1.3, 0.1, 0.2, 0.3]);
        let se3 = t1.eexp();
        let pt: PointW<SE3> = PointW::na_new([2.0, 3.0, 1.0]);

        let j_manifold = se3.point_jacobian_wrt_manifold(&pt);
        let j_point = se3.point_jacobian_wrt_point();

        // d/dp (R*p + t) = R
        let rot = se3.get_rotation().into_inner();
        assert_matrices_approx_eq!(j_point.as_inner(), rot, 1e-12);

        // Finite-difference check for d/dxi (Exp(xi)*g).act(p) at xi=0 (right perturbation).
        let base = se3 * pt;
        let eps = 1e-7;
        for k in 0..6 {
            let mut delta = [0.0_f64; 6];
            delta[k] = eps;
            let tau = TangentW::<SE3>::na_new(delta);
            let se3_pert = se3 * tau.eexp();
            let p_pert = se3_pert * pt;
            let num = (*p_pert.as_inner() - *base.as_inner()) / eps;
            for r in 0..3 {
                assert!(
                    (num[r] - j_manifold.as_inner()[(r, k)]).abs() < 1e-5,
                    "manifold jacobian mismatch at ({r},{k})"
                );
            }
        }
    }

    #[test]
    fn se3_from_xyzrpy() {
        // Regression for L8: translation must be set directly and rotation must
        // use RPY (Rz*yaw * Ry*pitch * Rx*roll), not exponential coordinates.
        let se3 = SE3::from_xyzrpy(1.0, 0.0, 0.0, 0.0, 0.5, 0.0);
        let t = se3.get_translation();
        assert!((t.as_inner()[0] - 1.0).abs() < 1e-12);
        assert!((t.as_inner()[1] - 0.0).abs() < 1e-12);
        assert!((t.as_inner()[2] - 0.0).abs() < 1e-12);

        let expected_rot = nalgebra::Rotation3::from_euler_angles(0.0, 0.5, 0.0).into_inner();
        let rot = se3.as_inner().fixed_view::<3, 3>(0, 0).into_owned();
        assert_matrices_approx_eq!(&rot, &expected_rot, 1e-12);

        // Round-trip through log/exp should preserve the pose.
        let back = se3.llog().eexp();
        assert_matrices_approx_eq!(se3.as_inner(), back.as_inner(), 1e-10);
    }

    #[test]
    fn se3_xyzquat_normalizes_quaternion() {
        // Regression for L9: non-unit quaternion must be normalized.
        let q = nalgebra::Vector4::new(0.0, 0.0, 0.0, 2.0); // w=2, identity direction
        let m = <ManifoldW<SE3> as crate::io::G2oParse>::try_from_iterator(&[
            1.0, 2.0, 3.0, q[0], q[1], q[2], q[3],
        ])
        .unwrap();
        let t = m.get_translation();
        assert!((t.as_inner()[0] - 1.0).abs() < 1e-12);
        let rot = m.as_inner().fixed_view::<3, 3>(0, 0).into_owned();
        let id = OMatrixf::<f64, 3, 3>::identity();
        assert_matrices_approx_eq!(&rot, &id, 1e-12);
    }

    #[test]
    fn se3_small_angle_jacobian_stability() {
        // Regression for L1/L6: small rotation angles must not produce catastrophic
        // cancellation in exp/log/jacobians.
        for &theta in &[1e-8, 2e-8, 1e-6, 1e-4, 1e-3, 2e-3] {
            let t: TangentW<SE3> = TangentW::na_new([0.1, -0.2, 0.3, theta, 0.0, 0.0]);
            let m = t.eexp();
            let t_back = m.llog();
            assert_matrices_approx_eq!(t.as_inner(), t_back.as_inner(), 1e-9);

            let jl = SE3::left_jacobian(&t);
            let jl_inv = SE3::left_jacobian_inv(&t);
            let id = nalgebra::SMatrix::<f64, 6, 6>::identity();
            let prod = *jl.as_inner() * *jl_inv.as_inner();
            assert_matrices_approx_eq!(&prod, &id, 1e-8);
        }
    }

    #[test]
    fn se3_exp_log_match_so3_helpers() {
        let mags = [
            0.0,
            1e-10,
            1e-6,
            1e-4,
            1e-3 - 1e-9,
            1e-3,
            1e-3 + 1e-9,
            1e-2,
            0.7,
        ];
        for &mag in &mags {
            let t = TangentW::<SE3>::na_new([0.3, -0.2, 0.5, mag, -0.5 * mag, 0.25 * mag]);
            let phi = TangentW::<SO3>::new(OVectorf::<f64, 3>::new(
                t.as_inner()[3],
                t.as_inner()[4],
                t.as_inner()[5],
            ));
            let rho = OVectorf::<f64, 3>::new(t.as_inner()[0], t.as_inner()[1], t.as_inner()[2]);

            let m = t.eexp();
            let rotation = m.get_rotation();
            let phi_rotation = phi.eexp();
            assert_matrices_approx_eq!(rotation.as_inner(), phi_rotation.as_inner(), 1e-9);
            let expected_t = SO3::left_jacobian(&phi).as_inner() * rho;
            let translation = m.get_translation();
            assert_matrices_approx_eq!(translation.as_inner(), &expected_t, 1e-9);

            let xi = m.llog();
            let phi_log = TangentW::<SO3>::new(OVectorf::<f64, 3>::new(
                xi.as_inner()[3],
                xi.as_inner()[4],
                xi.as_inner()[5],
            ));
            let expected_rho =
                SO3::left_jacobian_inv(&phi_log).as_inner() * m.get_translation().as_inner();
            let rho_log =
                OVectorf::<f64, 3>::new(xi.as_inner()[0], xi.as_inner()[1], xi.as_inner()[2]);
            assert_matrices_approx_eq!(&rho_log, &expected_rho, 1e-9);
        }

        let t_pi = TangentW::<SE3>::na_new([1.0, 1.0, 1.0, core::f64::consts::PI, 0.0, 0.0]);
        let phi_pi = TangentW::<SO3>::new(OVectorf::<f64, 3>::new(core::f64::consts::PI, 0.0, 0.0));
        let m_pi = t_pi.eexp();
        let rotation_pi = m_pi.get_rotation();
        let phi_pi_rotation = phi_pi.eexp();
        assert_matrices_approx_eq!(rotation_pi.as_inner(), phi_pi_rotation.as_inner(), 1e-9);
    }

    #[test]
    fn se3_exp_dual_lane_matches_f64() {
        use crate::lie_types::scalar::DualN;

        for &mag in &[0.0, 1e-4, 1e-3 - 1e-9, 1e-3, 1e-3 + 1e-9, 1e-2] {
            let values = [0.3, -0.2, 0.5, mag, -0.5 * mag, 0.25 * mag];
            let t = TangentW::<SE3>::na_new(values);
            let m = t.eexp();
            let t_dual =
                TangentW::<SE3<DualN<2>>>::new(OVectorf::<DualN<2>, 6>::from_fn(|i, _| {
                    DualN::<2>::from_lanes(
                        values[i],
                        [
                            if i == 3 { 1.0 } else { 0.0 },
                            if i == 0 { 1.0 } else { 0.0 },
                        ],
                    )
                }));
            let m_dual = t_dual.eexp().into_inner();
            assert_matrices_approx_eq!(&m_dual.map(|v| v.re), m.as_inner(), 1e-9);

            let h = 1e-6;
            for (lane, comp) in [(0usize, 3usize), (1, 0)] {
                let mut plus = values;
                let mut minus = values;
                plus[comp] += h;
                minus[comp] -= h;
                let m_plus = TangentW::<SE3>::na_new(plus).eexp().into_inner();
                let m_minus = TangentW::<SE3>::na_new(minus).eexp().into_inner();
                let fd = (m_plus - m_minus) / (2.0 * h);
                let eps = m_dual.map(|v| v.eps[lane]);
                assert_matrices_approx_eq!(&eps, &fd, 1e-5);
            }
        }
    }

    #[test]
    fn se3_identity() {
        let identity = ManifoldW::<SE3>::identity();
        let identity_matrix = <SE3 as LieTrait>::ManifoldT::identity();
        assert_matrices_approx_eq!(identity.as_inner(), identity_matrix, 1e-10);
    }

    #[test]
    fn se3_rotation_translation() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 2.0, 3.0, 0.3, 0.2, 0.1]);
        let se3 = t1.eexp();

        let r = se3.get_rotation();
        let t = se3.get_translation();
        let m = se3.as_inner();

        assert_matrices_approx_eq!(r.as_inner(), m.fixed_view::<3, 3>(0, 0).into_owned(), 1e-12);
        assert_matrices_approx_eq!(t.as_inner(), m.fixed_view::<3, 1>(0, 3).into_owned(), 1e-12);
    }

    #[test]
    fn lie_family_instantiations() {
        use crate::lie_types::groups::se2::SE2;
        use crate::lie_types::scalar::Dual;

        fn assert_lie<T: LieTrait>() {}
        assert_lie::<<SE3 as LieTrait>::Of<f64>>();
        assert_lie::<<SE3 as LieTrait>::Of<Dual>>();
        assert_lie::<<SE2 as LieTrait>::Of<Dual>>();
        assert_lie::<<SO3 as LieTrait>::Of<Dual>>();

        // Generic code over the family, instantiated per group.
        fn optim_size<L: LieTrait<Of<f64> = L>>() -> usize {
            L::OSIZE
        }
        assert_eq!(optim_size::<SE3>(), 6);
        assert_eq!(optim_size::<SE2>(), 3);
        assert_eq!(optim_size::<SO3>(), 3);

        // f64 -> Dual -> f64 keeps the value...
        let x = SE3::from_xyzrpy(0.3, -0.2, 0.1, 0.02, -0.01, 0.03);
        let lifted = x.map_scalar(<Dual as crate::lie_types::scalar::RealLift>::from_f64);
        let back = lifted.map_scalar(|d: Dual| d.re);
        assert_matrices_approx_eq!(x.as_inner(), back.as_inner(), 1e-12);

        // ...and a seeded tangent extracts as the matching unit column.
        let eps = TangentW::<SE3>::seed(2).map_scalar(|d: Dual| d.eps_lane(0));
        let mut expected = OVectorf::<f64, 6>::zeros();
        expected[2] = 1.0;
        assert_matrices_approx_eq!(eps.as_inner(), &expected, 1e-12);
    }

    #[test]
    fn compositiontest() {
        let t: TangentW<SE3> = TangentW::na_new([1.1, 1.2, 1.3, 0.1, 0.2, 0.3]);
        let x = t.eexp();

        // Original point
        let pt_us: PointW<SE3> = PointW::na_new([2.0, 3.0, 1.3]);

        // Original point in na
        let mut pt_na = OMatrixf::<f64, 4, 1>::zeros();
        pt_na.fixed_rows_mut::<3>(0).copy_from(pt_us.as_inner());
        pt_na[(3, 0)] = 1.0;

        // Transformed points
        let ptr_us = x * pt_us;

        let ptr_us_inner = ptr_us.into_inner();
        let ptr_na = x.into_inner() * pt_na;

        let epsilon = 1e-4;
        assert!((ptr_us_inner[0] - ptr_na[0]).abs() < epsilon);
        assert!((ptr_us_inner[1] - ptr_na[1]).abs() < epsilon);
        assert!((ptr_us_inner[2] - ptr_na[2]).abs() < epsilon);
    }
}
