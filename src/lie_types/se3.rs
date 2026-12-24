#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use crate::io::Iter;
use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, CompositionTrait, JacobianW, LieTrait,
    ManifoldW, PointW, TangentW, Wrapper, lie_part,
};
use crate::lie_types::ops::CompositionProductEuclideanExtra;
use crate::lie_types::scalar::{Dual, LieScalar};
use crate::lie_types::so3::SO3;
use crate::na::types::{OMatrixf, OVectorf};
use nalgebra as na;

#[derive(Debug, Copy, Clone)]
pub struct SE3<S: LieScalar = f64>(core::marker::PhantomData<fn() -> S>);

impl CompositionProductEuclideanExtra<Self> for SE3<f64> {
    fn get_rotation(rhs: ManifoldW<Self>) -> ActJacobianPointW<Self> {
        rhs.into_inner()
            .fixed_view::<3, 3>(0, 0)
            .into_owned()
            .into()
    }
    fn get_translation(rhs: ManifoldW<Self>) -> PointW<Self> {
        rhs.into_inner()
            .fixed_view::<3, 1>(0, 3)
            .into_owned()
            .into()
    }
}
impl ManifoldW<SE3<f64>> {
    #[must_use]
    pub fn get_rotation(&self) -> ActJacobianPointW<SE3<f64>> {
        SE3::<f64>::get_rotation(*self)
    }
    #[must_use]
    pub fn get_translation(&self) -> PointW<SE3<f64>> {
        SE3::<f64>::get_translation(*self)
    }
}

impl AlgebraW<SE3<f64>> {
    fn get_rotation(&self) -> AlgebraW<SO3<f64>> {
        // TODO implement into for views in nalgebra
        self.as_inner().fixed_view::<3, 3>(0, 0).into_owned().into()
    }
    fn get_translation(&self) -> OMatrixf<f64, 3, 1> {
        self.as_inner().fixed_view::<3, 1>(0, 3).into()
    }
}

impl TangentW<SE3<f64>> {
    fn get_rotation(&self) -> TangentW<SO3<f64>> {
        // TODO implement into for views in nalgebra
        self.as_inner().fixed_view::<3, 1>(3, 0).into_owned().into()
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
impl Iter for ManifoldW<SE3> {
    fn from_iterator(i: &[f64]) -> Self {
        let d = OVectorf::<f64, 7>::from_column_slice(i);
        xyzquat_to_manifold(&d)
    }
}

/// The `Q` block of the SE3 left Jacobian, over any scalar.
#[allow(clippy::useless_let_if_seq)]
fn get_q_generic<S: LieScalar>(inpt: &OVectorf<S, 6>) -> OMatrixf<S, 3, 3> {
    let p = OVectorf::<S, 3>::new(inpt[0], inpt[1], inpt[2]);
    let theta = OVectorf::<S, 3>::new(inpt[3], inpt[4], inpt[5]);

    let p_x = hat_generic(&p);
    let t_x = hat_generic(&theta);
    let t_x_2 = t_x * t_x;
    let t_p_t = t_x * p_x * t_x;

    let t_norm = squared_norm(&theta).sqrt();
    let t2 = t_norm * t_norm;
    let t3 = t2 * t_norm;
    let t4 = t3 * t_norm;
    let t5 = t4 * t_norm;

    let a_arg = S::from_f64(0.5);
    let b_arg;
    let c_arg;
    let d_arg;
    if t_norm < S::eps() {
        b_arg = S::from_f64(1.0 / 6.0) - t2 / S::from_f64(120.0);
        c_arg = -(S::from_f64(1.0 / 24.0) - t2 / S::from_f64(720.0));
        d_arg = -(S::from_f64(1.0 / 120.0) - t2 / S::from_f64(5040.0));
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

pub trait CamLie {
    type ActJacobianCamT;
    type ActJacobianCamPointT;
    type JacobianInfoT;
}

impl CamLie for SE3<f64> {
    type ActJacobianCamT = OMatrixf<f64, 2, 6>;
    type ActJacobianCamPointT = OMatrixf<f64, 2, 3>;
    type JacobianInfoT = OMatrixf<f64, 2, 2>;
}
pub type ActJacobianCamW<T> = Wrapper<<T as CamLie>::ActJacobianCamT, T, lie_part::ACTJACOBIANCAM>;

pub type ActJacobianCamPointW<T> =
    Wrapper<<T as CamLie>::ActJacobianCamPointT, T, lie_part::ACTJACOBIANCAMPOINT>;

pub type CamInfo<T> = Wrapper<<T as CamLie>::JacobianInfoT, T, lie_part::INFO>;

impl<S: LieScalar> LieTrait for SE3<S> {
    type Of<S2: LieScalar> = SE3<S2>;

    fn map_manifold_scalar<S1: LieScalar, S2: LieScalar, F: Fn(S1) -> S2>(
        x: ManifoldW<SE3<S1>>,
        f: F,
    ) -> ManifoldW<SE3<S2>> {
        ManifoldW::new(x.into_inner().map(f))
    }

    fn map_tangent_scalar<S1: LieScalar, S2: LieScalar, F: Fn(S1) -> S2>(
        x: TangentW<SE3<S1>>,
        f: F,
    ) -> TangentW<SE3<S2>> {
        TangentW::new(x.into_inner().map(f))
    }

    fn map_point_scalar<S1: LieScalar, S2: LieScalar, F: Fn(S1) -> S2>(
        x: PointW<SE3<S1>>,
        f: F,
    ) -> PointW<SE3<S2>> {
        PointW::new(x.into_inner().map(f))
    }

    fn seed_point(k: usize) -> PointW<SE3<Dual>> {
        PointW::new(OVectorf::<Dual, 3>::from_fn(|i, _| {
            if i == k {
                Dual::seed(0.0)
            } else {
                Dual::constant(0.0)
            }
        }))
    }

    fn point_to_dvector<S2: LieScalar>(p: PointW<SE3<S2>>) -> na::DVector<S2> {
        na::DVector::from_iterator(
            Self::PTOSIZE,
            p.as_inner().iter().take(Self::PTOSIZE).copied(),
        )
    }

    fn tangent_to_dvector<S2: LieScalar>(t: TangentW<SE3<S2>>) -> na::DVector<S2> {
        na::DVector::from_iterator(6, t.as_inner().iter().copied())
    }

    fn seed_tangent(k: usize) -> TangentW<SE3<Dual>> {
        TangentW::new(OVectorf::<Dual, 6>::from_fn(|i, _| {
            if i == k {
                Dual::seed(0.0)
            } else {
                Dual::constant(0.0)
            }
        }))
    }

    type ActJacobianManifoldT = OMatrixf<S, 3, 6>;
    type ActJacobianPointT = OMatrixf<S, 3, 3>;

    type AlgebraT = OMatrixf<S, 4, 4>;
    type JacobianT = OMatrixf<S, 6, 6>;
    type ManifoldT = OMatrixf<S, 4, 4>;
    type PointT = OVectorf<S, 3>;
    type TangentT = OMatrixf<S, 6, 1>;

    const OSIZE: usize = 6; // Optimization parameters
    const USIZE: usize = 7; // Underlying representation size (parsing)
    const PTSIZE: usize = 4; // Optimization parameters
    const PTOSIZE: usize = 3; // Underlying representation size (parsing)

    type CompositionT = CompositionSE3<S>;

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        let xi = se3_log_generic(inpt.as_inner());
        AlgebraW::<Self>::new(se3_hat_generic(&xi))
    }

    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        let xi = se3_vee_generic(inpt.as_inner());
        ManifoldW::<Self>::new(se3_exp_generic(&xi))
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        TangentW::<Self>::new(se3_vee_generic(inpt.as_inner()))
    }

    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        AlgebraW::<Self>::new(se3_hat_generic(inpt.as_inner()))
    }

    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        let xi = a.as_inner();
        let phi = OVectorf::<S, 3>::new(xi[3], xi[4], xi[5]);
        let jl = SO3::<S>::left_jacobian(&TangentW::<SO3<S>>::new(phi));
        let ql = get_q_generic(xi);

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
        let q = get_q_generic(xi);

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
        let t_sk = hat_generic(&OVectorf::<S, 3>::new(t[0], t[1], t[2]));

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
        let sk = hat_generic(pt.as_inner());

        let mut ret = OMatrixf::<S, 3, 6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-r * sk));
        ActJacobianManifoldW::<Self>::new(ret)
    }

    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        // Micro Lie Theory 166.
        ActJacobianPointW::<Self>::new(a.as_inner().fixed_view::<3, 3>(0, 0).into_owned())
    }
}

impl SE3<f64> {
    #[must_use]
    pub fn from_xyzrpy(x: f64, y: f64, z: f64, roll: f64, pitch: f64, yaw: f64) -> ManifoldW<Self> {
        TangentW::<Self>::na_new([x, y, z, roll, pitch, yaw]).eexp()
    }
}

// ------------------------- scalar-generic SE3 math -------------------------
//
// The same closed forms as the `LieTrait` implementation above, written over
// any `LieScalar` so a dual scalar can differentiate them. The f64 path is the
// instantiation at `S = f64`; nothing here is specialized to a Lie group type
// beyond SO3/SE3.

/// Skew-symmetric matrix of a 3-vector, over any scalar.
pub fn hat_generic<S: LieScalar>(v: &OVectorf<S, 3>) -> OMatrixf<S, 3, 3> {
    OMatrixf::<S, 3, 3>::new(
        S::zero(),
        -v[2],
        v[1],
        v[2],
        S::zero(),
        -v[0],
        -v[1],
        v[0],
        S::zero(),
    )
}

fn squared_norm<S: LieScalar>(v: &OVectorf<S, 3>) -> S {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

fn cross_generic<S: LieScalar>(a: &OVectorf<S, 3>, b: &OVectorf<S, 3>) -> OVectorf<S, 3> {
    OVectorf::<S, 3>::new(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
}

/// Rodrigues formula `exp(φ̂)`.
pub fn so3_exp_generic<S: LieScalar>(phi: &OVectorf<S, 3>) -> OMatrixf<S, 3, 3> {
    let theta = squared_norm(phi).sqrt();
    let phi_hat = hat_generic(phi);
    let phi_hat2 = phi_hat * phi_hat;
    let (a, b) = if theta < S::eps() {
        (S::one(), S::from_f64(0.5))
    } else {
        (
            theta.sin() / theta,
            (S::one() - theta.cos()) / (theta * theta),
        )
    };
    OMatrixf::<S, 3, 3>::identity() + phi_hat * a + phi_hat2 * b
}

/// Inverse Rodrigues: rotation vector of a rotation matrix.
pub fn so3_log_generic<S: LieScalar>(m: &OMatrixf<S, 3, 3>) -> OVectorf<S, 3> {
    let trace = m[(0, 0)] + m[(1, 1)] + m[(2, 2)];
    let cos_theta = (S::from_f64(0.5) * (trace - S::one())).clamp_unit();
    let sin_theta = (S::one() - cos_theta * cos_theta).sqrt();
    let theta = cos_theta.acos();

    let w = m - m.transpose();
    let vee = OVectorf::<S, 3>::new(w[(2, 1)], w[(0, 2)], w[(1, 0)]);

    if theta < S::eps() {
        vee * S::from_f64(0.5)
    } else if (theta - S::from_f64(core::f64::consts::PI)).to_f64().abs() < S::eps().to_f64() {
        // Near pi the skew part vanishes: take the axis from the symmetric
        // part instead.
        let m_div = (m + m.transpose() + OMatrixf::<S, 3, 3>::identity() * (S::one() - trace))
            / (S::from_f64(3.0) - trace);
        let (axis, _) = m_div.diagonal().argmax();
        let column = m_div.column(axis).into_owned();
        let norm = squared_norm(&column).sqrt();
        (column / norm) * S::from_f64(core::f64::consts::PI)
    } else {
        vee * (theta / (S::from_f64(2.0) * sin_theta))
    }
}

/// SE3 exponential of a tangent vector `[ρ; φ]`.
pub fn se3_exp_generic<S: LieScalar>(xi: &OVectorf<S, 6>) -> OMatrixf<S, 4, 4> {
    let rho = OVectorf::<S, 3>::from_fn(|i, _| xi[i]);
    let phi = OVectorf::<S, 3>::from_fn(|i, _| xi[i + 3]);
    let theta = squared_norm(&phi).sqrt();
    let rotation = so3_exp_generic(&phi);

    let phi_hat = hat_generic(&phi);
    let phi_hat2 = phi_hat * phi_hat;
    // Left Jacobian of SO3.
    let jacobian = if theta < S::eps() {
        OMatrixf::<S, 3, 3>::identity()
            + phi_hat * S::from_f64(0.5)
            + phi_hat2 * S::from_f64(1.0 / 6.0)
    } else {
        OMatrixf::<S, 3, 3>::identity()
            + phi_hat * ((S::one() - theta.cos()) / (theta * theta))
            + phi_hat2 * ((theta - theta.sin()) / (theta * theta * theta))
    };
    let translation = jacobian * rho;

    let mut m = OMatrixf::<S, 4, 4>::identity();
    m.fixed_view_mut::<3, 3>(0, 0).copy_from(&rotation);
    m.fixed_view_mut::<3, 1>(0, 3).copy_from(&translation);
    m
}

/// SE3 logarithm, `[ρ; φ]` with `ρ = Jl^-1(φ)·t`.
pub fn se3_log_generic<S: LieScalar>(m: &OMatrixf<S, 4, 4>) -> OVectorf<S, 6> {
    let rotation = m.fixed_view::<3, 3>(0, 0).into_owned();
    let translation = m.fixed_view::<3, 1>(0, 3).into_owned();

    let phi = so3_log_generic(&rotation);
    let theta = squared_norm(&phi).sqrt();

    let first = cross_generic(&phi, &translation);
    let second = cross_generic(&phi, &first);
    let rho = if theta < S::eps() {
        translation - first * S::from_f64(0.5) + second * S::from_f64(1.0 / 12.0)
    } else {
        let half = S::from_f64(0.5) * theta;
        let c = (S::one() - half * half.cos() / half.sin()) / (theta * theta);
        translation - first * S::from_f64(0.5) + second * c
    };

    OVectorf::<S, 6>::from_fn(|i, _| if i < 3 { rho[i] } else { phi[i - 3] })
}

/// SE3 inverse `[R, t]^-1 = [R^T, -R^T t]`, without a generic matrix inverse.
pub fn se3_inverse_generic<S: LieScalar>(m: &OMatrixf<S, 4, 4>) -> OMatrixf<S, 4, 4> {
    let rotation_t = m.fixed_view::<3, 3>(0, 0).transpose();
    let translation = m.fixed_view::<3, 1>(0, 3);
    let new_translation = -(rotation_t * translation);

    let mut out = OMatrixf::<S, 4, 4>::identity();
    out.fixed_view_mut::<3, 3>(0, 0).copy_from(&rotation_t);
    out.fixed_view_mut::<3, 1>(0, 3).copy_from(&new_translation);
    out
}

/// Hat of a tangent `[ρ; φ]`, over any scalar.
pub fn se3_hat_generic<S: LieScalar>(xi: &OVectorf<S, 6>) -> OMatrixf<S, 4, 4> {
    let phi = OVectorf::<S, 3>::new(xi[3], xi[4], xi[5]);
    let mut m = OMatrixf::<S, 4, 4>::zeros();
    m.fixed_view_mut::<3, 3>(0, 0).copy_from(&hat_generic(&phi));
    m[(0, 3)] = xi[0];
    m[(1, 3)] = xi[1];
    m[(2, 3)] = xi[2];
    m
}

/// Vee of an algebra element, over any scalar.
pub fn se3_vee_generic<S: LieScalar>(m: &OMatrixf<S, 4, 4>) -> OVectorf<S, 6> {
    OVectorf::<S, 6>::new(
        m[(0, 3)],
        m[(1, 3)],
        m[(2, 3)],
        m[(2, 1)],
        m[(0, 2)],
        m[(1, 0)],
    )
}

/// Rigid composition for a scalar-parameterized `SE3`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompositionSE3<S: LieScalar>(core::marker::PhantomData<S>);

impl<S: LieScalar> CompositionTrait<SE3<S>> for CompositionSE3<S> {
    fn comp(rhs: ManifoldW<SE3<S>>, lhs: ManifoldW<SE3<S>>) -> ManifoldW<SE3<S>> {
        ManifoldW::new(rhs.into_inner() * lhs.into_inner())
    }

    fn comp_assign(self_: &mut ManifoldW<SE3<S>>, rhs: ManifoldW<SE3<S>>) {
        self_.inner *= rhs.inner;
    }

    fn comp_pt(rhs: ManifoldW<SE3<S>>, lhs: PointW<SE3<S>>) -> PointW<SE3<S>> {
        let m = rhs.inner;
        let p = lhs.inner;
        PointW::new(OVectorf::<S, 3>::new(
            m[(0, 0)] * p[0] + m[(0, 1)] * p[1] + m[(0, 2)] * p[2] + m[(0, 3)],
            m[(1, 0)] * p[0] + m[(1, 1)] * p[1] + m[(1, 2)] * p[2] + m[(1, 3)],
            m[(2, 0)] * p[0] + m[(2, 1)] * p[1] + m[(2, 2)] * p[2] + m[(2, 3)],
        ))
    }

    fn comp_pt_assign(self_: &mut PointW<SE3<S>>, rhs: ManifoldW<SE3<S>>) {
        *self_ = Self::comp_pt(rhs, *self_);
    }
}

#[cfg(test)]
mod tests {

    #![allow(unused_variables)]
    #![allow(warnings)]
    use core::f64;

    use super::*;
    use crate::assert_matrices_approx_eq;
    use crate::lie_types::lie::SqMatrixTrait;

    const CMP_E: f64 = 1e-5;
    const CMP_HIGH: f64 = 1e-3;

    const EPS_DOUBLE: f64 = <SO3<f64> as LieTrait>::EPS * 2.0;
    const EPS_HALF: f64 = <SO3<f64> as LieTrait>::EPS * 0.5;

    fn test_log_exp_back_and_forth(t: TangentW<SE3>, tol: f64) {
        println!("inner {}", t.as_inner());
        let _new_t = t.eexp().llog();
        println!("exp {}", t.eexp().as_inner());
        println!("log {}", t.eexp().llog().as_inner());
        assert_matrices_approx_eq!(t.as_inner(), _new_t.as_inner(), tol);
    }

    fn test_log_exp(t: TangentW<SE3>, index: usize, tol: f64) {
        let mut tplus_before_eps = t;
        tplus_before_eps.inner[index] += EPS_HALF;

        let mut tplus_after_eps = t;
        tplus_after_eps.inner[index] += EPS_DOUBLE;

        let mut tminus_before_eps = t;
        tminus_before_eps.inner[index] -= EPS_HALF;

        let mut tminus_after_eps = t;
        tminus_after_eps.inner[index] -= EPS_DOUBLE;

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
        let z: TangentW<SE3> = <SE3 as LieTrait>::TangentT::zeros().into();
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

    #[ignore = "incorrect_test"]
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
        println!("adjoint: {}", adj.as_inner());
    }

    #[test]
    fn se3_point_jacobians() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 1.2, 1.3, 0.1, 0.2, 0.3]);
        let se3 = t1.eexp();
        let pt: PointW<SE3> = PointW::na_new([2.0, 3.0, 1.0]);

        let j_manifold = se3.point_jacobian_wrt_manifold(&pt);
        let j_point = se3.point_jacobian_wrt_point();
        println!("jacobian manifold: {}", j_manifold.as_inner());
        println!("jacobian point: {}", j_point.as_inner());
    }

    #[test]
    fn se3_from_xyzrpy() {
        let se3_1 = SE3::from_xyzrpy(1.0, 2.0, 3.0, 0.1, 0.2, 0.3);
        let se3_2: TangentW<SE3> = TangentW::na_new([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
        let se3_2_exp = se3_2.eexp();
        assert_matrices_approx_eq!(se3_1.as_inner(), se3_2_exp.as_inner(), 1e-10);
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

        let R = se3.get_rotation();
        let t = se3.get_translation();

        println!("rotation: {}", R.as_inner());
        println!("translation: {}", t.as_inner());
    }

    #[test]
    fn lie_family_instantiations() {
        use crate::lie_types::scalar::Dual;
        use crate::lie_types::se2::SE2;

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
        let lifted = <SE3 as LieTrait>::map_manifold_scalar::<f64, Dual, _>(x, Dual::from_f64);
        let back = <SE3 as LieTrait>::map_manifold_scalar::<Dual, f64, _>(lifted, |d: Dual| d.re);
        assert_matrices_approx_eq!(x.as_inner(), back.as_inner(), 1e-12);

        // ...and a seeded tangent extracts as the matching unit column.
        let eps = <SE3 as LieTrait>::map_tangent_scalar::<Dual, f64, _>(
            <SE3 as LieTrait>::seed_tangent(2),
            |d: Dual| d.eps,
        );
        let mut expected = OVectorf::<f64, 6>::zeros();
        expected[2] = 1.0;
        assert_matrices_approx_eq!(eps.as_inner(), expected.as_view(), 1e-12);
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
