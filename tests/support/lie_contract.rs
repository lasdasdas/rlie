use nalgebra as na;

use rlie::lie_types::lie::{LieTrait, ManifoldW, PointW, TangentOf, TangentW};
use rlie::lie_types::matrix::{FromDMatrix, RealNorm, ScalarMatrix, SqScalarMatrix, ToDMatrix};
use rlie::lie_types::scalar::DualN;

use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::groups::se3::SE3;
use rlie::lie_types::groups::so3::SO3;

#[derive(Clone, Copy, Debug)]
pub struct LieTolerances {
    pub roundtrip: f64,
    pub group: f64,
    pub jacobian_identity: f64,
    pub jacobian_fd: f64,
    pub action_fd: f64,
    pub dual: f64,
}

const fn lcg_next(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    *seed
}

pub fn lcg_f64(seed: &mut u64) -> f64 {
    ((lcg_next(seed) >> 11) as f64) / ((1u64 << 53) as f64)
}

pub trait LieGroupFixture: LieTrait<Scalar = f64, Of<f64> = Self> + Copy + 'static
where
    Self::ActJacobianManifoldT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    Self::ActJacobianPointT: SqScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    Self::AlgebraT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    Self::JacobianT: SqScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    Self::ManifoldT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    Self::PointT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    Self::TangentT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    Self::ActJacobianManifoldT: std::ops::Neg<Output = Self::ActJacobianManifoldT>,
    Self::ActJacobianPointT:
        std::ops::Neg<Output = Self::ActJacobianPointT> + rlie::lie_types::matrix::SqMatrixTrait,
    Self::AlgebraT: Copy,
    Self::JacobianT: std::ops::Neg<Output = Self::JacobianT>
        + std::ops::Mul<Self::JacobianT, Output = Self::JacobianT>
        + rlie::lie_types::matrix::SqMatrixTrait,
    Self::ManifoldT: Copy,
    Self::PointT: Copy
        + std::ops::Add<Self::PointT, Output = Self::PointT>
        + std::ops::Sub<Self::PointT, Output = Self::PointT>,
    Self::TangentT: std::ops::Neg<Output = Self::TangentT>,
{
    fn label() -> &'static str;
    fn sample_tangents() -> Vec<TangentW<Self>>;
    fn boundary_tangents() -> Vec<TangentW<Self>>;
    fn sample_points() -> Vec<PointW<Self>>;
    fn tolerances() -> LieTolerances;
    fn random_tangent(seed: &mut u64) -> TangentW<Self>;
    fn fd_eps() -> f64 {
        1e-6
    }

    fn tangent_samples_dv() -> Vec<na::DVector<f64>> {
        Self::sample_tangents()
            .into_iter()
            .chain(Self::boundary_tangents())
            .map(|t| dvec_from_tangent(&t))
            .collect()
    }

    fn dual_tangent(x: &na::DVector<f64>, lane: usize) -> TangentOf<Self, DualN<2>> {
        let base = tangent_from_dv::<Self>(x);
        let real = base.as_inner().map_scalar(DualN::<2>::constant_n);
        let seed = <Self::TangentT as ScalarMatrix>::seed_dual_lane::<2>(lane, lane);
        TangentW::new(real + seed)
    }

    fn exp_dm(x: &na::DVector<f64>) -> na::DMatrix<f64> {
        tangent_from_dv::<Self>(x).eexp().as_inner().to_dm()
    }

    fn jl_dm(x: &na::DVector<f64>) -> na::DMatrix<f64> {
        tangent_from_dv::<Self>(x)
            .left_jacobian()
            .as_inner()
            .to_dm()
    }

    fn dual_exp_lane(x: &na::DVector<f64>, lane: usize) -> (na::DMatrix<f64>, na::DMatrix<f64>) {
        let g = Self::dual_tangent(x, lane).eexp();
        dual_matrix_parts(g.as_inner(), lane)
    }

    fn dual_jl_lane(x: &na::DVector<f64>, lane: usize) -> (na::DMatrix<f64>, na::DMatrix<f64>) {
        let j = Self::dual_tangent(x, lane).left_jacobian();
        dual_matrix_parts(j.as_inner(), lane)
    }

    fn log_re_dv(g_re: &na::DMatrix<f64>) -> na::DVector<f64> {
        let m = <Self::ManifoldT as FromDMatrix>::from_dm(g_re.clone());
        dvec_from_tangent(&ManifoldW::<Self>::new(m).llog())
    }
}

fn dual_matrix_parts<M>(m: &M, lane: usize) -> (na::DMatrix<f64>, na::DMatrix<f64>)
where
    M: ScalarMatrix<Scalar = DualN<2>>,
{
    let rows = M::NROWS;
    let cols = M::NCOLS;
    let vals = m.as_scalar_slice();
    let mut re = na::DMatrix::<f64>::zeros(rows, cols);
    let mut eps = na::DMatrix::<f64>::zeros(rows, cols);
    for c in 0..cols {
        for r in 0..rows {
            let v = vals[c * rows + r];
            re[(r, c)] = v.re;
            eps[(r, c)] = v.eps_lane(lane);
        }
    }
    (re, eps)
}

fn tangent_from_dv<G>(v: &na::DVector<f64>) -> TangentW<G>
where
    G: LieTrait<Scalar = f64>,
    G::TangentT: FromDMatrix,
{
    TangentW::<G>::from_dv(v.clone())
}

fn point_from_dv<G>(v: &na::DVector<f64>) -> PointW<G>
where
    G: LieTrait<Scalar = f64>,
    G::PointT: FromDMatrix,
{
    PointW::<G>::from_dv(v.clone())
}

pub fn assert_dm_close(label: &str, got: &na::DMatrix<f64>, expected: &na::DMatrix<f64>, tol: f64) {
    super::assertions::assert_matrix_close(label, &got.as_view(), &expected.as_view(), tol, 0.0);
}

fn dvec_from_tangent<G>(t: &TangentW<G>) -> na::DVector<f64>
where
    G: LieTrait<Scalar = f64>,
    G::TangentT: ToDMatrix,
{
    let m = t.as_inner().to_dm();
    na::DVector::from_fn(m.nrows() * m.ncols(), |i, _| m[(i, 0)])
}

fn dvec_from_point<G>(p: &PointW<G>) -> na::DVector<f64>
where
    G: LieTrait<Scalar = f64>,
    G::PointT: ToDMatrix,
{
    let m = p.as_inner().to_dm();
    na::DVector::from_fn(m.nrows() * m.ncols(), |i, _| m[(i, 0)])
}

pub fn central_diff<F>(x: &na::DVector<f64>, eps: f64, mut f: F) -> na::DMatrix<f64>
where
    F: FnMut(&na::DVector<f64>) -> na::DVector<f64>,
{
    let y0 = f(x);
    let mut j = na::DMatrix::<f64>::zeros(y0.len(), x.len());
    for k in 0..x.len() {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[k] += eps;
        xm[k] -= eps;
        let yp = f(&xp);
        let ym = f(&xm);
        let col = (&yp - &ym) / (2.0 * eps);
        j.column_mut(k).copy_from(&col);
    }
    j
}

fn manifold_delta_norm<G>(a: &ManifoldW<G>, b: &ManifoldW<G>) -> f64
where
    G: LieTrait<Scalar = f64>,
    G::ManifoldT: Copy + ToDMatrix,
    G::TangentT: ToDMatrix,
    G::JacobianT: ToDMatrix,
{
    (a.inverse() * *b).llog().as_inner().to_dm().norm()
}

pub fn check_shape_and_basic<G>()
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    #[allow(clippy::let_unit_value, clippy::ignored_unit_patterns)]
    let _ = G::SHAPE_CONTRACT;
    let t = G::sample_tangents()
        .into_iter()
        .next()
        .expect("fixture has sample tangent");
    let m = t.as_inner().to_dm();
    assert_eq!(m.nrows(), G::OSIZE);
    assert_eq!(m.ncols(), 1);
    let g = t.eexp();
    let _ = g.llog();
}
pub fn check_exp_log_hat_vee<G>()
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().roundtrip;
    for t in G::sample_tangents()
        .into_iter()
        .chain(G::boundary_tangents())
    {
        let h = t.hat();
        let back = h.vee();
        assert_dm_close(
            &format!("{} hat/vee", G::label()),
            &back.as_inner().to_dm(),
            &t.as_inner().to_dm(),
            tol,
        );
        let g = t.eexp();
        let t2 = g.llog();
        assert_dm_close(
            &format!("{} log(exp(t))", G::label()),
            &t2.as_inner().to_dm(),
            &t.as_inner().to_dm(),
            tol,
        );
        let g2 = t2.eexp();
        let err = manifold_delta_norm::<G>(&g, &g2);
        assert!(
            err <= tol,
            "{} exp(log(g)) err={err:e} tol={tol:e}",
            G::label()
        );
    }
}

pub fn check_group_axioms<G>()
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().group;
    let samples: Vec<_> = G::sample_tangents().into_iter().take(4).collect();
    if samples.is_empty() {
        return;
    }
    let gs: Vec<_> = samples.iter().map(|t| t.eexp()).collect();
    let id = gs[0] * gs[0].inverse();
    for g in &gs {
        let e1 = manifold_delta_norm::<G>(&(*g * id), g);
        let e2 = manifold_delta_norm::<G>(&(id * *g), g);
        assert!(e1 <= tol, "{} identity right err={e1:e}", G::label());
        assert!(e2 <= tol, "{} identity left err={e2:e}", G::label());
        let inv = g.inverse();
        let e3 = manifold_delta_norm::<G>(&(*g * inv), &id);
        let e4 = manifold_delta_norm::<G>(&(inv * *g), &id);
        assert!(e3 <= tol, "{} inverse err={e3:e}", G::label());
        assert!(e4 <= tol, "{} inverse err={e4:e}", G::label());
    }
    if gs.len() >= 3 {
        let a = gs[0];
        let b = gs[1];
        let c = gs[2];
        let e = manifold_delta_norm::<G>(&((a * b) * c), &(a * (b * c)));
        assert!(e <= tol, "{} associativity err={e:e}", G::label());
    }
}

pub fn check_adjoint<G>()
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().group;
    let gs: Vec<_> = G::sample_tangents()
        .into_iter()
        .take(3)
        .map(|t| t.eexp())
        .collect();
    let xs: Vec<_> = G::sample_tangents().into_iter().take(3).collect();
    for g in &gs {
        let ad = g.adjoint().as_inner().to_dm();
        for x in &xs {
            let lhs = (*g * x.eexp() * g.inverse()).llog().as_inner().to_dm();
            let xdm = dvec_from_tangent::<G>(x);
            let rhs = &ad * xdm;
            let rhs_dm = na::DMatrix::from_column_slice(rhs.len(), 1, rhs.as_slice());
            assert_dm_close(&format!("{} adjoint", G::label()), &lhs, &rhs_dm, tol);
        }
    }
}

pub fn check_jacobian_identities<G>()
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().jacobian_identity;
    let i = na::DMatrix::<f64>::identity(G::OSIZE, G::OSIZE);
    for t in G::sample_tangents()
        .into_iter()
        .chain(G::boundary_tangents())
    {
        let jl = t.left_jacobian().as_inner().to_dm();
        let jr = t.right_jacobian().as_inner().to_dm();
        let jli = t.left_jacobian_inv().as_inner().to_dm();
        let jri = t.right_jacobian_inv().as_inner().to_dm();
        assert_dm_close(&format!("{} Jl*Jl_inv", G::label()), &(&jl * &jli), &i, tol);
        assert_dm_close(&format!("{} Jr*Jr_inv", G::label()), &(&jr * &jri), &i, tol);

        let neg = -t;
        let jl_neg = neg.left_jacobian().as_inner().to_dm();
        assert_dm_close(&format!("{} Jr(t)=Jl(-t)", G::label()), &jr, &jl_neg, tol);

        let ad = t.eexp().adjoint().as_inner().to_dm();
        let jl_jri = &jl * &jri;
        assert_dm_close(&format!("{} Ad=Jl*Jr_inv", G::label()), &ad, &jl_jri, tol);
    }
}
pub fn check_jacobian_fd<G>()
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().jacobian_fd;
    let eps = G::fd_eps();
    for t in G::sample_tangents().into_iter().take(6) {
        let x = dvec_from_tangent::<G>(&t);
        let gx = t.eexp();
        let jl = t.left_jacobian().as_inner().to_dm();
        let jr = t.right_jacobian().as_inner().to_dm();
        let right_num = central_diff(&x, eps, |xx| {
            let gx2 = tangent_from_dv::<G>(xx).eexp();
            dvec_from_tangent::<G>(&(gx.inverse() * gx2).llog())
        });
        let left_num = central_diff(&x, eps, |xx| {
            let gx2 = tangent_from_dv::<G>(xx).eexp();
            dvec_from_tangent::<G>(&(gx2 * gx.inverse()).llog())
        });
        assert_dm_close(
            &format!("{} right Jacobian FD", G::label()),
            &right_num,
            &jr,
            tol,
        );
        assert_dm_close(
            &format!("{} left Jacobian FD", G::label()),
            &left_num,
            &jl,
            tol,
        );
    }
}

pub fn check_point_action_jacobians_fd<G>()
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix + Copy,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().action_fd;
    let eps = G::fd_eps();
    let Some(pt) = G::sample_points().into_iter().next() else {
        return;
    };
    let t = G::sample_tangents()
        .into_iter()
        .find(|x| dvec_from_tangent::<G>(x).norm() > 1e-3)
        .unwrap_or_else(|| G::sample_tangents()[0].clone());
    let g = t.eexp();
    let base = g * pt;
    let base_v = dvec_from_point::<G>(&base);
    let j_m = g.point_jacobian_wrt_manifold(&pt).as_inner().to_dm();
    let j_p = g.point_jacobian_wrt_point().as_inner().to_dm();

    for k in 0..G::OSIZE {
        let mut delta = na::DVector::<f64>::zeros(G::OSIZE);
        delta[k] = eps;
        let tau = tangent_from_dv::<G>(&delta);
        let g_pert = g * tau.eexp();
        let p_pert = g_pert * pt;
        let num = (dvec_from_point::<G>(&p_pert) - &base_v) / eps;
        let num_trim = num.rows(0, G::PTOSIZE).into_owned();
        let col = j_m.column(k).into_owned();
        let err = (&num_trim - &col).norm();
        assert!(
            err <= tol,
            "{} action/manifold jac err={err:e} k={k}",
            G::label()
        );
    }

    let pt_v = dvec_from_point::<G>(&pt);
    for k in 0..G::PTOSIZE {
        let mut dp = na::DVector::<f64>::zeros(G::PTSIZE);
        dp[k] = eps;
        let perturbed_point = point_from_dv::<G>(&(&pt_v + &dp));
        let mapped_perturbed = g * perturbed_point;
        let num = (dvec_from_point::<G>(&mapped_perturbed) - &base_v) / eps;
        let col = j_p.column(k).rows(0, G::PTOSIZE).into_owned();
        let num_trim = num.rows(0, G::PTOSIZE).into_owned();
        let err = (&num_trim - &col).norm();
        assert!(
            err <= tol,
            "{} action/point jac err={err:e} k={k}",
            G::label()
        );
    }
}

pub fn check_randomized_roundtrip<G>(n: usize, mut seed: u64)
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().roundtrip;
    for _ in 0..n {
        let t = G::random_tangent(&mut seed);
        let g = t.eexp();
        let back = g.llog();
        assert_dm_close(
            &format!("{} random log(exp(t))", G::label()),
            &back.as_inner().to_dm(),
            &t.as_inner().to_dm(),
            tol,
        );
        let g2 = back.eexp();
        let err = manifold_delta_norm::<G>(&g, &g2);
        assert!(
            err <= tol,
            "{} random exp(log(g)) err={err:e} tol={tol:e}",
            G::label()
        );
    }
}

pub fn check_randomized_adjoint<G>(n: usize, mut seed: u64)
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().group;
    for _ in 0..n {
        let g = G::random_tangent(&mut seed).eexp();
        let x = G::random_tangent(&mut seed);
        let lhs = (g * x.eexp() * g.inverse()).llog().as_inner().to_dm();
        let rhs = g.adjoint().as_inner().to_dm() * dvec_from_tangent::<G>(&x);
        let rhs = na::DMatrix::from_column_slice(rhs.len(), 1, rhs.as_slice());
        assert_dm_close(&format!("{} random adjoint", G::label()), &lhs, &rhs, tol);
    }
}

pub fn check_randomized_jacobian_identities<G>(n: usize, mut seed: u64)
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().jacobian_identity;
    let id = na::DMatrix::<f64>::identity(G::OSIZE, G::OSIZE);
    for _ in 0..n {
        let t = G::random_tangent(&mut seed);
        let jl = t.left_jacobian().as_inner().to_dm();
        let jr = t.right_jacobian().as_inner().to_dm();
        let jli = t.left_jacobian_inv().as_inner().to_dm();
        let jri = t.right_jacobian_inv().as_inner().to_dm();
        assert_dm_close(
            &format!("{} random Jl*Jl_inv", G::label()),
            &(&jl * &jli),
            &id,
            tol,
        );
        assert_dm_close(
            &format!("{} random Jr*Jr_inv", G::label()),
            &(&jr * &jri),
            &id,
            tol,
        );
        let jl_neg = (-t).left_jacobian().as_inner().to_dm();
        assert_dm_close(
            &format!("{} random Jr=Jl(-t)", G::label()),
            &jr,
            &jl_neg,
            tol,
        );
        let ad = t.eexp().adjoint().as_inner().to_dm();
        assert_dm_close(
            &format!("{} random Ad=Jl*Jr_inv", G::label()),
            &ad,
            &(&jl * &jri),
            tol,
        );
    }
}

pub fn check_randomized_jacobian_fd<G>(n: usize, mut seed: u64)
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    let tol = G::tolerances().jacobian_fd;
    let eps = G::fd_eps();
    for _ in 0..n {
        let t = G::random_tangent(&mut seed);
        let x = dvec_from_tangent::<G>(&t);
        let gx = t.eexp();
        let jl = t.left_jacobian().as_inner().to_dm();
        let jr = t.right_jacobian().as_inner().to_dm();
        let right_num = central_diff(&x, eps, |xx| {
            let gx2 = tangent_from_dv::<G>(xx).eexp();
            dvec_from_tangent::<G>(&(gx.inverse() * gx2).llog())
        });
        let left_num = central_diff(&x, eps, |xx| {
            let gx2 = tangent_from_dv::<G>(xx).eexp();
            dvec_from_tangent::<G>(&(gx2 * gx.inverse()).llog())
        });
        assert_dm_close(
            &format!("{} random right Jacobian FD", G::label()),
            &right_num,
            &jr,
            tol,
        );
        assert_dm_close(
            &format!("{} random left Jacobian FD", G::label()),
            &left_num,
            &jl,
            tol,
        );
    }
}

pub fn check_randomized_contract<G>(n: usize, seed: u64)
where
    G: LieGroupFixture,
    G::TangentT: ToDMatrix + FromDMatrix,
    G::ManifoldT: ToDMatrix + Copy,
    G::AlgebraT: ToDMatrix,
    G::JacobianT: ToDMatrix,
    G::PointT: ToDMatrix + FromDMatrix,
    G::ActJacobianManifoldT: ToDMatrix,
    G::ActJacobianPointT: ToDMatrix,
{
    check_randomized_roundtrip::<G>(n, seed);
    check_randomized_adjoint::<G>(n / 2, seed ^ 0xA11C_E001);
    check_randomized_jacobian_identities::<G>(n, seed ^ 0x7AC0_B001);
    check_randomized_jacobian_fd::<G>((n / 4).max(20), seed ^ 0xFD00_C001);
}

macro_rules! lie_group_contract_tests {
    ($modname:ident, $group:ty, fixture = $fixture:ty) => {
        mod $modname {
            use super::lie_contract;
            #[test]
            fn shape_and_basic() {
                lie_contract::check_shape_and_basic::<$fixture>();
            }
            #[test]
            fn exp_log_hat_vee() {
                lie_contract::check_exp_log_hat_vee::<$fixture>();
            }
            #[test]
            fn group_axioms() {
                lie_contract::check_group_axioms::<$fixture>();
            }
            #[test]
            fn adjoint_identity() {
                lie_contract::check_adjoint::<$fixture>();
            }
            #[test]
            fn jacobian_identities() {
                lie_contract::check_jacobian_identities::<$fixture>();
            }
            #[test]
            fn jacobian_finite_difference() {
                lie_contract::check_jacobian_fd::<$fixture>();
            }
            #[test]
            fn point_action_jacobians() {
                lie_contract::check_point_action_jacobians_fd::<$fixture>();
            }
            #[test]
            fn randomized_contract() {
                lie_contract::check_randomized_contract::<$fixture>(120, 0x5EED_0001);
            }
        }
    };
    ($modname:ident, $group:ty) => {
        lie_group_contract_tests!($modname, $group, fixture = $group);
    };
}

pub fn check_dual_lane_parity<G>()
where
    G: LieGroupFixture,
    G::ActJacobianManifoldT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    G::ActJacobianPointT: SqScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    G::AlgebraT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    G::JacobianT: SqScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    G::ManifoldT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    G::PointT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    G::TangentT: ScalarMatrix<Scalar = f64> + FromDMatrix + RealNorm + ToDMatrix,
    G::ActJacobianManifoldT: std::ops::Neg<Output = G::ActJacobianManifoldT>,
    G::ActJacobianPointT:
        std::ops::Neg<Output = G::ActJacobianPointT> + rlie::lie_types::matrix::SqMatrixTrait,
    G::AlgebraT: Copy,
    G::JacobianT: std::ops::Neg<Output = G::JacobianT>
        + std::ops::Mul<G::JacobianT, Output = G::JacobianT>
        + rlie::lie_types::matrix::SqMatrixTrait,
    G::ManifoldT: Copy,
    G::PointT: Copy
        + std::ops::Add<G::PointT, Output = G::PointT>
        + std::ops::Sub<G::PointT, Output = G::PointT>,
    G::TangentT: std::ops::Neg<Output = G::TangentT>,
{
    let label = G::label();
    let samples = G::tangent_samples_dv();
    let tol = G::tolerances().dual;
    let h = 1e-7;
    for x in samples.iter().take(5) {
        let g = G::exp_dm(x);
        let jl = G::jl_dm(x);
        for lane in 0..core::cmp::min(2, G::OSIZE) {
            let (g_re, g_eps) = G::dual_exp_lane(x, lane);
            let (jl_re, jl_eps) = G::dual_jl_lane(x, lane);
            assert_dm_close(&format!("{label} dual exp re lane {lane}"), &g_re, &g, tol);
            assert_dm_close(&format!("{label} dual jl re lane {lane}"), &jl_re, &jl, tol);

            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[lane] += h;
            xm[lane] -= h;
            let gp = G::exp_dm(&xp);
            let gm = G::exp_dm(&xm);
            let fd = (&gp - &gm) / (2.0 * h);
            assert_dm_close(
                &format!("{label} dual exp eps lane {lane}"),
                &g_eps,
                &fd,
                1e-5,
            );

            let jlp = G::jl_dm(&xp);
            let jlm = G::jl_dm(&xm);
            let fdj = (&jlp - &jlm) / (2.0 * h);
            assert_dm_close(
                &format!("{label} dual jl eps lane {lane}"),
                &jl_eps,
                &fdj,
                1e-5,
            );

            let back_re = G::log_re_dv(&g_re);
            let back_dm = na::DMatrix::from_column_slice(x.len(), 1, x.as_slice());
            let back_dm_got = na::DMatrix::from_column_slice(back_re.len(), 1, back_re.as_slice());
            assert_dm_close(
                &format!("{label} dual log re lane {lane}"),
                &back_dm_got,
                &back_dm,
                tol,
            );
        }
    }
}

impl LieGroupFixture for SO3 {
    fn label() -> &'static str {
        "SO3"
    }
    fn sample_tangents() -> Vec<TangentW<Self>> {
        vec![
            TangentW::<Self>::na_new([0.0, 0.0, 0.0]),
            TangentW::<Self>::na_new([1e-8, -2e-8, 1.5e-8]),
            TangentW::<Self>::na_new([0.2, -0.1, 0.3]),
            TangentW::<Self>::na_new([0.3, 0.1, -0.2]),
        ]
    }
    fn boundary_tangents() -> Vec<TangentW<Self>> {
        let pi = std::f64::consts::PI;
        vec![
            TangentW::<Self>::na_new([1e-12, 0.0, 0.0]),
            TangentW::<Self>::na_new([1e-3, 0.0, 0.0]),
            TangentW::<Self>::na_new([pi - 1e-3, 0.0, 0.0]),
        ]
    }
    fn sample_points() -> Vec<PointW<Self>> {
        vec![PointW::<Self>::na_new([1.0, 2.0, 3.0, 1.0])]
    }
    fn tolerances() -> LieTolerances {
        LieTolerances {
            roundtrip: 2e-6,
            group: 2e-8,
            jacobian_identity: 2e-8,
            jacobian_fd: 1e-7,
            action_fd: 2e-5,
            dual: 1e-9,
        }
    }
    fn fd_eps() -> f64 {
        1e-5
    }
    fn random_tangent(seed: &mut u64) -> TangentW<Self> {
        let angle = match lcg_next(seed) % 8 {
            0 => 0.0,
            1 => 1e-12 * (lcg_f64(seed) + 0.1),
            2 => 1e-8 * (lcg_f64(seed) + 0.1),
            3 => 1e-4 * (lcg_f64(seed) + 0.1),
            4 => 1e-2 * (lcg_f64(seed) + 0.1),
            5 => 0.8 + lcg_f64(seed) * 0.4,
            _ => lcg_f64(seed) * 1.0,
        };
        let z = lcg_f64(seed).mul_add(2.0, -1.0);
        let theta = lcg_f64(seed) * std::f64::consts::TAU;
        let rxy = (1.0 - z * z).max(0.0).sqrt();
        let (sin_theta, cos_theta) = theta.sin_cos();
        TangentW::<Self>::na_new([rxy * cos_theta * angle, rxy * sin_theta * angle, z * angle])
    }
}

impl LieGroupFixture for SE2 {
    fn label() -> &'static str {
        "SE2"
    }
    fn sample_tangents() -> Vec<TangentW<Self>> {
        vec![
            TangentW::<Self>::na_new([0.0, 0.0, 0.0]),
            TangentW::<Self>::na_new([1e-8, -2e-8, 1e-8]),
            TangentW::<Self>::na_new([0.3, -0.2, 0.1]),
            TangentW::<Self>::na_new([0.5, -0.3, 0.4]),
        ]
    }
    fn boundary_tangents() -> Vec<TangentW<Self>> {
        let pi = std::f64::consts::PI;
        vec![
            TangentW::<Self>::na_new([0.1, -0.2, 1e-12]),
            TangentW::<Self>::na_new([0.1, -0.2, 1e-3]),
            TangentW::<Self>::na_new([0.1, -0.2, pi - 1e-3]),
        ]
    }
    fn sample_points() -> Vec<PointW<Self>> {
        vec![PointW::<Self>::na_new([1.0, 2.0])]
    }
    fn tolerances() -> LieTolerances {
        LieTolerances {
            roundtrip: 1e-8,
            group: 1e-8,
            jacobian_identity: 1e-8,
            jacobian_fd: 1e-7,
            action_fd: 2e-5,
            dual: 1e-9,
        }
    }
    fn fd_eps() -> f64 {
        1e-5
    }
    fn random_tangent(seed: &mut u64) -> TangentW<Self> {
        let x = lcg_f64(seed).mul_add(4.0, -2.0);
        let y = lcg_f64(seed).mul_add(4.0, -2.0);
        let th = match lcg_next(seed) % 7 {
            0 => 0.0,
            1 => 1e-12 * (lcg_f64(seed) + 0.1),
            2 => 1e-8 * (lcg_f64(seed) + 0.1),
            3 => 1e-4 * (lcg_f64(seed) + 0.1),
            4 => 1.0 + lcg_f64(seed) * 0.5,
            _ => lcg_f64(seed).mul_add(2.4, -1.2),
        };
        TangentW::<Self>::na_new([x, y, th])
    }
}

impl LieGroupFixture for SE3 {
    fn label() -> &'static str {
        "SE3"
    }
    fn sample_tangents() -> Vec<TangentW<Self>> {
        vec![
            TangentW::<Self>::na_new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            TangentW::<Self>::na_new([1e-8, -2e-8, 1e-8, 1e-8, 0.0, -1e-8]),
            TangentW::<Self>::na_new([0.1, -0.2, 0.3, 0.05, -0.02, 0.03]),
            TangentW::<Self>::na_new([0.2, -0.1, 0.2, 0.1, -0.05, 0.08]),
        ]
    }
    fn boundary_tangents() -> Vec<TangentW<Self>> {
        let pi = std::f64::consts::PI;
        vec![
            TangentW::<Self>::na_new([0.1, -0.2, 0.3, 1e-12, 0.0, 0.0]),
            TangentW::<Self>::na_new([0.1, -0.2, 0.3, 1e-3, 0.0, 0.0]),
            TangentW::<Self>::na_new([0.1, -0.2, 0.3, pi - 1e-2, 0.0, 0.0]),
        ]
    }
    fn sample_points() -> Vec<PointW<Self>> {
        vec![PointW::<Self>::na_new([1.0, 2.0, 3.0])]
    }
    fn tolerances() -> LieTolerances {
        LieTolerances {
            roundtrip: 2e-6,
            group: 2e-8,
            jacobian_identity: 5e-7,
            jacobian_fd: 1e-7,
            action_fd: 2e-5,
            dual: 1e-9,
        }
    }
    fn fd_eps() -> f64 {
        1e-5
    }
    fn random_tangent(seed: &mut u64) -> TangentW<Self> {
        let x = lcg_f64(seed).mul_add(2.0, -1.0);
        let y = lcg_f64(seed).mul_add(2.0, -1.0);
        let z = lcg_f64(seed).mul_add(2.0, -1.0);
        let angle = match lcg_next(seed) % 8 {
            0 => 0.0,
            1 => 1e-12 * (lcg_f64(seed) + 0.1),
            2 => 1e-8 * (lcg_f64(seed) + 0.1),
            3 => 1e-4 * (lcg_f64(seed) + 0.1),
            4 => 1e-2 * (lcg_f64(seed) + 0.1),
            _ => lcg_f64(seed) * 0.5,
        };
        let uz = lcg_f64(seed).mul_add(2.0, -1.0);
        let theta = lcg_f64(seed) * std::f64::consts::TAU;
        let rxy = (1.0 - uz * uz).max(0.0).sqrt();
        let (sin_theta, cos_theta) = theta.sin_cos();
        TangentW::<Self>::na_new([
            x,
            y,
            z,
            rxy * cos_theta * angle,
            rxy * sin_theta * angle,
            uz * angle,
        ])
    }
}
