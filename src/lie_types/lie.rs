#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use core::fmt;
use std::convert::From;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::lie_types::scalar::Dual;
pub use crate::lie_types::scalar::LieScalar;

// Prelude: Matrix properties that we will need
//

// Square matrix properties
// M: Matrix type itself
pub trait MatrixTrait {
    fn zeros() -> Self;
    fn nrows() -> usize;
    fn ncols() -> usize;
}

// Square matrix properties
// M: Matrix type itself
pub trait SqMatrixTrait: MatrixTrait {
    fn identity() -> Self;
    #[must_use]
    fn inverse(&self) -> Self;
}

pub trait ToDMatrix {
    /// Map-units conversion, defined for every scalar.
    fn to_dm(&self) -> na::DMatrix<f64>;

    fn to_dv(&self) -> na::DVector<f64> {
        self.to_dm().column(0).into()
    }
}

pub trait FromDMatrix: Sized {
    fn from_dm(dmatrix: na::DMatrix<f64>) -> Self;
    fn from_dv(vector: na::DVector<f64>) -> Self;
}

/// Composition trait defines the interactions on a Lie Group over itself,
/// e.g. Manifold = Manifold $/cdot$ Manifold, and the group action w.r.t. a point.
/// e.g. Point = Manifold * Point
pub trait CompositionTrait<T: LieTrait>: Sized {
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T>;
    fn comp_assign(self_: &mut ManifoldW<T>, rhs: ManifoldW<T>);
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T>;
    fn comp_pt_assign(self_: &mut PointW<T>, rhs: ManifoldW<T>);
}

pub trait LieWrapperTrait {
    type LieType: LieTrait;
}

/// The family of a Lie group over every supported scalar: `<SE3 as
/// LieFamily>::Of<f64>` is the production type, `Of<Dual>` the differentiable
/// one.
///
/// This is the GAT encoding of a type constructor. `LieTrait` describes one
/// instantiation, `LieFamily` the whole set, so generic code can be written
/// once and instantiated at any scalar.
pub trait LieFamily {
    type Of<S: LieScalar>: LieTrait;

    /// Rebuild a manifold with every entry reinterpreted by `f`. This is the
    /// only operation that needs the concrete matrix type, so it is the only
    /// one each family implements; everything else derives from it.
    fn map_manifold_scalar<S1: LieScalar, S2: LieScalar, F: Fn(S1) -> S2>(
        x: ManifoldW<Self::Of<S1>>,
        f: F,
    ) -> ManifoldW<Self::Of<S2>>;

    /// Same for a tangent vector.
    fn map_tangent_scalar<S1: LieScalar, S2: LieScalar, F: Fn(S1) -> S2>(
        x: TangentW<Self::Of<S1>>,
        f: F,
    ) -> TangentW<Self::Of<S2>>;

    /// Same for a point.
    fn map_point_scalar<S1: LieScalar, S2: LieScalar, F: Fn(S1) -> S2>(
        x: PointW<Self::Of<S1>>,
        f: F,
    ) -> PointW<Self::Of<S2>>;

    /// Tangent seed: component `k` is the dual with derivative one, the rest
    /// are constants.
    fn seed_tangent(k: usize) -> TangentW<Self::Of<Dual>>;

    /// Additive point seed: component `k` is the dual with derivative one,
    /// padding entries stay zero.
    fn seed_point(k: usize) -> PointW<Self::Of<Dual>>;

    /// The f64 -> any-scalar direction: lift real values to constants.
    fn lift<S: LieScalar>(x: ManifoldW<Self::Of<f64>>) -> ManifoldW<Self::Of<S>> {
        Self::map_manifold_scalar(x, S::from_f64)
    }

    /// The Dual -> f64 direction: keep the real part.
    fn real(x: ManifoldW<Self::Of<Dual>>) -> ManifoldW<Self::Of<f64>> {
        Self::map_manifold_scalar(x, |d: Dual| d.re)
    }

    /// The Dual -> f64 direction for tangents: keep the derivative lane.
    fn eps(x: TangentW<Self::Of<Dual>>) -> TangentW<Self::Of<f64>> {
        Self::map_tangent_scalar(x, |d: Dual| d.eps)
    }
}

/// The optimizable data of a vertex, lifted and perturbed over any scalar.
///
/// This deliberately excludes vertex *storage* (e.g. camera intrinsics):
/// storage is f64 metadata, borrowed as-is by the residual and never lifted.
pub trait VertexDataFamily {
    type Of<S: LieScalar>: Copy;
    const OPTIM_SIZE: usize;

    fn lift<S: LieScalar>(x: Self::Of<f64>) -> Self::Of<S>;

    /// Right-perturb component `k` with a seeded dual.
    fn perturb(k: usize, x: &mut Self::Of<Dual>);
}

/// `L` appears only inside `L::Of<f64>` in a blanket impl, which E0207
/// rejects, so instantiate the two data shapes per family.
macro_rules! impl_vertex_data_family {
    ($family:ty) => {
        impl VertexDataFamily for ManifoldW<<$family as LieFamily>::Of<f64>> {
            type Of<S: LieScalar> = ManifoldW<<$family as LieFamily>::Of<S>>;
            const OPTIM_SIZE: usize = <$family as LieFamily>::Of::<f64>::OSIZE;

            fn lift<S: LieScalar>(x: Self::Of<f64>) -> Self::Of<S> {
                <$family as LieFamily>::lift(x)
            }

            fn perturb(k: usize, x: &mut Self::Of<Dual>) {
                *x = *x * <$family as LieFamily>::seed_tangent(k).eexp();
            }
        }

        impl VertexDataFamily for PointW<<$family as LieFamily>::Of<f64>> {
            type Of<S: LieScalar> = PointW<<$family as LieFamily>::Of<S>>;
            const OPTIM_SIZE: usize = <$family as LieFamily>::Of::<f64>::PTOSIZE;

            fn lift<S: LieScalar>(x: PointW<<$family as LieFamily>::Of<f64>>) -> Self::Of<S> {
                <$family as LieFamily>::map_point_scalar(x, S::from_f64)
            }

            fn perturb(k: usize, x: &mut Self::Of<Dual>) {
                *x = *x + <$family as LieFamily>::seed_point(k);
            }
        }
    };
}

impl_vertex_data_family!(crate::lie_types::se3::SE3);
impl_vertex_data_family!(crate::lie_types::se2::SE2);
impl_vertex_data_family!(crate::lie_types::so3::SO3);

/// Copy a fixed-size SVector over any scalar into a dynamic vector.
pub fn to_dvector_s<S: LieScalar, const N: usize>(v: &na::SVector<S, N>) -> na::DVector<S> {
    na::DVector::from_iterator(N, v.iter().copied())
}

pub mod lie_part {
    #[derive(Default, Clone, Copy)]
    pub struct ACTJACOBIANMANIFOLD;

    #[derive(Default, Clone, Copy)]
    pub struct ACTJACOBIANPOINT;

    #[derive(Default, Clone, Copy)]
    pub struct ALGEBRA;

    #[derive(Default, Clone, Copy)]
    pub struct JACOBIAN;

    #[derive(Default, Clone, Copy)]
    pub struct MANIFOLD;

    #[derive(Default, Clone, Copy)]
    pub struct POINT;

    #[derive(Default, Clone, Copy)]
    pub struct TANGENT;

    #[derive(Default, Clone, Copy)]
    pub struct ACTJACOBIANCAM;

    #[derive(Default, Clone, Copy)]
    pub struct ACTJACOBIANCAMPOINT;

    #[derive(Default, Clone, Copy)]
    pub struct INFO;
}

#[repr(transparent)]
#[derive(Default, PartialEq, Eq, Clone, Copy)]
pub struct Wrapper<T, LieGroup, LiePart> {
    pub inner: T,
    _pd1: PhantomData<(LieGroup, LiePart)>,
}

impl<T, LieGroup, LiePart> fmt::Debug for Wrapper<T, LieGroup, LiePart>
where
    T: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Wrapper")
            .field("inner", &self.inner)
            // .field("LiePart", &LieWrapComponent::name(LiePart))
            .finish()
    }
}

impl<T, LieGroup, LiePart> Wrapper<T, LieGroup, LiePart> {
    pub const fn new(inner: T) -> Self {
        Self {
            inner,
            _pd1: PhantomData,
        }
    }
    pub fn into_inner(self) -> T {
        self.inner
    }

    pub const fn as_inner(&self) -> &T {
        &self.inner
    }
}

// The scalar defaults to f64, so `ManifoldW<SE3>` is the production type and
// `ManifoldW<SE3, DualScalar<6>>` is the differentiable one.
pub type ActJacobianManifoldW<T> =
    Wrapper<<T as LieTrait>::ActJacobianManifoldT, T, lie_part::ACTJACOBIANMANIFOLD>;
pub type ActJacobianPointW<T> =
    Wrapper<<T as LieTrait>::ActJacobianPointT, T, lie_part::ACTJACOBIANPOINT>;

pub type AlgebraW<T> = Wrapper<<T as LieTrait>::AlgebraT, T, lie_part::ALGEBRA>;
pub type JacobianW<T> = Wrapper<<T as LieTrait>::JacobianT, T, lie_part::JACOBIAN>;
pub type ManifoldW<T> = Wrapper<<T as LieTrait>::ManifoldT, T, lie_part::MANIFOLD>;
pub type PointW<T> = Wrapper<<T as LieTrait>::PointT, T, lie_part::POINT>;
pub type TangentW<T> = Wrapper<<T as LieTrait>::TangentT, T, lie_part::TANGENT>;

impl<LieGroup: LieTrait, T, LiePart> From<T> for Wrapper<T, LieGroup, LiePart> {
    fn from(value: T) -> Self {
        Self {
            inner: value,
            _pd1: PhantomData,
        }
    }
}

impl<T, LieGroup, LiePart> MatrixTrait for Wrapper<T, LieGroup, LiePart>
where
    T: MatrixTrait,
{
    fn zeros() -> Self {
        Self::new(T::zeros())
    }
    fn nrows() -> usize {
        T::nrows()
    }
    fn ncols() -> usize {
        T::ncols()
    }
}

impl<T, LieGroup, LiePart> SqMatrixTrait for Wrapper<T, LieGroup, LiePart>
where
    T: SqMatrixTrait,
{
    fn identity() -> Self {
        Self::new(T::identity())
    }
    fn inverse(&self) -> Self {
        Self::new(self.as_inner().inverse())
    }
}

impl<T, LieGroup, LiePart> ToDMatrix for Wrapper<T, LieGroup, LiePart>
where
    T: ToDMatrix,
{
    fn to_dm(&self) -> na::DMatrix<f64> {
        self.inner.to_dm()
    }
}

// Force wrapper into another wrapper where the underlying type is the same.
// For instance, a point3d (manifold se3) <-> point3d (manifoldSO3).
pub trait ForceInto<T>: Sized {
    fn finto(self) -> T;
}

impl<M1: LieTrait, M2: LieTrait, T, LiePart1, LiePart2> ForceInto<Wrapper<T, M1, LiePart1>>
    for Wrapper<T, M2, LiePart2>
{
    fn finto(self) -> Wrapper<T, M1, LiePart1> {
        self.inner.into()
    }
}

impl<M1: LieTrait, M2: LieTrait, T, LiePart1, LiePart2> ForceInto<Wrapper<T, M1, LiePart1>>
    for &Wrapper<T, M2, LiePart2>
where
    T: Copy,
{
    fn finto(self) -> Wrapper<T, M1, LiePart1> {
        Wrapper::new(self.inner)
    }
}

//The underlying type is shared (by reference).
pub trait ForceIntoRef<'a, T>: Sized {
    fn finto(self) -> &'a T;
}

impl<'a, M1: LieTrait, M2: LieTrait, T, LiePart1, LiePart2>
    ForceIntoRef<'a, Wrapper<T, M1, LiePart1>> for &'a Wrapper<T, M2, LiePart2>
{
    fn finto(self) -> &'a Wrapper<T, M1, LiePart1> {
        #[allow(clippy::ref_as_ptr)]
        // Both Wrappers are of different type, but they are a transparent repr
        // of the same underlying type, so the conversion, despite using unsafe,
        // is ok.
        unsafe {
            &*(self as *const Wrapper<T, M2, LiePart2>).cast::<Wrapper<T, M1, LiePart1>>()
        }
    }
}

pub trait LieTypeTrait:
    Copy + fmt::Debug + fmt::Display + 'static + Send + Sync + MatrixTrait + ToDMatrix
{
}

impl<T> LieTypeTrait for T where
    T: Copy + fmt::Debug + fmt::Display + 'static + Send + Sync + MatrixTrait + ToDMatrix
{
}

// LieTrait defines the fundamental types of a LieGroup.
// Types are meant to be defined as the unerlying types,
// but they will be handled as wrappers using LieTrait properties.
#[allow(clippy::type_repetition_in_bounds)]
pub trait LieTrait: Sized + Copy + Clone + 'static + Send + Sync
where
    //
    // Common traits for Underlying types
    //
    Self::ActJacobianManifoldT: LieTypeTrait + FromDMatrix,
    Self::ActJacobianPointT: LieTypeTrait + FromDMatrix,
    Self::AlgebraT: LieTypeTrait,
    Self::JacobianT: LieTypeTrait + FromDMatrix,
    Self::ManifoldT: LieTypeTrait,
    Self::PointT: LieTypeTrait,
    Self::TangentT: LieTypeTrait,
    //
    // Operations
    //
    Self::ActJacobianManifoldT: std::ops::Neg<Output = Self::ActJacobianManifoldT>,
    Self::ActJacobianPointT: std::ops::Neg<Output = Self::ActJacobianPointT>,
    Self::AlgebraT: Copy,
    Self::JacobianT: std::ops::Neg<Output = Self::JacobianT>
        + std::ops::Mul<Self::JacobianT, Output = Self::JacobianT>,
    Self::ManifoldT: Copy + std::ops::MulAssign<Self::ManifoldT>,
    Self::PointT: Copy
        + std::ops::Add<Self::PointT, Output = Self::PointT>
        + std::ops::Sub<Self::PointT, Output = Self::PointT>,
    Self::TangentT: std::ops::Neg<Output = Self::TangentT>,
    //
    // Waranteed to be square
    //
    Self::ActJacobianPointT: SqMatrixTrait,
    Self::AlgebraT: SqMatrixTrait,
    Self::JacobianT: SqMatrixTrait,
    Self::ManifoldT: SqMatrixTrait,
{
    type ActJacobianManifoldT;
    type ActJacobianPointT;
    type AlgebraT;
    type JacobianT;
    type ManifoldT;
    type PointT;
    type TangentT;

    type CompositionT: CompositionTrait<Self>;

    const EPS: f64 = 1e-8;

    const OSIZE: usize; // Optimization parameters
    const USIZE: usize; // Underlying representation size

    // In some cases PTSIZE == PTOSIZE + 1. With the trailing 1 padding.
    const PTSIZE: usize; //Size of a point
    const PTOSIZE: usize; // Optimizable size of the parameters of point

    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self>;
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self>;
    fn vee(a: &AlgebraW<Self>) -> TangentW<Self>;
    fn hat(a: &TangentW<Self>) -> AlgebraW<Self>;
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self>;
    fn right_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian(&-*a)
    }

    fn point_jacobian_wrt_manifold(
        a: &ManifoldW<Self>,
        pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self>;

    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self>;

    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self>;

    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self>;

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self>;

    fn delta_update_impl(self_: &ManifoldW<Self>, a: TangentW<Self>) -> ManifoldW<Self> {
        Self::CompositionT::comp(*self_, a.eexp())
    }
}

// ------------------------- Free functions API.
//
// This is the core component of the user API. Functions are implemented as
// a core type of LieTrait, but the API is meant to be used on the associated
// functions of the Wrapper types.
//
impl<LieType: LieTrait> ManifoldW<LieType> {
    pub fn log(&self) -> AlgebraW<LieType> {
        LieType::log(self)
    }

    pub fn llog(&self) -> TangentW<LieType> {
        LieType::vee(&LieType::log(self))
    }

    pub fn adjoint(&self) -> JacobianW<LieType> {
        LieType::adjoint(self)
    }

    // Oboxplus
    pub fn delta_update(&mut self, d: TangentW<LieType>) {
        *self = LieType::delta_update_impl(self, d);
    }
    pub fn point_jacobian_wrt_manifold(
        &self,
        pt: &PointW<LieType>,
    ) -> ActJacobianManifoldW<LieType> {
        LieType::point_jacobian_wrt_manifold(self, pt)
    }

    pub fn point_jacobian_wrt_point(&self) -> ActJacobianPointW<LieType> {
        LieType::point_jacobian_wrt_point(self)
    }
}

impl<LieType: LieTrait> AlgebraW<LieType> {
    pub fn exp(&self) -> ManifoldW<LieType> {
        LieType::exp(self)
    }

    pub fn vee(&self) -> TangentW<LieType> {
        LieType::vee(self)
    }
}

impl<LieType: LieTrait> TangentW<LieType> {
    pub fn eexp(&self) -> ManifoldW<LieType> {
        LieType::exp(&self.hat())
    }

    pub fn hat(&self) -> AlgebraW<LieType> {
        LieType::hat(self)
    }

    pub fn left_jacobian(&self) -> JacobianW<LieType> {
        LieType::left_jacobian(self)
    }

    pub fn right_jacobian(&self) -> JacobianW<LieType> {
        LieType::right_jacobian(self)
    }

    pub fn left_jacobian_inv(&self) -> JacobianW<LieType> {
        LieType::left_jacobian_inv(self)
    }

    pub fn right_jacobian_inv(&self) -> JacobianW<LieType> {
        LieType::right_jacobian_inv(self)
    }
}
