#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use core::fmt;
use std::convert::From;
use std::marker::PhantomData;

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
    fn norm(&self) -> f64;
}

// Square matrix properties
// M: Matrix type itself
pub trait SqMatrixTrait: MatrixTrait {
    fn identity() -> Self;
    #[must_use]
    fn inverse(&self) -> Self;
}

/// Borrowed dynamic `f64` view with arbitrary (runtime) strides, so dual
/// buffers can be viewed zero-copy through their real parts.
pub type DMatrixViewF64Dyn<'a> = na::DMatrixView<'a, f64, na::Dyn, na::Dyn>;

pub trait ToDMatrix {
    /// Map-units conversion, defined for every scalar.
    fn to_dm(&self) -> na::DMatrix<f64>;

    /// Borrowed `f64` view over the underlying scalar buffer: contiguous for
    /// `f64`, strided over the real parts for `Dual`.
    fn to_dmv(&self) -> DMatrixViewF64Dyn<'_>;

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

pub trait CompositionProductEuclideanExtra<T: LieTrait> {
    fn get_rotation(rhs: ManifoldW<T>) -> ActJacobianPointW<T>;
    fn get_translation(rhs: ManifoldW<T>) -> PointW<T>;
}

pub struct CompositionProductEuclidean;
pub struct CompositionAdditive;
pub struct CompositionProductRotation;
pub struct CompositionQuaternion;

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

impl<T> VertexDataFamily for ManifoldW<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    type Of<S: LieScalar> = ManifoldW<T::Of<S>>;
    const OPTIM_SIZE: usize = T::OSIZE;

    fn lift<S: LieScalar>(x: ManifoldW<T>) -> ManifoldOf<T, S> {
        x.map_scalar(S::from_f64)
    }

    fn perturb(k: usize, x: &mut ManifoldOf<T, Dual>) {
        *x = *x * seed_tangent::<T>(k).eexp();
    }
}

impl<T> VertexDataFamily for PointW<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    type Of<S: LieScalar> = PointW<T::Of<S>>;
    const OPTIM_SIZE: usize = T::PTOSIZE;

    fn lift<S: LieScalar>(x: PointW<T>) -> PointOf<T, S> {
        x.map_scalar(S::from_f64)
    }

    fn perturb(k: usize, x: &mut PointOf<T, Dual>) {
        *x = *x + seed_point::<T>(k);
    }
}

/// Copy a fixed-size vector into a dynamic vector.
pub trait ToDVector<S> {
    fn to_dvector_s(&self) -> na::DVector<S>;
}

/// Marks the dual instantiation of a Lie group as an autodiff edge marker.
///
/// `SE3<Dual>`, `SE2<Dual>` and `SO3<Dual>` are zero-sized types that already
/// encode the scalar, so they can serve directly as `BaseEdge`'s marker. Other
/// dual-specific residual formulas can define their own marker implementing
/// this trait.
pub trait AutodiffMarker: Copy + Send + Sync + 'static {}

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

pub type ScalarOf<T> = <T as LieTrait>::Scalar;
pub type ManifoldOf<T, S> = ManifoldW<<T as LieTrait>::Of<S>>;
pub type TangentOf<T, S> = TangentW<<T as LieTrait>::Of<S>>;
pub type PointOf<T, S> = PointW<<T as LieTrait>::Of<S>>;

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
    fn norm(&self) -> f64 {
        self.inner.norm()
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

/// Common non-math bounds shared by Lie-group storage and wrapper types.
pub trait LieTypeTrait: Copy + fmt::Debug + fmt::Display + 'static + Send + Sync {}

impl<T> LieTypeTrait for T where T: Copy + fmt::Debug + fmt::Display + 'static + Send + Sync {}

/// Fixed-size matrix storage whose scalar can be changed without changing shape.
///
/// One blanket implementation covers every nalgebra `OMatrixf` (including
/// `OVectorf`, which is a single-column `OMatrixf`), so all scalar-lifting,
/// seeding, and vector extraction is shared across Lie groups.
pub trait ScalarMatrix: LieTypeTrait + MatrixTrait + ToDMatrix + FromDMatrix {
    type Scalar: LieScalar;
    /// Canonical `f64` storage of the same shape. Routing lifted types through
    /// `Shape` avoids nested GAT projections (`With<S1>::With<S2>`).
    type Shape: ScalarMatrix<Scalar = f64, Shape = Self::Shape>;
    type With<S2: LieScalar>: ScalarMatrix<Scalar = S2, Shape = Self::Shape>
        + core::ops::Add<Output = Self::With<S2>>
        + core::ops::Sub<Output = Self::With<S2>>
        + core::ops::Neg<Output = Self::With<S2>>;

    fn map_scalar<S2: LieScalar, F: Fn(Self::Scalar) -> S2>(
        &self,
        f: F,
    ) -> <Self::Shape as ScalarMatrix>::With<S2>;
    fn as_scalar_slice(&self) -> &[Self::Scalar];

    /// Column-major linear index `k` gets derivative one; all other entries have
    /// zero derivative. Since `k` only ranges over the optimizable prefix, any
    /// trailing homogeneous padding stays untouched when added to a lifted point.
    fn seed_dual(k: usize) -> <Self::Shape as ScalarMatrix>::With<Dual>;
}

/// Square [`ScalarMatrix`] storage, lifted with square-matrix operations intact.
pub trait SqScalarMatrix: ScalarMatrix {
    type SqShape: SqScalarMatrix<Scalar = f64, SqShape = Self::SqShape>;
    type SqWith<S2: LieScalar>: SqScalarMatrix<Scalar = S2, SqShape = Self::SqShape>
        + SqMatrixTrait
        + core::ops::Mul<Self::SqWith<S2>, Output = Self::SqWith<S2>>
        + core::ops::MulAssign<Self::SqWith<S2>>;

    fn map_sq_scalar<S2: LieScalar, F: Fn(Self::Scalar) -> S2>(
        &self,
        f: F,
    ) -> <Self::SqShape as SqScalarMatrix>::SqWith<S2>;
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
    Self::ActJacobianManifoldT: ScalarMatrix<Scalar = Self::Scalar>,
    Self::ActJacobianPointT: SqScalarMatrix<Scalar = Self::Scalar>,
    Self::AlgebraT: SqScalarMatrix<Scalar = Self::Scalar>,
    Self::JacobianT: SqScalarMatrix<Scalar = Self::Scalar>,
    Self::ManifoldT: SqScalarMatrix<Scalar = Self::Scalar>,
    Self::PointT: ScalarMatrix<Scalar = Self::Scalar>,
    Self::TangentT: ScalarMatrix<Scalar = Self::Scalar>,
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
    /// Scalar of this group's storage.
    type Scalar: LieScalar;

    /// The same group over any scalar: `<SE3 as LieTrait>::Of<Dual>` is
    /// `SE3<Dual>`, the differentiable instantiation of the production type.
    /// Its storage is the scalar-lifted version of `Self`'s storage.
    type Of<S: LieScalar>: LieTrait<
        Scalar = S,
        ActJacobianManifoldT =
            <<Self::ActJacobianManifoldT as ScalarMatrix>::Shape as ScalarMatrix>::With<S>,
        ActJacobianPointT =
            <<Self::ActJacobianPointT as SqScalarMatrix>::SqShape as SqScalarMatrix>::SqWith<S>,
        AlgebraT = <<Self::AlgebraT as SqScalarMatrix>::SqShape as SqScalarMatrix>::SqWith<S>,
        JacobianT = <<Self::JacobianT as SqScalarMatrix>::SqShape as SqScalarMatrix>::SqWith<S>,
        ManifoldT = <<Self::ManifoldT as SqScalarMatrix>::SqShape as SqScalarMatrix>::SqWith<S>,
        PointT = <<Self::PointT as ScalarMatrix>::Shape as ScalarMatrix>::With<S>,
        TangentT = <<Self::TangentT as ScalarMatrix>::Shape as ScalarMatrix>::With<S>,
    >;

    type ActJacobianManifoldT;
    type ActJacobianPointT;
    type AlgebraT;
    type JacobianT;
    type ManifoldT;
    type PointT;
    type TangentT;

    type CompositionT: CompositionTrait<Self>;

    const EPS: f64 = 1e-8;

    /// Optimization/tangent dimension (degrees of freedom), e.g. SO(3) = 3.
    const OSIZE: usize;
    /// Underlying parameterization size used for parsing/storage, e.g. a unit
    /// quaternion uses 4 parameters but only 3 optimization parameters.
    const USIZE: usize;

    /// Ambient point storage size.
    const PTSIZE: usize;
    /// Optimizable point dimension (may differ from `PTSIZE`, e.g. homogeneous
    /// points carry a trailing padding entry).
    const PTOSIZE: usize;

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
}

/// Tangent seed: component `k` carries derivative one.
#[must_use]
pub fn seed_tangent<T: LieTrait>(k: usize) -> TangentOf<T, Dual> {
    TangentW::new(<T::TangentT as ScalarMatrix>::seed_dual(k))
}

/// Additive point seed: component `k` carries derivative one, padding zero.
#[must_use]
pub fn seed_point<T: LieTrait>(k: usize) -> PointOf<T, Dual> {
    PointW::new(<T::PointT as ScalarMatrix>::seed_dual(k))
}

// ------------------------- Free functions API.
//
// This is the core component of the user API. Functions are implemented as
// a core type of LieTrait, but the API is meant to be used on the associated
// functions of the Wrapper types.
//
impl<LieType: LieTrait> ManifoldW<LieType> {
    #[must_use]
    pub fn map_scalar<S2: LieScalar>(
        &self,
        f: impl Fn(LieType::Scalar) -> S2,
    ) -> ManifoldOf<LieType, S2> {
        ManifoldW::new(self.as_inner().map_sq_scalar(f))
    }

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
        *self = <LieType::CompositionT as CompositionTrait<LieType>>::comp(*self, d.eexp());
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
    #[must_use]
    pub fn map_scalar<S2: LieScalar>(
        self,
        f: impl Fn(LieType::Scalar) -> S2,
    ) -> TangentOf<LieType, S2> {
        TangentW::new(self.into_inner().map_scalar(f))
    }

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

    /// Optimizable tangent coordinates as a dynamic vector.
    #[must_use]
    pub fn to_opt_dvector(&self) -> na::DVector<<LieType::TangentT as ScalarMatrix>::Scalar> {
        let n = LieType::OSIZE;
        na::DVector::from_iterator(n, self.as_inner().as_scalar_slice()[..n].iter().copied())
    }
}

impl<LieType: LieTrait> PointW<LieType> {
    #[must_use]
    pub fn map_scalar<S2: LieScalar>(
        self,
        f: impl Fn(LieType::Scalar) -> S2,
    ) -> PointOf<LieType, S2> {
        PointW::new(self.into_inner().map_scalar(f))
    }

    /// Optimizable point coordinates as a dynamic vector.
    #[must_use]
    pub fn to_opt_dvector(&self) -> na::DVector<<LieType::PointT as ScalarMatrix>::Scalar> {
        let n = LieType::PTOSIZE;
        na::DVector::from_iterator(n, self.as_inner().as_scalar_slice()[..n].iter().copied())
    }
}
