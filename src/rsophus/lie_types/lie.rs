#![allow(non_snake_case)]
#![allow(unused_variables)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use core::fmt;
use std::convert::From;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::lie::matrixsqroot;
use crate::rsophus::na::types::OMatrixf;

// Prelude: Matrix properties that we will need boilerplate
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
    #[must_use]
    fn sq_root(&self) -> Self;
}

pub trait ToDMatrix {
    fn to_dm(&self) -> na::DMatrix<f64>;
    fn to_dmv(&self) -> na::DMatrixView<'_, f64>;
    fn to_dv(&self) -> na::DVector<f64> {
        self.to_dm().column(0).into()
    }
}

pub trait FromDMatrix: Sized {
    fn from_dm(dmatrix: na::DMatrix<f64>) -> Self;
    fn from_dv(vector: na::DVector<f64>) -> Self;
}

/// Composition trait defines the interactions on a Lie Group over itself,
/// e.g. Maniold = Manifold $/cdot$ Manifold, and the group action w.r.t. a point.int
/// e.g. Point = Manifold * Point
pub trait CompositionTrait<T: LieTrait>: Sized {
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T>;
    fn comp_assign(rhs: ManifoldW<T>) -> ManifoldW<T> {
        unimplemented!("This functionality is still not needed");
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T>;
}

pub trait LieWrapperTrait {
    type LieType: LieTrait;
}

impl<const N: usize, const M: usize> ToDMatrix for OMatrixf<f64, N, M> {
    fn to_dm(&self) -> na::DMatrix<f64> {
        na::DMatrix::<f64>::from_iterator(N, M, self.iter().copied())
    }

    fn to_dmv(&self) -> na::DMatrixView<'_, f64> {
        self.as_view()
    }
}

/// Blanket implementation for any square na\:\:\SMatrix.
impl<T: na::ComplexField + Copy, const M: usize> SqMatrixTrait for OMatrixf<T, M, M> {
    fn identity() -> Self {
        Self::identity()
    }
    fn inverse(&self) -> Self {
        self.try_inverse().unwrap()
    }
    fn sq_root(&self) -> Self {
        matrixsqroot(self)
    }
}

/// Blanket implementation for any na\:\:\SMatrix.
impl<T: na::ComplexField, const M: usize, const N: usize> MatrixTrait for OMatrixf<T, M, N> {
    fn zeros() -> Self {
        Self::zeros()
    }
    fn nrows() -> usize {
        M
    }
    fn ncols() -> usize {
        N
    }
}

pub mod LiePart {
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct ACTJACOBIANMANIFOLD;
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct ACTJACOBIANPOINT;
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct ALGEBRA;
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct JACOBIAN;
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct MANIFOLD;
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct POINT;
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct TANGENT;
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct ACTJACOBIANCAM;
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct ACTJACOBIANCAMPOINT;
    #[derive(Default, PartialEq, Eq, Clone, Copy)]
    pub struct INFO;
}

#[repr(transparent)]
#[derive(Default, PartialEq, Eq, Clone, Copy)]
pub struct Wrapper<T, M, LiePart> {
    pub inner: T,
    _pd1: PhantomData<(M, LiePart)>,
}

impl<T, M, LiePart> fmt::Debug for Wrapper<T, M, LiePart>
where
    T: Send + Sync + fmt::Debug,
    LiePart: Clone,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Wrapper")
            .field("inner", &self.inner)
            // .field("LiePart", &LieWrapComponent::name(LiePart))
            .finish()
    }
}

impl<T: Send + Sync, M, LiePart> Wrapper<T, M, LiePart> {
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

pub type ActJacobianManifoldW<T> =
    Wrapper<<T as LieTrait>::ActJacobianManifoldT, T, LiePart::ACTJACOBIANMANIFOLD>;
pub type ActJacobianPointW<T> =
    Wrapper<<T as LieTrait>::ActJacobianPointT, T, LiePart::ACTJACOBIANPOINT>;

pub type AlgebraW<T> = Wrapper<<T as LieTrait>::AlgebraT, T, LiePart::ALGEBRA>;
pub type JacobianW<T> = Wrapper<<T as LieTrait>::JacobianT, T, LiePart::JACOBIAN>;
pub type ManifoldW<T> = Wrapper<<T as LieTrait>::ManifoldT, T, LiePart::MANIFOLD>;
pub type PointW<T> = Wrapper<<T as LieTrait>::PointT, T, LiePart::POINT>;
pub type TangentW<T> = Wrapper<<T as LieTrait>::TangentT, T, LiePart::TANGENT>;

impl<M: LieTrait, T, LiePart> From<T> for Wrapper<T, M, LiePart> {
    fn from(value: T) -> Self {
        Self {
            inner: value,
            _pd1: PhantomData,
        }
    }
}

impl<T, M, LiePart> MatrixTrait for Wrapper<T, M, LiePart>
where
    T: Send + Sync + MatrixTrait,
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

impl<T, M, LiePart> SqMatrixTrait for Wrapper<T, M, LiePart>
where
    T: Send + Sync + SqMatrixTrait,
{
    fn identity() -> Self {
        Self::new(T::identity())
    }
    fn inverse(&self) -> Self {
        Self::new(self.as_inner().inverse())
    }
    fn sq_root(&self) -> Self {
        Self::new(self.as_inner().sq_root())
    }
}

impl<T, M, LiePart> ToDMatrix for Wrapper<T, M, LiePart>
where
    T: ToDMatrix,
{
    fn to_dm(&self) -> na::DMatrix<f64> {
        self.inner.to_dm()
    }
    fn to_dmv(&self) -> na::DMatrixView<'_, f64> {
        self.inner.to_dmv()
    }
}

impl<M, LiePart, const MZ: usize, const NZ: usize> FromDMatrix
    for Wrapper<OMatrixf<f64, MZ, NZ>, M, LiePart>
where
    M: LieTrait,
{
    fn from_dm(dmatrix: na::DMatrix<f64>) -> Self {
        let m = OMatrixf::<f64, MZ, NZ>::from_column_slice(dmatrix.as_slice());
        m.into()
    }
    fn from_dv(vector: na::DVector<f64>) -> Self {
        let expected_len = MZ * NZ;
        let input_len = vector.len();
        assert!(input_len == expected_len);
        OMatrixf::<f64, MZ, NZ>::from_column_slice(vector.as_slice()).into()
    }
}

// Force wrapper into another wrapper where the underlying type is shared.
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
    T: Copy + Send + Sync,
{
    fn finto(self) -> Wrapper<T, M1, LiePart1> {
        Wrapper::new(self.inner)
    }
}

// Force wrapper into another wrapper where the underlying type is shared (by reference).
pub trait ForceIntoRef<'a, T>: Sized {
    fn finto(self) -> &'a T;
}

impl<'a, M1: LieTrait, M2: LieTrait, T, LiePart1, LiePart2>
    ForceIntoRef<'a, Wrapper<T, M1, LiePart1>> for &'a Wrapper<T, M2, LiePart2>
{
    fn finto(self) -> &'a Wrapper<T, M1, LiePart1> {
        unsafe { &*(self as *const Wrapper<T, M2, LiePart2> as *const Wrapper<T, M1, LiePart1>) }
    }
}

// LieTrait defines the fundamental types of a LieGroup.
// Types are meant to be defined as the unerlying types,
// but they will be handled as wrappers using LieTrait properties.
#[allow(clippy::type_repetition_in_bounds)]
pub trait LieTrait: Sized + Copy + Clone + 'static + Send + Sync
where
    Self::ActJacobianManifoldT:
        Copy + MatrixTrait + fmt::Display + 'static + ToDMatrix + std::fmt::Debug,
    Self::ActJacobianPointT:
        Copy + SqMatrixTrait + fmt::Display + 'static + ToDMatrix + std::fmt::Debug,
    Self::AlgebraT: Copy + SqMatrixTrait + fmt::Display + 'static + ToDMatrix + std::fmt::Debug,
    Self::JacobianT: Copy + SqMatrixTrait + fmt::Display + 'static + ToDMatrix + std::fmt::Debug,
    Self::ManifoldT: Copy + SqMatrixTrait + fmt::Display + 'static + ToDMatrix + std::fmt::Debug,
    Self::PointT:
        Copy + MatrixTrait + ToDMatrix + fmt::Display + 'static + ToDMatrix + std::fmt::Debug,
    Self::TangentT: Copy + MatrixTrait + fmt::Display + 'static + ToDMatrix + std::fmt::Debug,
    //
    // Operations
    //
    Self::ActJacobianManifoldT: std::ops::Neg<Output = Self::ActJacobianManifoldT>,
    Self::ActJacobianPointT: std::ops::Neg<Output = Self::ActJacobianPointT>,
    Self::AlgebraT: Copy,
    Self::JacobianT: std::ops::Neg<Output = Self::JacobianT>
        + std::ops::Mul<Self::JacobianT, Output = Self::JacobianT>,
    Self::ManifoldT: Copy,
    Self::PointT: Copy
        + std::ops::Add<Self::PointT, Output = Self::PointT>
        + std::ops::Sub<Self::PointT, Output = Self::PointT>,
    Self::TangentT: std::ops::Neg<Output = Self::TangentT>,
    //
    // Send sync
    //
    Self::ActJacobianManifoldT: Send + Sync,
    Self::ActJacobianPointT: Send + Sync,
    Self::AlgebraT: Send + Sync,
    Self::JacobianT: Send + Sync,
    Self::ManifoldT: Send + Sync,
    Self::PointT: Send + Sync,
    Self::TangentT: Send + Sync,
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
    const PTSIZE: usize; //Size of a point
    const PTOSIZE: usize; // Optimizable parameters of point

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

    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian(a).inverse()
    }

    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::right_jacobian(a).inverse()
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self>;

    fn new_m(a: Self::ManifoldT) -> ManifoldW<Self> {
        ManifoldW::<Self>::new(a)
    }

    fn new_t(a: Self::TangentT) -> TangentW<Self> {
        TangentW::<Self>::new(a)
    }

    fn delta_update_impl(self_: &ManifoldW<Self>, a: TangentW<Self>) -> ManifoldW<Self> {
        Self::CompositionT::comp(self_.clone(), a.Exp())
    }
}

// impl<const M: usize> FromTraitT for OMatrixf<f64, M, M> {}

// Because I dont want to use the trait functions of the Lie Group to
// convert, I am implementing methods for the wrappers to call them.
// instead of LieGroup::log(manifold_wrapper) i want to be able to
// call manifold_wrapper.log()
//
// The Exp and Log conversions are implemented as log().vee() and hat().exp()
// there is no intended direct conversion.
//
// ManifoldU -> Underlying type of Manifold
// TangentU -> Underlying type of Tangent.
// AlgebraU -> Underlying type of Algebra.

impl<LieType: LieTrait> ManifoldW<LieType> {
    pub fn log(&self) -> AlgebraW<LieType> {
        LieType::log(self)
    }

    pub fn Log(&self) -> TangentW<LieType> {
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

// ------------------------- Free functions API.
//
// This is the core component of the user API. Functions are implemented as
// a core type of LieTrait, but the API is meant to be used on the associated
// functions of the Wrapper types.
//
impl<LieType: LieTrait> AlgebraW<LieType> {
    pub fn exp(&self) -> ManifoldW<LieType> {
        LieType::exp(self)
    }

    pub fn vee(&self) -> TangentW<LieType> {
        LieType::vee(self)
    }
}

impl<LieType: LieTrait> TangentW<LieType> {
    pub fn Exp(&self) -> ManifoldW<LieType> {
        LieType::exp(&self.hat())
    }

    pub fn hat(&self) -> AlgebraW<LieType> {
        LieType::hat(self)
    }

    pub fn left_jacobian(&self) -> JacobianW<LieType> {
        LieType::left_jacobian(self)
    }

    pub fn right_jacobian(&self) -> JacobianW<LieType> {
        LieType::left_jacobian(&Self::new(-self.inner))
    }

    pub fn left_jacobian_inv(&self) -> JacobianW<LieType> {
        LieType::left_jacobian(self).inverse()
    }

    pub fn right_jacobian_inv(&self) -> JacobianW<LieType> {
        LieType::right_jacobian(self).inverse()
    }
}
