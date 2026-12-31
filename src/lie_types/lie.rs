#![allow(clippy::type_repetition_in_bounds)]

use core::fmt;
use std::marker::PhantomData;

use nalgebra as na;

use crate::lie_types::composition::CompositionTrait;
use crate::lie_types::matrix::{
    FromDMatrix, RealNorm, ScalarMatrix, SqMatrixTrait, SqScalarMatrix,
};
use crate::lie_types::scalar::{Dual, DualN};
pub use crate::lie_types::scalar::{F64View, LIE_EPS_F64, LieScalar, RealLift, RealPart};
pub use crate::lie_types::vertex_data::VertexDataFamily;

pub mod lie_part {
    use super::LieTrait;

    /// Maps a Lie-part marker to the corresponding storage type for a group.
    pub trait LiePartMarker {
        type Storage<G: LieTrait>;
    }

    #[derive(Default, Clone, Copy, Debug)]
    pub struct ACTJACOBIANMANIFOLD;
    impl LiePartMarker for ACTJACOBIANMANIFOLD {
        type Storage<G: LieTrait> = G::ActJacobianManifoldT;
    }

    #[derive(Default, Clone, Copy, Debug)]
    pub struct ACTJACOBIANPOINT;
    impl LiePartMarker for ACTJACOBIANPOINT {
        type Storage<G: LieTrait> = G::ActJacobianPointT;
    }

    #[derive(Default, Clone, Copy, Debug)]
    pub struct ALGEBRA;
    impl LiePartMarker for ALGEBRA {
        type Storage<G: LieTrait> = G::AlgebraT;
    }

    #[derive(Default, Clone, Copy, Debug)]
    pub struct JACOBIAN;
    impl LiePartMarker for JACOBIAN {
        type Storage<G: LieTrait> = G::JacobianT;
    }

    #[derive(Default, Clone, Copy, Debug)]
    pub struct MANIFOLD;
    impl LiePartMarker for MANIFOLD {
        type Storage<G: LieTrait> = G::ManifoldT;
    }

    #[derive(Default, Clone, Copy, Debug)]
    pub struct POINT;
    impl LiePartMarker for POINT {
        type Storage<G: LieTrait> = G::PointT;
    }

    #[derive(Default, Clone, Copy, Debug)]
    pub struct TANGENT;
    impl LiePartMarker for TANGENT {
        type Storage<G: LieTrait> = G::TangentT;
    }
}

#[repr(transparent)]
#[derive(Default, PartialEq, Eq, Clone, Copy)]
pub struct Wrapper<T, LieGroup, LiePart> {
    inner: T,
    _pd1: PhantomData<(LieGroup, LiePart)>,
}

impl<T, LieGroup, LiePart> fmt::Debug for Wrapper<T, LieGroup, LiePart>
where
    T: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Wrapper")
            .field("inner", self.as_inner())
            .field("type", &core::any::type_name::<(LieGroup, LiePart)>())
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

    /// Mutable access to the underlying storage (crate-internal).
    ///
    /// Mutating through this accessor may transiently break Lie-group
    /// invariants (for example rotation orthogonality, homogeneous padding, or
    /// finite entries). Callers must restore a valid state before using group
    /// operations on the wrapper.
    pub(crate) const fn as_inner_mut(&mut self) -> &mut T {
        &mut self.inner
    }
}

// The scalar defaults to f64, so `ManifoldW<SE3>` is the production type and
// `ManifoldW<SE3<Dual>>` is the differentiable one.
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

// Intentionally no blanket `From<T>`: raw matrices must be wrapped explicitly
// via `Wrapper::new` / typed constructors so Lie markers are not acquired unchecked.

pub use crate::lie_types::force_into::{ForceInto, ForceIntoRef};

/// Core Lie-group interface used by wrappers and edges.
///
/// A `LieTrait` implementation defines the group's scalar family (`Of<S>`), storage types,
/// and group operations (`eexp`/`llog`, Jacobians, adjoint, action). Production code uses
/// `f64` instantiations; autodiff uses `Of<Dual>`.
#[allow(clippy::type_repetition_in_bounds)]
pub trait LieTrait: Sized + Copy + Clone
where
    //
    // Common traits for underlying storage types.
    //
    // Storage is scalar-generic for Lie math (`ScalarMatrix` no longer requires
    // f64 view/conversion traits). `FromDMatrix`/`RealNorm` are explicit f64
    // construction/observation boundaries used by vertex/IO/solver-adjacent code;
    // solver/edge extraction uses `ToDMatrix`/`F64View` at its own boundary.
    Self::ActJacobianManifoldT: ScalarMatrix<Scalar = Self::Scalar> + FromDMatrix + RealNorm,
    Self::ActJacobianPointT: SqScalarMatrix<Scalar = Self::Scalar> + FromDMatrix + RealNorm,
    // Algebra storage is representation-specific (matrix algebra or vector algebra).
    Self::AlgebraT: ScalarMatrix<Scalar = Self::Scalar> + FromDMatrix + RealNorm,
    Self::JacobianT: SqScalarMatrix<Scalar = Self::Scalar> + FromDMatrix + RealNorm,
    // Manifold storage is representation-specific (matrix group or vector manifold).
    Self::ManifoldT: ScalarMatrix<Scalar = Self::Scalar> + FromDMatrix + RealNorm,
    Self::PointT: ScalarMatrix<Scalar = Self::Scalar> + FromDMatrix + RealNorm,
    Self::TangentT: ScalarMatrix<Scalar = Self::Scalar> + FromDMatrix + RealNorm,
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
    // Guaranteed to be square
    //
    Self::ActJacobianPointT: SqMatrixTrait,
    Self::JacobianT: SqMatrixTrait,
{
    /// Scalar of this group's storage.
    ///
    /// `RealLift` is required for constant lifting in formulas; `RealPart` is
    /// required for real-part norm/validation at boundaries. Strided f64 memory
    /// views (`F64View`) are NOT required here.
    type Scalar: LieScalar + RealLift + RealPart + 'static;

    /// The same group over any scalar: `<SE3 as LieTrait>::Of<Dual>` is
    /// `SE3<Dual>`, the differentiable instantiation of the production type.
    /// Its storage is the scalar-lifted version of `Self`'s storage.
    ///
    /// `S: RealLift` is required because Lie formulas lift real constants.
    /// `'static` is required by nalgebra's scalar/storage bounds.
    type Of<S: LieScalar + RealLift + RealPart + 'static>: LieTrait<
        Scalar = S,
        ActJacobianManifoldT =
            <<Self::ActJacobianManifoldT as ScalarMatrix>::Shape as ScalarMatrix>::With<S>,
        ActJacobianPointT =
            <<Self::ActJacobianPointT as SqScalarMatrix>::SqShape as SqScalarMatrix>::SqWith<S>,
        AlgebraT = <<Self::AlgebraT as ScalarMatrix>::Shape as ScalarMatrix>::With<S>,
        JacobianT = <<Self::JacobianT as SqScalarMatrix>::SqShape as SqScalarMatrix>::SqWith<S>,
        ManifoldT = <<Self::ManifoldT as ScalarMatrix>::Shape as ScalarMatrix>::With<S>,
        PointT = <<Self::PointT as ScalarMatrix>::Shape as ScalarMatrix>::With<S>,
        TangentT = <<Self::TangentT as ScalarMatrix>::Shape as ScalarMatrix>::With<S>,
    >;

    /// Point action Jacobian wrt manifold: `PTOSIZE x OSIZE`.
    type ActJacobianManifoldT: ScalarMatrix<Scalar = Self::Scalar, Rows = Self::PtODim, Cols = Self::ODim>;
    /// Point action Jacobian wrt point: `PTOSIZE x PTOSIZE`.
    type ActJacobianPointT: ScalarMatrix<Scalar = Self::Scalar, Rows = Self::PtODim, Cols = Self::PtODim>;
    /// Algebra storage (vector `OSIZE x 1` or square matrix); checked by [`Self::SHAPE_CONTRACT`].
    type AlgebraT: ScalarMatrix<Scalar = Self::Scalar>;
    /// Lie Jacobian / adjoint: `OSIZE x OSIZE`.
    type JacobianT: ScalarMatrix<Scalar = Self::Scalar, Rows = Self::ODim, Cols = Self::ODim>;
    /// Manifold storage (vector `OSIZE x 1` or square matrix); checked by [`Self::SHAPE_CONTRACT`].
    type ManifoldT: ScalarMatrix<Scalar = Self::Scalar>;
    /// Point storage: `PTSIZE x 1`.
    type PointT: ScalarMatrix<Scalar = Self::Scalar, Rows = Self::PtDim, Cols = na::Const<1>>;
    /// Optimizable tangent storage: `OSIZE x 1`.
    type TangentT: ScalarMatrix<Scalar = Self::Scalar, Rows = Self::ODim, Cols = na::Const<1>>;

    type CompositionT: CompositionTrait<Self>;

    /// Optimization/tangent dimension marker.
    type ODim: na::DimName;
    /// Underlying parameterization dimension marker.
    type UDim: na::DimName;
    /// Point storage dimension marker.
    type PtDim: na::DimName;
    /// Optimizable point dimension marker.
    type PtODim: na::DimName;

    /// Optimization/tangent dimension (degrees of freedom), e.g. SO(3) = 3.
    const OSIZE: usize = <Self::ODim as na::DimName>::DIM;
    /// Underlying parameterization size used for parsing/storage, e.g. a unit
    /// quaternion uses 4 parameters but only 3 optimization parameters.
    const USIZE: usize = <Self::UDim as na::DimName>::DIM;

    /// Point storage size (matches `PointT` scalar count).
    const PTSIZE: usize = <Self::PtDim as na::DimName>::DIM;
    /// Optimizable point dimension (may differ from `PTSIZE`, e.g. homogeneous
    /// points carry a trailing padding entry).
    const PTOSIZE: usize = <Self::PtODim as na::DimName>::DIM;

    /// Compile-time dimension/storage shape contract.
    ///
    /// Implementations must set this to [`assert_lie_shapes_all::<Self>()`]
    /// (typically `const SHAPE_CONTRACT: () = assert_lie_shapes_all::<Self>();`).
    /// This ties tangent/point/Jacobian/action-Jacobian shapes to
    /// `OSIZE`/`PTSIZE`/`PTOSIZE` and validates manifold/algebra storage
    /// invariants, while allowing both matrix-group and vector-manifold
    /// representations.
    ///
    /// The contract is evaluated lazily: define it and also reference/evaluate
    /// it (for example `const _: () = <MyGroup<f64> as LieTrait>::SHAPE_CONTRACT;`)
    /// so the const assertions actually run. `assert_lie_shapes_all` checks
    /// `Self` plus representative dual instantiations (`Of<Dual>`,
    /// `Of<DualN<2>>`); it does not check `Of<f64>` when `Self` is already a
    /// non-`f64` instantiation, so reference the `f64` instantiation's contract
    /// for the f64 check.
    const SHAPE_CONTRACT: ();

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

    /// Group inverse of a manifold element.
    fn manifold_inverse(a: &ManifoldW<Self>) -> ManifoldW<Self>;
}

/// Compile-time Lie dimension/storage contract.
///
/// Ties fixed storage shapes to group size constants where unambiguous, and
/// validates the allowed representation shapes for manifold/algebra storage:
/// - tangent is `OSIZE x 1` (also enforced by associated-type equality)
/// - point storage is `PTSIZE x 1` (also enforced by associated-type equality)
/// - Lie Jacobian / adjoint is `OSIZE x OSIZE` (also enforced by associated-type equality)
/// - point action Jacobian wrt point is `PTOSIZE x PTOSIZE` (also enforced by associated-type equality)
/// - point action Jacobian wrt manifold is `PTOSIZE x OSIZE` (also enforced by associated-type equality)
/// - manifold is either a vector manifold (`OSIZE x 1`) or a square matrix
///   manifold (`N x N`), supporting both Euclidean/vector and matrix Lie groups
/// - algebra is either a vector algebra (`OSIZE x 1`) or a square matrix algebra
///
/// Implementations enforce this via [`LieTrait::SHAPE_CONTRACT`], and should
/// use [`assert_lie_shapes_all`] so the contract is evaluated for both `f64`
/// and representative dual instantiations.
///
/// # Panics
///
/// Panics at compile time (const evaluation) when shape invariants are violated.
pub const fn assert_lie_shapes<G: LieTrait>() {
    assert!(G::OSIZE > 0);
    assert!(G::USIZE > 0);
    assert!(G::PTSIZE > 0);
    assert!(G::PTOSIZE > 0);
    assert!(G::PTOSIZE <= G::PTSIZE);

    // Tangent is the optimizable perturbation vector.
    assert!(<G::TangentT as ScalarMatrix>::NROWS == G::OSIZE);
    assert!(<G::TangentT as ScalarMatrix>::NCOLS == 1);

    // Point storage / optimizable point prefix.
    assert!(<G::PointT as ScalarMatrix>::NROWS == G::PTSIZE);
    assert!(<G::PointT as ScalarMatrix>::NCOLS == 1);

    // Lie Jacobian / adjoint are square on the tangent space.
    assert!(<G::JacobianT as ScalarMatrix>::NROWS == G::OSIZE);
    assert!(<G::JacobianT as ScalarMatrix>::NCOLS == G::OSIZE);

    // Point action Jacobians.
    assert!(<G::ActJacobianPointT as ScalarMatrix>::NROWS == G::PTOSIZE);
    assert!(<G::ActJacobianPointT as ScalarMatrix>::NCOLS == G::PTOSIZE);

    assert!(<G::ActJacobianManifoldT as ScalarMatrix>::NROWS == G::PTOSIZE);
    assert!(<G::ActJacobianManifoldT as ScalarMatrix>::NCOLS == G::OSIZE);

    // Manifold storage is representation-specific.
    let m_rows = <G::ManifoldT as ScalarMatrix>::NROWS;
    let m_cols = <G::ManifoldT as ScalarMatrix>::NCOLS;
    assert!(m_rows > 0 && m_cols > 0);
    let is_vector_manifold = m_cols == 1 && m_rows == G::OSIZE;
    let is_square_manifold = m_rows == m_cols;
    assert!(is_vector_manifold || is_square_manifold);

    // Algebra storage is representation-specific.
    let a_rows = <G::AlgebraT as ScalarMatrix>::NROWS;
    let a_cols = <G::AlgebraT as ScalarMatrix>::NCOLS;
    assert!(a_rows > 0 && a_cols > 0);
    let is_vector_algebra = a_cols == 1 && a_rows == G::OSIZE;
    let is_square_algebra = a_rows == a_cols;
    assert!(is_vector_algebra || is_square_algebra);
}

/// Shape contract checked for a group's representative scalar instantiations.
///
/// Use this in `LieTrait` impls:
/// `const SHAPE_CONTRACT: () = assert_lie_shapes_all::<Self>();`
///
/// The associated constant is lazy; reference it from a `const` item so the
/// assertions are evaluated.
///
/// ```compile_fail
/// use nalgebra as na;
/// use rsophus::lie_types::composition::CompositionAdditive;
/// use rsophus::lie_types::lie::{LieTrait, assert_lie_shapes_all};
/// use rsophus::lie_types::scalar::{LieScalar, RealLift, RealPart};
///
/// #[derive(Clone, Copy, Debug, Default)]
/// struct Bad<S: LieScalar + RealLift + RealPart + 'static = f64>(core::marker::PhantomData<S>);
///
/// impl<S: LieScalar + RealLift + RealPart + 'static> LieTrait for Bad<S> {
///     type Scalar = S;
///     type Of<S2: LieScalar + RealLift + RealPart + 'static> = Bad<S2>;
///     // Shapes satisfy the associated-type bounds...
///     type ActJacobianManifoldT = na::SMatrix<S, 3, 2>; // PtODim x ODim
///     type ActJacobianPointT = na::SMatrix<S, 3, 3>;    // PtODim x PtODim
///     type AlgebraT = na::SVector<S, 2>;
///     type JacobianT = na::SMatrix<S, 2, 2>;
///     type ManifoldT = na::SVector<S, 2>;
///     type PointT = na::SVector<S, 2>;                  // PtDim x 1
///     type TangentT = na::SVector<S, 2>;
///     type CompositionT = CompositionAdditive;
///     type ODim = na::Const<2>;
///     type UDim = na::Const<2>;
///     type PtDim = na::Const<2>;
///     type PtODim = na::Const<3>; // wrong: PTOSIZE > PTSIZE (const-only invariant)
///     const SHAPE_CONTRACT: () = assert_lie_shapes_all::<Self>();
/// #   fn log(_: &rsophus::lie_types::lie::ManifoldW<Self>) -> rsophus::lie_types::lie::AlgebraW<Self> { unreachable!() }
/// #   fn exp(_: &rsophus::lie_types::lie::AlgebraW<Self>) -> rsophus::lie_types::lie::ManifoldW<Self> { unreachable!() }
/// #   fn vee(_: &rsophus::lie_types::lie::AlgebraW<Self>) -> rsophus::lie_types::lie::TangentW<Self> { unreachable!() }
/// #   fn hat(_: &rsophus::lie_types::lie::TangentW<Self>) -> rsophus::lie_types::lie::AlgebraW<Self> { unreachable!() }
/// #   fn left_jacobian(_: &rsophus::lie_types::lie::TangentW<Self>) -> rsophus::lie_types::lie::JacobianW<Self> { unreachable!() }
/// #   fn point_jacobian_wrt_manifold(_: &rsophus::lie_types::lie::ManifoldW<Self>, _: &rsophus::lie_types::lie::PointW<Self>) -> rsophus::lie_types::lie::ActJacobianManifoldW<Self> { unreachable!() }
/// #   fn point_jacobian_wrt_point(_: &rsophus::lie_types::lie::ManifoldW<Self>) -> rsophus::lie_types::lie::ActJacobianPointW<Self> { unreachable!() }
/// #   fn left_jacobian_inv(_: &rsophus::lie_types::lie::TangentW<Self>) -> rsophus::lie_types::lie::JacobianW<Self> { unreachable!() }
/// #   fn right_jacobian_inv(_: &rsophus::lie_types::lie::TangentW<Self>) -> rsophus::lie_types::lie::JacobianW<Self> { unreachable!() }
/// #   fn adjoint(_: &rsophus::lie_types::lie::ManifoldW<Self>) -> rsophus::lie_types::lie::JacobianW<Self> { unreachable!() }
/// #   fn manifold_inverse(_: &rsophus::lie_types::lie::ManifoldW<Self>) -> rsophus::lie_types::lie::ManifoldW<Self> { unreachable!() }
/// }
///
/// // Force evaluation: failure comes from assert_lie_shapes_all, not type bounds.
/// const _: () = Bad::<f64>::SHAPE_CONTRACT;
/// ```
pub const fn assert_lie_shapes_all<G: LieTrait>() {
    assert_lie_shapes::<G>();
    assert_lie_shapes::<<G as LieTrait>::Of<Dual>>();
    assert_lie_shapes::<<G as LieTrait>::Of<DualN<2>>>();
}

// ------------------------- Free functions API.
//
// This is the core component of the user API. Functions are implemented as
// a core type of LieTrait, but the API is meant to be used on the associated
// functions of the Wrapper types.
//
impl<LieType: LieTrait> ManifoldW<LieType> {
    #[must_use]
    pub fn map_scalar<S2: LieScalar + RealLift + RealPart + 'static>(
        &self,
        f: impl Fn(LieType::Scalar) -> S2,
    ) -> ManifoldOf<LieType, S2> {
        ManifoldW::new(self.as_inner().map_scalar(f))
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

    /// Group inverse.
    #[must_use]
    pub fn inverse(&self) -> Self {
        LieType::manifold_inverse(self)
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
    /// Tangent seed: component `k` carries derivative one.
    ///
    /// # Panics
    ///
    /// Panics if `k` is out of range for the optimizable tangent dimension.
    #[must_use]
    pub fn seed(k: usize) -> TangentOf<LieType, Dual> {
        Self::seed_lane::<1>(k, 0)
    }

    /// Multi-lane tangent seed: component `k` carries derivative one in `lane`.
    ///
    /// # Panics
    ///
    /// Panics if `k` is out of range or `lane >= LANES`.
    #[must_use]
    pub fn seed_lane<const LANES: usize>(
        k: usize,
        lane: usize,
    ) -> TangentOf<LieType, DualN<LANES>> {
        assert!(
            k < LieType::OSIZE,
            "TangentW::seed index {k} out of range (OSIZE={})",
            LieType::OSIZE
        );
        TangentW::new(<LieType::TangentT as ScalarMatrix>::seed_dual_lane::<LANES>(k, lane))
    }

    /// Multi-lane tangent seed: components `start + lane` carry derivative one in
    /// `lane` for `lane in 0..lane_count`.
    ///
    /// # Panics
    ///
    /// Panics if the range is out of bounds or `lane_count > LANES`.
    #[must_use]
    pub fn seed_lanes<const LANES: usize>(
        start: usize,
        lane_count: usize,
    ) -> TangentOf<LieType, DualN<LANES>> {
        assert!(
            start + lane_count <= LieType::OSIZE,
            "TangentW::seed_lanes range {}..{} out of range (OSIZE={})",
            start,
            start + lane_count,
            LieType::OSIZE
        );
        TangentW::new(
            <LieType::TangentT as ScalarMatrix>::seed_dual_lanes::<LANES>(start, lane_count),
        )
    }

    #[must_use]
    pub fn map_scalar<S2: LieScalar + RealLift + RealPart + 'static>(
        &self,
        f: impl Fn(LieType::Scalar) -> S2,
    ) -> TangentOf<LieType, S2> {
        TangentW::new(self.as_inner().map_scalar(f))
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
    ///
    /// # Panics
    ///
    /// Panics if the storage slice is shorter than [`LieTrait::OSIZE`]. The
    /// declared storage length is checked at compile time; this guards a
    /// malformed storage implementation whose slice disagrees with `LEN`.
    #[must_use]
    pub fn to_opt_dvector(&self) -> na::DVector<<LieType::TangentT as ScalarMatrix>::Scalar> {
        const {
            assert!(
                <LieType::TangentT as ScalarMatrix>::LEN >= LieType::OSIZE,
                "LieTrait contract violated: TangentT storage is shorter than OSIZE"
            );
        }
        let n = LieType::OSIZE;
        let values = self
            .as_inner()
            .as_scalar_slice()
            .get(..n)
            .expect("LieTrait contract violated: tangent storage slice is shorter than OSIZE");
        na::DVector::from_iterator(n, values.iter().copied())
    }
}

impl<LieType: LieTrait> PointW<LieType> {
    /// Additive point seed: component `k` carries derivative one, padding zero.
    ///
    /// # Panics
    ///
    /// Panics if `k` is out of range for the optimizable point dimension.
    #[must_use]
    pub fn seed(k: usize) -> PointOf<LieType, Dual> {
        Self::seed_lane::<1>(k, 0)
    }

    /// Multi-lane additive point seed: component `k` carries derivative one in `lane`.
    ///
    /// # Panics
    ///
    /// Panics if `k` is out of range or `lane >= LANES`.
    #[must_use]
    pub fn seed_lane<const LANES: usize>(k: usize, lane: usize) -> PointOf<LieType, DualN<LANES>> {
        assert!(
            k < LieType::PTOSIZE,
            "PointW::seed index {k} out of range (PTOSIZE={})",
            LieType::PTOSIZE
        );
        PointW::new(<LieType::PointT as ScalarMatrix>::seed_dual_lane::<LANES>(
            k, lane,
        ))
    }

    /// Multi-lane additive point seed: components `start + lane` carry derivative
    /// one in `lane` for `lane in 0..lane_count`.
    ///
    /// # Panics
    ///
    /// Panics if the range is out of bounds or `lane_count > LANES`.
    #[must_use]
    pub fn seed_lanes<const LANES: usize>(
        start: usize,
        lane_count: usize,
    ) -> PointOf<LieType, DualN<LANES>> {
        assert!(
            start + lane_count <= LieType::PTOSIZE,
            "PointW::seed_lanes range {}..{} out of range (PTOSIZE={})",
            start,
            start + lane_count,
            LieType::PTOSIZE
        );
        PointW::new(<LieType::PointT as ScalarMatrix>::seed_dual_lanes::<LANES>(
            start, lane_count,
        ))
    }

    #[must_use]
    pub fn map_scalar<S2: LieScalar + RealLift + RealPart + 'static>(
        &self,
        f: impl Fn(LieType::Scalar) -> S2,
    ) -> PointOf<LieType, S2> {
        PointW::new(self.as_inner().map_scalar(f))
    }

    /// Optimizable point coordinates as a dynamic vector.
    ///
    /// # Panics
    ///
    /// Panics if the storage slice is shorter than [`LieTrait::PTOSIZE`]. The
    /// declared storage length is checked at compile time; this guards a
    /// malformed storage implementation whose slice disagrees with `LEN`.
    #[must_use]
    pub fn to_opt_dvector(&self) -> na::DVector<<LieType::PointT as ScalarMatrix>::Scalar> {
        const {
            assert!(
                <LieType::PointT as ScalarMatrix>::LEN >= LieType::PTOSIZE,
                "LieTrait contract violated: PointT storage is shorter than PTOSIZE"
            );
        }
        let n = LieType::PTOSIZE;
        let values = self
            .as_inner()
            .as_scalar_slice()
            .get(..n)
            .expect("LieTrait contract violated: point storage slice is shorter than PTOSIZE");
        na::DVector::from_iterator(n, values.iter().copied())
    }
}

#[cfg(test)]
mod vector_manifold_contract_tests {
    use super::*;
    use crate::lie_types::composition::CompositionAdditive;
    use crate::na::types::{OMatrixf, OVectorf};

    /// Minimal Euclidean/vector-manifold group: both manifold and algebra are
    /// vectors (not square matrices). This compiles because `LieTrait` supports
    /// vector-manifold/vector-algebra representations via shape contracts.
    #[derive(Debug, Copy, Clone)]
    struct R2<S: LieScalar + RealLift + RealPart + 'static = f64>(
        core::marker::PhantomData<fn() -> S>,
    );

    impl<S: LieScalar + RealLift + RealPart + 'static> LieTrait for R2<S> {
        type Scalar = S;
        type Of<S2: LieScalar + RealLift + RealPart + 'static> = R2<S2>;

        type ActJacobianManifoldT = OMatrixf<S, 2, 2>;
        type ActJacobianPointT = OMatrixf<S, 2, 2>;
        type AlgebraT = OVectorf<S, 2>;
        type JacobianT = OMatrixf<S, 2, 2>;
        type ManifoldT = OVectorf<S, 2>;
        type PointT = OVectorf<S, 2>;
        type TangentT = OVectorf<S, 2>;

        type ODim = nalgebra::Const<2>;
        type UDim = nalgebra::Const<2>;
        type PtDim = nalgebra::Const<2>;
        type PtODim = nalgebra::Const<2>;

        type CompositionT = CompositionAdditive;

        const SHAPE_CONTRACT: () = super::assert_lie_shapes_all::<Self>();

        fn log(a: &ManifoldW<Self>) -> AlgebraW<Self> {
            AlgebraW::new(*a.as_inner())
        }
        fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self> {
            ManifoldW::new(*a.as_inner())
        }
        fn vee(a: &AlgebraW<Self>) -> TangentW<Self> {
            TangentW::new(*a.as_inner())
        }
        fn hat(a: &TangentW<Self>) -> AlgebraW<Self> {
            AlgebraW::new(*a.as_inner())
        }
        fn left_jacobian(_a: &TangentW<Self>) -> JacobianW<Self> {
            JacobianW::new(OMatrixf::<S, 2, 2>::identity())
        }
        fn left_jacobian_inv(_a: &TangentW<Self>) -> JacobianW<Self> {
            JacobianW::new(OMatrixf::<S, 2, 2>::identity())
        }
        fn right_jacobian_inv(_a: &TangentW<Self>) -> JacobianW<Self> {
            JacobianW::new(OMatrixf::<S, 2, 2>::identity())
        }
        fn adjoint(_a: &ManifoldW<Self>) -> JacobianW<Self> {
            JacobianW::new(OMatrixf::<S, 2, 2>::identity())
        }
        fn point_jacobian_wrt_manifold(
            _a: &ManifoldW<Self>,
            _pt: &PointW<Self>,
        ) -> ActJacobianManifoldW<Self> {
            ActJacobianManifoldW::new(OMatrixf::<S, 2, 2>::identity())
        }
        fn point_jacobian_wrt_point(_a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
            ActJacobianPointW::new(OMatrixf::<S, 2, 2>::identity())
        }

        fn manifold_inverse(a: &ManifoldW<Self>) -> ManifoldW<Self> {
            ManifoldW::new(-*a.as_inner())
        }
    }

    const _: () = <R2<f64> as super::LieTrait>::SHAPE_CONTRACT;

    #[test]
    fn vector_manifold_exp_log_roundtrip() {
        let t = TangentW::<R2<f64>>::na_new([1.0, -2.0]);
        let m = t.eexp();
        let t2 = m.llog();
        assert!((t2.as_inner()[0] - 1.0).abs() < 1e-12);
        assert!((t2.as_inner()[1] + 2.0).abs() < 1e-12);
    }
}
