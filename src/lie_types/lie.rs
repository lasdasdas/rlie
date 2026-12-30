#![allow(clippy::type_repetition_in_bounds)]

use core::fmt;
use std::marker::PhantomData;

use nalgebra as na;

use crate::lie_types::composition::CompositionTrait;
use crate::lie_types::matrix::{FromDMatrix, ScalarMatrix, SqMatrixTrait, SqScalarMatrix};
use crate::lie_types::scalar::Dual;
pub use crate::lie_types::scalar::{F64View, LIE_EPS_F64, LieScalar, RealLift, RealPart};
pub use crate::lie_types::vertex_data::VertexDataFamily;

pub mod lie_part {
    use super::LieTrait;

    /// Maps a Lie-part marker to the corresponding storage type for a group.
    pub trait LiePartMarker: 'static {
        type Storage<G: LieTrait>;
    }

    macro_rules! impl_lie_part_marker {
        ($name:ident, $assoc:ident) => {
            #[derive(Default, Clone, Copy, Debug)]
            pub struct $name;
            impl LiePartMarker for $name {
                type Storage<G: LieTrait> = G::$assoc;
            }
        };
    }

    impl_lie_part_marker!(ACTJACOBIANMANIFOLD, ActJacobianManifoldT);
    impl_lie_part_marker!(ACTJACOBIANPOINT, ActJacobianPointT);
    impl_lie_part_marker!(ALGEBRA, AlgebraT);
    impl_lie_part_marker!(JACOBIAN, JacobianT);
    impl_lie_part_marker!(MANIFOLD, ManifoldT);
    impl_lie_part_marker!(POINT, PointT);
    impl_lie_part_marker!(TANGENT, TangentT);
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
pub trait LieTrait: Sized + Copy + Clone + 'static + Send + Sync
where
    //
    // Common traits for Underlying types
    //
    // f64-interop boundary: storage can be rebuilt from dynamic f64 inputs
    // (FromDMatrix; requires RealLift, which all LieScalars provide).
    // Exporting as an f64 view (ToDMatrix/F64View) is intentionally NOT required
    // here; solver/IO code adds that bound only where needed.
    Self::ActJacobianManifoldT: ScalarMatrix<Scalar = Self::Scalar> + FromDMatrix,
    Self::ActJacobianPointT: SqScalarMatrix<Scalar = Self::Scalar> + FromDMatrix,
    Self::AlgebraT: SqScalarMatrix<Scalar = Self::Scalar> + FromDMatrix,
    Self::JacobianT: SqScalarMatrix<Scalar = Self::Scalar> + FromDMatrix,
    // Manifold storage is representation-specific (matrix group or vector manifold).
    Self::ManifoldT: ScalarMatrix<Scalar = Self::Scalar> + FromDMatrix,
    Self::PointT: ScalarMatrix<Scalar = Self::Scalar> + FromDMatrix,
    Self::TangentT: ScalarMatrix<Scalar = Self::Scalar> + FromDMatrix,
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
    // Waranteed to be square
    //
    Self::ActJacobianPointT: SqMatrixTrait,
    Self::AlgebraT: SqMatrixTrait,
    Self::JacobianT: SqMatrixTrait,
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
        ManifoldT = <<Self::ManifoldT as ScalarMatrix>::Shape as ScalarMatrix>::With<S>,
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
/// Ties the fixed storage shapes to the group size constants where the
/// representation is unambiguous:
/// - tangent is `OSIZE x 1`
/// - point storage is `PTSIZE x 1`
/// - Lie Jacobian / adjoint is `OSIZE x OSIZE`
/// - point action Jacobian wrt point is `PTOSIZE x PTOSIZE`
/// - point action Jacobian wrt manifold is `PTOSIZE x OSIZE`
///
/// Manifold storage is intentionally *not* tied to a single shape here because
/// valid representations differ (matrix groups use square matrices; vector
/// manifolds may use `OSIZE x 1`). Use [`lie_shape_asserts!`] in each group
/// implementation module to enforce this contract at compile time.
pub const fn assert_lie_shapes<G: LieTrait>() {
    assert!(G::OSIZE > 0);
    assert!(G::USIZE > 0);
    assert!(G::PTSIZE > 0);
    assert!(G::PTOSIZE > 0);
    assert!(G::PTOSIZE <= G::PTSIZE);

    assert!(<G::TangentT as ScalarMatrix>::NROWS == G::OSIZE);
    assert!(<G::TangentT as ScalarMatrix>::NCOLS == 1);

    assert!(<G::PointT as ScalarMatrix>::NROWS == G::PTSIZE);
    assert!(<G::PointT as ScalarMatrix>::NCOLS == 1);

    assert!(<G::JacobianT as ScalarMatrix>::NROWS == G::OSIZE);
    assert!(<G::JacobianT as ScalarMatrix>::NCOLS == G::OSIZE);

    assert!(<G::ActJacobianPointT as ScalarMatrix>::NROWS == G::PTOSIZE);
    assert!(<G::ActJacobianPointT as ScalarMatrix>::NCOLS == G::PTOSIZE);

    assert!(<G::ActJacobianManifoldT as ScalarMatrix>::NROWS == G::PTOSIZE);
    assert!(<G::ActJacobianManifoldT as ScalarMatrix>::NCOLS == G::OSIZE);

    assert!(<G::ManifoldT as ScalarMatrix>::LEN > 0);
    assert!(<G::AlgebraT as ScalarMatrix>::LEN > 0);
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
        assert!(
            k < LieType::OSIZE,
            "TangentW::seed index {k} out of range (OSIZE={})",
            LieType::OSIZE
        );
        TangentW::new(<LieType::TangentT as ScalarMatrix>::seed_dual(k))
    }

    #[must_use]
    pub fn map_scalar<S2: LieScalar>(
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
        assert!(
            k < LieType::PTOSIZE,
            "PointW::seed index {k} out of range (PTOSIZE={})",
            LieType::PTOSIZE
        );
        PointW::new(<LieType::PointT as ScalarMatrix>::seed_dual(k))
    }

    #[must_use]
    pub fn map_scalar<S2: LieScalar>(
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

    /// Minimal Euclidean/vector-manifold group: manifold storage is a vector,
    /// not a square matrix. This compiles only because `LieTrait` does not force
    /// manifold storage to be `SqScalarMatrix`.
    #[derive(Debug, Copy, Clone)]
    struct R2<S: LieScalar = f64>(core::marker::PhantomData<fn() -> S>);

    impl<S: LieScalar> LieTrait for R2<S> {
        type Scalar = S;
        type Of<S2: LieScalar> = R2<S2>;

        type ActJacobianManifoldT = OMatrixf<S, 2, 2>;
        type ActJacobianPointT = OMatrixf<S, 2, 2>;
        type AlgebraT = OMatrixf<S, 2, 2>;
        type JacobianT = OMatrixf<S, 2, 2>;
        type ManifoldT = OVectorf<S, 2>;
        type PointT = OVectorf<S, 2>;
        type TangentT = OVectorf<S, 2>;

        type ODim = nalgebra::Const<2>;
        type UDim = nalgebra::Const<2>;
        type PtDim = nalgebra::Const<2>;
        type PtODim = nalgebra::Const<2>;

        type CompositionT = CompositionAdditive;

        fn log(a: &ManifoldW<Self>) -> AlgebraW<Self> {
            let mut m = OMatrixf::<S, 2, 2>::zeros();
            m[(0, 0)] = a.as_inner()[0];
            m[(1, 1)] = a.as_inner()[1];
            AlgebraW::new(m)
        }
        fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self> {
            ManifoldW::new(OVectorf::<S, 2>::new(
                a.as_inner()[(0, 0)],
                a.as_inner()[(1, 1)],
            ))
        }
        fn vee(a: &AlgebraW<Self>) -> TangentW<Self> {
            TangentW::new(OVectorf::<S, 2>::new(
                a.as_inner()[(0, 0)],
                a.as_inner()[(1, 1)],
            ))
        }
        fn hat(a: &TangentW<Self>) -> AlgebraW<Self> {
            let mut m = OMatrixf::<S, 2, 2>::zeros();
            m[(0, 0)] = a.as_inner()[0];
            m[(1, 1)] = a.as_inner()[1];
            AlgebraW::new(m)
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

    const _: () = super::assert_lie_shapes::<R2<f64>>();

    #[test]
    fn vector_manifold_exp_log_roundtrip() {
        let t = TangentW::<R2<f64>>::na_new([1.0, -2.0]);
        let m = t.eexp();
        let t2 = m.llog();
        assert!((t2.as_inner()[0] - 1.0).abs() < 1e-12);
        assert!((t2.as_inner()[1] + 2.0).abs() < 1e-12);
    }
}
