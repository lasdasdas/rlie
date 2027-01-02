use std::marker::PhantomData;

use nalgebra as na;

use crate::lie_types::groups::se2::SE2;
use crate::lie_types::groups::se3::SE3;
use crate::lie_types::groups::so3::SO3;
use crate::lie_types::lie::{AlgebraW, LieTrait, ManifoldW, PointW, TangentW, VertexDataFamily};
use crate::lie_types::matrix::{FromDMatrix, RealNorm};
use crate::lie_types::scalar::{LieScalar, RealLift, RealPart};
use crate::na::types::OVectorf;

use crate::utils::CastAsAny;

macro_rules! typed_id {
    (
        $(#[$meta:meta])*
        pub struct $Name:ident<$T:ident>;
        erased = $Erased:ident;
        debug = $dbg:literal;
    ) => {
        typed_id!(@impl $(#[$meta])* | $Name | $T | () | $Erased | $dbg);
    };
    (
        $(#[$meta:meta])*
        pub struct $Name:ident<$T:ident: ?Sized>;
        erased = $Erased:ident;
        debug = $dbg:literal;
    ) => {
        typed_id!(@impl $(#[$meta])* | $Name | $T | (: ?Sized) | $Erased | $dbg);
    };
    (@impl $(#[$meta:meta])* | $Name:ident | $T:ident | ($($bound:tt)*) | $Erased:ident | $dbg:literal) => {
        $(#[$meta])*
        #[repr(transparent)]
        pub struct $Name<$T $($bound)*> {
            raw: usize,
            _pd: PhantomData<fn() -> $T>,
        }

        impl<$T $($bound)*> Copy for $Name<$T> {}
        impl<$T $($bound)*> Clone for $Name<$T> {
            fn clone(&self) -> Self {
                *self
            }
        }
        impl<$T $($bound)*> std::fmt::Debug for $Name<$T> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_tuple($dbg).field(&self.raw).finish()
            }
        }
        impl<$T $($bound)*> PartialEq for $Name<$T> {
            fn eq(&self, other: &Self) -> bool {
                self.raw == other.raw
            }
        }
        impl<$T $($bound)*> Eq for $Name<$T> {}
        impl<$T $($bound)*> PartialEq<usize> for $Name<$T> {
            fn eq(&self, other: &usize) -> bool {
                self.raw == *other
            }
        }
        impl<$T $($bound)*> PartialEq<$Name<$T>> for usize {
            fn eq(&self, other: &$Name<$T>) -> bool {
                *self == other.raw
            }
        }
        impl<$T $($bound)*> PartialOrd for $Name<$T> {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl<$T $($bound)*> Ord for $Name<$T> {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.raw.cmp(&other.raw)
            }
        }
        impl<$T $($bound)*> std::hash::Hash for $Name<$T> {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                self.raw.hash(state);
            }
        }

        impl<$T $($bound)*> $Name<$T> {
            #[must_use]
            pub(crate) const fn new(raw: usize) -> Self {
                Self {
                    raw,
                    _pd: PhantomData,
                }
            }

            /// Explicit raw constructor (escape hatch). Prefer typed IDs from `Graph`.
            #[must_use]
            pub const fn from_raw(raw: usize) -> Self {
                Self::new(raw)
            }

            #[must_use]
            pub const fn as_usize(self) -> usize {
                self.raw
            }

            /// Erase the type (for dynamic/heterogeneous collections).
            #[must_use]
            pub const fn erased(self) -> $Erased {
                $Name::new(self.raw)
            }
        }

        impl<$T $($bound)*> From<$Name<$T>> for usize {
            fn from(value: $Name<$T>) -> Self {
                value.raw
            }
        }
    };
}

typed_id!(
    /// Typed vertex handle returned by [`Graph`](crate::solvers::graph::Graph).
    ///
    /// Wraps a raw vertex id (`usize`) but carries the vertex type at compile time.
    /// Use [`Self::as_usize`] or `Into<usize>` when a raw id is needed.
    pub struct VertexId<V>;
    erased = DynVertexId;
    debug = "VertexId";
);

/// Type-erased vertex handle for dynamic graph traversal.
pub type DynVertexId = VertexId<()>;

typed_id!(
    /// Typed edge handle returned by [`Graph`](crate::solvers::graph::Graph).
    pub struct EdgeId<E: ?Sized>;
    erased = DynEdgeId;
    debug = "EdgeId";
);

/// Type-erased edge handle for dynamic graph traversal.
pub type DynEdgeId = EdgeId<()>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoneT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CameraIntrinsics<S: LieScalar = f64> {
    pub fx: S,
    pub fy: S,
    pub cx: S,
    pub cy: S,
    pub baseline: S,
}

impl Default for CameraIntrinsics<f64> {
    fn default() -> Self {
        Self {
            fx: 0.0,
            fy: 0.0,
            cx: 0.0,
            cy: 0.0,
            baseline: 0.0,
        }
    }
}

impl<S: LieScalar + RealLift> CameraIntrinsics<S> {
    /// Lift f64 intrinsics into scalar `S` (constants / measurements).
    #[must_use]
    pub fn from_f64_intrinsics(v: &CameraIntrinsics<f64>) -> Self {
        Self {
            fx: S::from_f64(v.fx),
            fy: S::from_f64(v.fy),
            cx: S::from_f64(v.cx),
            cy: S::from_f64(v.cy),
            baseline: S::from_f64(v.baseline),
        }
    }

    /// Map scalar values.
    #[must_use]
    pub fn map_scalar<S2: LieScalar + RealLift + RealPart, F: Fn(S) -> S2>(
        &self,
        f: F,
    ) -> CameraIntrinsics<S2> {
        CameraIntrinsics {
            fx: f(self.fx),
            fy: f(self.fy),
            cx: f(self.cx),
            cy: f(self.cy),
            baseline: f(self.baseline),
        }
    }
}

/// Typed validation error for [`CameraIntrinsics`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CameraIntrinsicsError {
    /// A field was not finite.
    NonFinite { field: &'static str },
    /// A focal length was zero.
    ZeroFocal { field: &'static str },
}

impl std::fmt::Display for CameraIntrinsicsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinite { field } => {
                write!(f, "camera intrinsics field '{field}' must be finite")
            }
            Self::ZeroFocal { field } => {
                write!(f, "camera intrinsics field '{field}' must be non-zero")
            }
        }
    }
}

impl std::error::Error for CameraIntrinsicsError {}

impl CameraIntrinsics<f64> {
    /// Validates camera intrinsics for projection.
    ///
    /// # Errors
    ///
    /// Returns a typed error when any field is non-finite or when `fx`/`fy`
    /// are zero.
    pub fn validate(&self) -> Result<(), CameraIntrinsicsError> {
        for (field, value) in [
            ("fx", self.fx),
            ("fy", self.fy),
            ("cx", self.cx),
            ("cy", self.cy),
            ("baseline", self.baseline),
        ] {
            if !value.is_finite() {
                return Err(CameraIntrinsicsError::NonFinite { field });
            }
        }
        if self.fx == 0.0 {
            return Err(CameraIntrinsicsError::ZeroFocal { field: "fx" });
        }
        if self.fy == 0.0 {
            return Err(CameraIntrinsicsError::ZeroFocal { field: "fy" });
        }
        Ok(())
    }
}

#[derive(Default, PartialEq, Eq, Clone)]
pub struct BaseVertex<T, Q, StorageT, MarkerT: Clone> {
    pub data: T,
    pub optimizable: bool,
    pub delta_cache: Option<Q>,
    pub storage: StorageT,
    /// `fn() -> MarkerT` keeps auto-trait inference independent of `MarkerT`.
    pub _pd: PhantomData<fn() -> MarkerT>,
}

impl<T: Clone, Q, StorageT: Default, MarkerT: Clone> BaseVertex<T, Q, StorageT, MarkerT> {
    pub fn new(d: T, o: bool) -> Self {
        Self {
            data: d,
            optimizable: o,
            delta_cache: None,
            storage: StorageT::default(),
            _pd: PhantomData,
        }
    }
    /// Creates a vertex with explicit storage.
    ///
    /// This does not validate domain-specific storage such as camera intrinsics.
    pub const fn new_with_storage(d: T, o: bool, st: StorageT) -> Self {
        Self {
            data: d,
            optimizable: o,
            delta_cache: None,
            storage: st,
            _pd: PhantomData,
        }
    }
}

impl<T, Q, StorageT, MarkerT> VertexMeta for BaseVertex<T, Q, StorageT, MarkerT>
where
    T: 'static,
    Q: 'static,
    StorageT: 'static,
    MarkerT: Clone + 'static,
{
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn is_same_type(&self, other: &dyn VertexTrait) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }
}

pub trait VertexMeta: CastAsAny {
    fn is_optimizable(&self) -> bool;
    fn optimizable(&mut self, optimizable: bool);
    fn is_same_type(&self, other: &dyn VertexTrait) -> bool;
}

/// Core vertex contract (no `Send + Sync` requirement).
///
/// Thread-safety is enforced at the graph storage boundary via [`GraphVertex`] /
/// [`BoxedVertex`] so graphs remain `Send + Sync` for future parallel Jacobian
/// computation without forcing pure math/vertex traits to be thread-safe.
pub trait VertexTrait: VertexMeta {
    fn get_optim_size(&self) -> usize;

    /// Apply an optimization-space delta in place.
    ///
    /// # Panics
    ///
    /// Panics if `d` length does not match this vertex's optimization size.
    fn delta_update(&mut self, d: &na::DVector<f64>);

    /// Apply the previously cached delta in place.
    ///
    /// # Panics
    ///
    /// Panics if no delta cache is present. Call [`Self::delta_cache_c`] before
    /// this method.
    fn delta_update_c(&mut self);

    /// Cache an optimization-space delta for later application.
    ///
    /// # Panics
    ///
    /// Panics if `d` length does not match this vertex's optimization size.
    fn delta_cache_c(&mut self, d: &na::DVector<f64>);

    /// Compare this vertex to another vertex of the same concrete type.
    ///
    /// # Panics
    ///
    /// Panics if `v` is not the same concrete vertex type as `self`.
    fn cmp(&self, v: &dyn VertexTrait) -> f64;

    /// Apply a delta given as a view (avoids an owned-vector copy at call sites).
    ///
    /// # Panics
    ///
    /// Panics if `d` length does not match this vertex's optimization size.
    fn delta_update_view(&mut self, d: na::DVectorView<'_, f64>) {
        let owned = d.into_owned();
        self.delta_update(&owned);
    }

    /// Append this vertex's mutable optimization state to `out` for rollback.
    /// Returns `true` if state was written to `out`, `false` to fall back to cloning.
    fn backup_into(&self, _out: &mut Vec<f64>) -> bool {
        false
    }

    /// Restore mutable optimization state previously written by [`Self::backup_into`].
    /// Returns the next read offset in `data`.
    ///
    /// # Panics
    ///
    /// Panics if `data` does not contain enough values starting at `offset` for
    /// this vertex's serialized state.
    fn restore_from(&mut self, _data: &[f64], offset: usize) -> usize {
        offset
    }
}

/// Graph-facing boxed vertex type (`Send + Sync` enforced at storage boundary).
pub type BoxedVertex = Box<dyn GraphVertex>;

/// Graph-facing vertex object used by [`crate::solvers::graph::Graph`].
pub trait GraphVertex: VertexTrait + Send + Sync {
    fn clone_as_box(&self) -> BoxedVertex;
}

impl<T> GraphVertex for T
where
    T: Clone + VertexTrait + Send + Sync + 'static,
{
    fn clone_as_box(&self) -> BoxedVertex {
        Box::new(self.clone())
    }
}

impl Clone for BoxedVertex {
    fn clone(&self) -> Self {
        (**self).clone_as_box()
    }
}

// Blanket euclidean implementation
impl<const OSIZE: usize, MarkerT, StorageT> VertexTrait
    for BaseVertex<OVectorf<f64, OSIZE>, OVectorf<f64, OSIZE>, StorageT, MarkerT>
where
    MarkerT: 'static + Clone,
    StorageT: 'static + Clone + Default,
{
    fn get_optim_size(&self) -> usize {
        OSIZE
    }
    fn delta_update(&mut self, d: &na::DVector<f64>) {
        self.data += d;
    }
    fn delta_update_view(&mut self, d: na::DVectorView<'_, f64>) {
        self.data += &d;
    }
    fn delta_update_c(&mut self) {
        let d = self
            .delta_cache
            .unwrap_or_else(|| panic!("delta_cache missing: call delta_update_c before update"));
        self.data += d;
    }
    fn delta_cache_c(&mut self, d: &na::DVector<f64>) {
        self.delta_cache = Some(OVectorf::<f64, OSIZE>::from_iterator(d.iter().copied()));
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v
            .as_any()
            .downcast_ref::<Self>()
            .unwrap_or_else(|| panic!("vertex type mismatch in cmp"));
        (self.data - v2.data).norm_f64()
    }
    fn backup_into(&self, out: &mut Vec<f64>) -> bool {
        out.extend(self.data.iter().copied());
        true
    }
    fn restore_from(&mut self, data: &[f64], offset: usize) -> usize {
        let n = OSIZE;
        for (i, dst) in self.data.iter_mut().enumerate() {
            *dst = data[offset + i];
        }
        offset + n
    }
}

fn point_delta_from_optim<LieType>(delta: na::DVectorView<'_, f64>) -> PointW<LieType>
where
    LieType: LieTrait,
    PointW<LieType>: FromDMatrix,
{
    assert_eq!(
        delta.len(),
        LieType::PTOSIZE,
        "point delta length must match PTOSIZE ({})",
        LieType::PTOSIZE
    );
    let slice: &[f64] = delta.into();
    PointW::<LieType>::from_dv_slice_padded(slice, LieType::PTSIZE)
}

// Blanket PointW implementation
impl<LieType, MarkerT, StorageT> VertexTrait
    for BaseVertex<PointW<LieType>, PointW<LieType>, StorageT, MarkerT>
where
    MarkerT: 'static + Clone,
    LieType: LieTrait + 'static,
    PointW<LieType>: FromDMatrix + VertexDataFamily + RealNorm,
    StorageT: 'static + Clone + Default,
{
    fn get_optim_size(&self) -> usize {
        <PointW<LieType> as VertexDataFamily>::OPTIM_SIZE
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        self.data = self.data + point_delta_from_optim::<LieType>(delta.as_view());
    }
    fn delta_update_view(&mut self, delta: na::DVectorView<'_, f64>) {
        self.data = self.data + point_delta_from_optim::<LieType>(delta);
    }
    fn delta_update_c(&mut self) {
        self.data = self.data
            + self.delta_cache.unwrap_or_else(|| {
                panic!("delta_cache missing: call delta_update_c before update")
            });
    }
    fn delta_cache_c(&mut self, d: &na::DVector<f64>) {
        self.delta_cache = Some(point_delta_from_optim::<LieType>(d.as_view()));
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v
            .as_any()
            .downcast_ref::<Self>()
            .unwrap_or_else(|| panic!("vertex type mismatch in delta_cache_c"));
        (self.data - v2.data).norm_f64()
    }
    fn backup_into(&self, out: &mut Vec<f64>) -> bool {
        let inner = self.data.as_inner();
        let n = std::mem::size_of_val(inner) / std::mem::size_of::<f64>();
        unsafe {
            out.extend_from_slice(std::slice::from_raw_parts(
                inner as *const _ as *const f64,
                n,
            ));
        }
        true
    }
    fn restore_from(&mut self, data: &[f64], offset: usize) -> usize {
        let inner = self.data.as_inner_mut();
        let n = std::mem::size_of_val(inner) / std::mem::size_of::<f64>();
        unsafe {
            std::slice::from_raw_parts_mut(inner as *mut _ as *mut f64, n)
                .copy_from_slice(&data[offset..offset + n]);
        }
        offset + n
    }
}

// Blanket ManifoldW implementation
impl<LieType, StorageT, MarkerT> VertexTrait
    for BaseVertex<ManifoldW<LieType>, TangentW<LieType>, StorageT, MarkerT>
where
    LieType: LieTrait + 'static,
    ManifoldW<LieType>: FromDMatrix + VertexDataFamily,
    TangentW<LieType>: FromDMatrix,
    AlgebraW<LieType>: RealNorm,
    MarkerT: 'static + Clone,
    StorageT: 'static + Clone + Default,
{
    fn get_optim_size(&self) -> usize {
        <ManifoldW<LieType> as VertexDataFamily>::OPTIM_SIZE
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        let t = TangentW::<LieType>::from_dv_slice(delta.as_slice());
        self.data.delta_update(t);
    }
    fn delta_update_view(&mut self, delta: na::DVectorView<'_, f64>) {
        let slice: &[f64] = delta.into();
        let t = TangentW::<LieType>::from_dv_slice(slice);
        self.data.delta_update(t);
    }
    fn delta_update_c(&mut self) {
        let t = self
            .delta_cache
            .unwrap_or_else(|| panic!("delta_cache missing: call delta_update_c before update"));
        self.data.delta_update(t);
    }
    fn delta_cache_c(&mut self, d: &na::DVector<f64>) {
        self.delta_cache = Some(TangentW::<LieType>::from_dv_slice(d.as_slice()));
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v
            .as_any()
            .downcast_ref::<Self>()
            .unwrap_or_else(|| panic!("vertex type mismatch in delta_update_c"));
        (self.data * v2.data.inverse()).log().norm_f64()
    }
    fn backup_into(&self, out: &mut Vec<f64>) -> bool {
        let inner = self.data.as_inner();
        let n = std::mem::size_of_val(inner) / std::mem::size_of::<f64>();
        unsafe {
            out.extend_from_slice(std::slice::from_raw_parts(
                inner as *const _ as *const f64,
                n,
            ));
        }
        true
    }
    fn restore_from(&mut self, data: &[f64], offset: usize) -> usize {
        let inner = self.data.as_inner_mut();
        let n = std::mem::size_of_val(inner) / std::mem::size_of::<f64>();
        unsafe {
            std::slice::from_raw_parts_mut(inner as *mut _ as *mut f64, n)
                .copy_from_slice(&data[offset..offset + n]);
        }
        offset + n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifold_delta_update_view_matches_owned_delta_update_from_offset_view() {
        let start = TangentW::<SE3>::na_new([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]).eexp();
        let mut owned = LieVertex::<SE3>::new(start, true);
        let mut viewed = LieVertex::<SE3>::new(start, true);
        let delta = na::DVector::from_vec(vec![0.01, -0.02, 0.03, 0.04, -0.05, 0.06]);
        owned.delta_update(&delta);

        let padded = na::DVector::from_vec(vec![99.0, 0.01, -0.02, 0.03, 0.04, -0.05, 0.06]);
        viewed.delta_update_view(padded.rows(1, 6));
        assert!(
            (owned.data * viewed.data.inverse()).llog().norm_f64() < 1e-12,
            "borrowed delta update must match owned delta update"
        );
    }

    #[test]
    fn point_lie_vertex_so3_delta_update_uses_optim_size() {
        let p = PointW::<SO3>::new(na::Vector4::new(1.0, 2.0, 3.0, 1.0));
        let mut v = PointLieVertex::<SO3>::new(p, true);
        assert_eq!(v.get_optim_size(), 3);

        let delta = na::DVector::from_vec(vec![0.5, -1.0, 2.0]);
        v.delta_update(&delta);

        let inner = v.data.as_inner();
        assert!((inner[0] - 1.5).abs() < 1e-12);
        assert!((inner[1] - 1.0).abs() < 1e-12);
        assert!((inner[2] - 5.0).abs() < 1e-12);
        assert!((inner[3] - 1.0).abs() < 1e-12, "padding must be preserved");

        // delta_update_view should also accept PTOSIZE-sized deltas.
        let delta2 = na::DVector::from_vec(vec![1.0, 0.0, 0.0]);
        v.delta_update_view(delta2.as_view());
        let inner = v.data.as_inner();
        assert!((inner[0] - 2.5).abs() < 1e-12);
        assert!((inner[1] - 1.0).abs() < 1e-12);
        assert!((inner[2] - 5.0).abs() < 1e-12);
        assert!((inner[3] - 1.0).abs() < 1e-12, "padding must be preserved");
    }

    #[test]
    fn point_lie_vertex_so3_delta_cache_update_c_uses_optim_size() {
        let p = PointW::<SO3>::new(na::Vector4::new(1.0, 2.0, 3.0, 0.5));
        let mut v = PointLieVertex::<SO3>::new(p, true);
        assert_eq!(v.get_optim_size(), 3);

        let delta = na::DVector::from_vec(vec![0.5, -1.0, 2.0]);
        v.delta_cache_c(&delta);
        v.delta_update_c();

        let inner = v.data.as_inner();
        assert!((inner[0] - 1.5).abs() < 1e-12);
        assert!((inner[1] - 1.0).abs() < 1e-12);
        assert!((inner[2] - 5.0).abs() < 1e-12);
        assert!((inner[3] - 0.5).abs() < 1e-12, "padding must be preserved");
    }

    #[test]
    fn typed_ids_preserve_raw_and_traits() {
        let v = VertexId::<SE2Vertex>::from_raw(7);
        let v2 = v;
        assert_eq!(v, v2);
        assert_eq!(v.as_usize(), 7usize);
        assert_eq!(v, 7usize);
        assert_eq!(7usize, v);
        assert_eq!(usize::from(v), 7);
        assert_eq!(format!("{v:?}"), "VertexId(7)");
        let erased: DynVertexId = v.erased();
        assert_eq!(erased.as_usize(), 7);

        let e = EdgeId::<()>::from_raw(3);
        assert_eq!(format!("{e:?}"), "EdgeId(3)");
        assert_eq!(e.erased().as_usize(), 3);

        let mut set = std::collections::BTreeSet::new();
        set.insert(VertexId::<SE2Vertex>::from_raw(2));
        set.insert(VertexId::<SE2Vertex>::from_raw(1));
        assert_eq!(
            set.into_iter().collect::<Vec<_>>(),
            vec![VertexId::from_raw(1), VertexId::from_raw(2)]
        );
    }
}

// Concrete vertex type aliases.

pub type LieVertex<LieType> =
    BaseVertex<ManifoldW<LieType>, TangentW<LieType>, PhantomData<NoneT>, LieType>;
pub type PointLieVertex<LieType> =
    BaseVertex<PointW<LieType>, PointW<LieType>, PhantomData<NoneT>, LieType>;

pub type SE2Vertex = LieVertex<SE2>;
pub type SE3Vertex = LieVertex<SE3>;
pub type SO3Vertex = LieVertex<SO3>;

pub type SE2PtVertex = PointLieVertex<SE2>;
pub type SE3PtVertex = PointLieVertex<SE3>;
pub type SO3PtVertex = PointLieVertex<SO3>;

pub type CamVertex = BaseVertex<ManifoldW<SE3>, TangentW<SE3>, CameraIntrinsics, SE3>;

impl CamVertex {
    /// Creates a camera vertex after validating intrinsics.
    ///
    /// # Errors
    ///
    /// Returns [`CameraIntrinsicsError`] when intrinsics are invalid.
    pub fn try_new_with_storage(
        data: ManifoldW<SE3>,
        optimizable: bool,
        storage: CameraIntrinsics,
    ) -> Result<Self, CameraIntrinsicsError> {
        storage.validate()?;
        Ok(Self::new_with_storage(data, optimizable, storage))
    }
}

/// Marker for a 4-DOF camera calibration vertex `(fx, fy, cx, cy)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Calib4;

/// Euclidean calibration vertex storing `(fx, fy, cx, cy)`.
///
/// This is a plain 4D optimizable parameter (not a Lie-group manifold). It is
/// intended for differentiable calibration edges (see
/// [`crate::edges::impls::cam_edge::PointCamCalib3dEdgeAnalytic`]).
pub type CamCalibVertex =
    BaseVertex<na::SVector<f64, 4>, na::SVector<f64, 4>, PhantomData<NoneT>, Calib4>;

impl CamCalibVertex {
    /// Build a calibration vertex from camera intrinsics (baseline is ignored).
    #[must_use]
    pub fn from_intrinsics(intrinsics: CameraIntrinsics, optimizable: bool) -> Self {
        Self::new(
            na::SVector::<f64, 4>::new(intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy),
            optimizable,
        )
    }

    /// Read calibration as `(fx, fy, cx, cy)`.
    #[must_use]
    pub fn as_intrinsics(&self) -> (f64, f64, f64, f64) {
        (self.data[0], self.data[1], self.data[2], self.data[3])
    }
}
