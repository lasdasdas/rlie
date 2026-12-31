use nalgebra as na;

use crate::edges::jacobian_tuple::JacobianTupleMut;
use crate::lie_types::lie::{LieTrait, PointW, TangentW, VertexDataFamily};
use crate::lie_types::matrix::ScalarMatrix;
use crate::lie_types::scalar::{DualN, LieScalar, RealLift, RealPart};
use crate::na::types::OVectorf;
use crate::utils::try_downcast_vertex;

use crate::vertices::vertex::{BaseVertex, VertexId, VertexTrait};

pub trait VertexSpec: VertexTrait + 'static {
    type Data: VertexDataFamily;
    type Storage;

    fn data(&self) -> <Self::Data as VertexDataFamily>::Of<f64>;
    fn storage(&self) -> &Self::Storage;
}

impl<T, Q, St, M> VertexSpec for BaseVertex<T, Q, St, M>
where
    T: VertexDataFamily<Of<f64> = T> + Copy + 'static,
    Q: 'static,
    St: 'static,
    M: Clone + 'static,
    Self: VertexTrait,
{
    type Data = T;
    type Storage = St;

    fn data(&self) -> T {
        self.data
    }
    fn storage(&self) -> &St {
        &self.storage
    }
}

/// Error raised when runtime vertex references do not match a typed edge tuple.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum VertexTupleError {
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
    SlotOutOfRange {
        slot: usize,
        expected: usize,
    },
    TypeMismatch {
        slot: usize,
        expected: &'static str,
        actual: &'static str,
    },
}

impl std::fmt::Display for VertexTupleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LengthMismatch { expected, actual } => {
                write!(f, "edge expected {expected} vertices, got {actual}")
            }
            Self::SlotOutOfRange { slot, expected } => {
                write!(
                    f,
                    "vertex index {slot} out of range for {expected}-vertex edge"
                )
            }
            Self::TypeMismatch {
                slot,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "edge vertex {slot} has type {actual}, expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for VertexTupleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

/// A tuple of vertex types that an edge connects to.
pub trait VertexTuple {
    const LEN: usize;
    type RefTuple<'a>;
    type DataTuple<S: LieScalar + RealLift + RealPart + 'static>;

    fn type_id_at(idx: usize) -> Option<std::any::TypeId>;
    fn type_name_at(idx: usize) -> Option<&'static str>;
    /// Optimization dimension for the vertex slot `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx` is out of range for this tuple.
    fn optim_size_at(idx: usize) -> usize;
    /// Downcast erased vertices to the typed vertex tuple.
    ///
    /// # Errors
    ///
    /// Returns [`VertexTupleError`] when arity or vertex types do not match.
    fn try_downcast<'s, 'v: 's>(
        v: &'s [&'v dyn VertexTrait],
    ) -> Result<Self::RefTuple<'v>, VertexTupleError>;

    fn lift_data<S: LieScalar + RealLift + RealPart + 'static>(
        refs: &Self::RefTuple<'_>,
    ) -> Self::DataTuple<S>;
    /// Apply a single-lane perturbation to vertex slot `vi`.
    ///
    /// # Panics
    ///
    /// Panics if `vi` is out of range for this tuple.
    fn perturb<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        k: usize,
        lane: usize,
    );

    /// Apply a batched perturbation to vertex slot `vi` for lanes `0..lane_count`
    /// starting at tangent/coordinate index `start`.
    ///
    /// Default: applies one-lane perturbations sequentially.
    fn perturb_batch<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        start: usize,
        lane_count: usize,
    ) {
        for lane in 0..lane_count {
            Self::perturb::<LANES>(data, vi, start + lane, lane);
        }
    }

    /// Restore only vertex slot `vi` from `src` into `dst`.
    ///
    /// Default: copies the whole tuple (always correct).
    fn restore_slot<const LANES: usize>(
        dst: &mut Self::DataTuple<DualN<LANES>>,
        src: &Self::DataTuple<DualN<LANES>>,
        _vi: usize,
    ) where
        Self::DataTuple<DualN<LANES>>: Copy,
    {
        *dst = *src;
    }
}

/// Compile-time marker tying a tuple type's arity to an edge's `V` const.
pub trait VertexArity<const V: usize> {}

/// Typed vertex-id tuple for edge construction.
///
/// Maps each vertex slot to a typed [`VertexId`], preventing
/// wrong vertex-type IDs at compile time.
pub trait VertexTupleIds<const N: usize>: VertexTuple {
    type IdTuple;
    fn into_usize_array(ids: Self::IdTuple) -> [usize; N];
}

// Explicit tuple impls (arities 1..=4) replace the former `impl_vertex_tuple!` macro.

impl<V0> VertexArity<1> for (V0,) {}

impl<V0: VertexSpec> VertexTupleIds<1> for (V0,) {
    type IdTuple = (VertexId<V0>,);
    fn into_usize_array(ids: Self::IdTuple) -> [usize; 1] {
        [ids.0.into()]
    }
}

impl<V0: VertexSpec> VertexTuple for (V0,) {
    const LEN: usize = 1;
    type RefTuple<'a> = (&'a V0,);
    type DataTuple<S: LieScalar + RealLift + RealPart + 'static> =
        (<V0::Data as VertexDataFamily>::Of<S>,);

    fn type_id_at(idx: usize) -> Option<std::any::TypeId> {
        match idx {
            0 => Some(std::any::TypeId::of::<V0>()),
            _ => None,
        }
    }

    fn type_name_at(idx: usize) -> Option<&'static str> {
        match idx {
            0 => Some(std::any::type_name::<V0>()),
            _ => None,
        }
    }

    fn optim_size_at(idx: usize) -> usize {
        match idx {
            0 => <V0::Data as VertexDataFamily>::OPTIM_SIZE,
            _ => panic!("vertex index {idx} out of range for 1-vertex edge"),
        }
    }

    fn try_downcast<'s, 'v: 's>(
        v: &'s [&'v dyn VertexTrait],
    ) -> Result<Self::RefTuple<'v>, VertexTupleError> {
        if v.len() != 1 {
            return Err(VertexTupleError::LengthMismatch {
                expected: 1,
                actual: v.len(),
            });
        }
        Ok((try_downcast_vertex::<V0>(v[0].as_any()).ok_or_else(|| {
            VertexTupleError::TypeMismatch {
                slot: 0,
                expected: std::any::type_name::<V0>(),
                actual: v[0].type_name(),
            }
        })?,))
    }

    fn lift_data<S: LieScalar + RealLift + RealPart + 'static>(
        refs: &Self::RefTuple<'_>,
    ) -> Self::DataTuple<S> {
        (<V0::Data as VertexDataFamily>::lift::<S>(refs.0.data()),)
    }

    fn perturb<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        k: usize,
        lane: usize,
    ) {
        match vi {
            0 => <V0::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.0),
            _ => panic!("vertex index {vi} out of range for 1-vertex edge"),
        }
    }

    fn perturb_batch<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        start: usize,
        lane_count: usize,
    ) {
        match vi {
            0 => <V0::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.0,
            ),
            _ => panic!("vertex index {vi} out of range for 1-vertex edge"),
        }
    }

    fn restore_slot<const LANES: usize>(
        dst: &mut Self::DataTuple<DualN<LANES>>,
        src: &Self::DataTuple<DualN<LANES>>,
        vi: usize,
    ) where
        Self::DataTuple<DualN<LANES>>: Copy,
    {
        match vi {
            0 => dst.0 = src.0,
            _ => panic!("vertex index {vi} out of range for 1-vertex edge"),
        }
    }
}

impl<V0, V1> VertexArity<2> for (V0, V1) {}

impl<V0: VertexSpec, V1: VertexSpec> VertexTupleIds<2> for (V0, V1) {
    type IdTuple = (VertexId<V0>, VertexId<V1>);
    fn into_usize_array(ids: Self::IdTuple) -> [usize; 2] {
        [ids.0.into(), ids.1.into()]
    }
}

impl<V0: VertexSpec, V1: VertexSpec> VertexTuple for (V0, V1) {
    const LEN: usize = 2;
    type RefTuple<'a> = (&'a V0, &'a V1);
    type DataTuple<S: LieScalar + RealLift + RealPart + 'static> = (
        <V0::Data as VertexDataFamily>::Of<S>,
        <V1::Data as VertexDataFamily>::Of<S>,
    );

    fn type_id_at(idx: usize) -> Option<std::any::TypeId> {
        match idx {
            0 => Some(std::any::TypeId::of::<V0>()),
            1 => Some(std::any::TypeId::of::<V1>()),
            _ => None,
        }
    }

    fn type_name_at(idx: usize) -> Option<&'static str> {
        match idx {
            0 => Some(std::any::type_name::<V0>()),
            1 => Some(std::any::type_name::<V1>()),
            _ => None,
        }
    }

    fn optim_size_at(idx: usize) -> usize {
        match idx {
            0 => <V0::Data as VertexDataFamily>::OPTIM_SIZE,
            1 => <V1::Data as VertexDataFamily>::OPTIM_SIZE,
            _ => panic!("vertex index {idx} out of range for 2-vertex edge"),
        }
    }

    fn try_downcast<'s, 'v: 's>(
        v: &'s [&'v dyn VertexTrait],
    ) -> Result<Self::RefTuple<'v>, VertexTupleError> {
        if v.len() != 2 {
            return Err(VertexTupleError::LengthMismatch {
                expected: 2,
                actual: v.len(),
            });
        }
        Ok((
            try_downcast_vertex::<V0>(v[0].as_any()).ok_or_else(|| {
                VertexTupleError::TypeMismatch {
                    slot: 0,
                    expected: std::any::type_name::<V0>(),
                    actual: v[0].type_name(),
                }
            })?,
            try_downcast_vertex::<V1>(v[1].as_any()).ok_or_else(|| {
                VertexTupleError::TypeMismatch {
                    slot: 1,
                    expected: std::any::type_name::<V1>(),
                    actual: v[1].type_name(),
                }
            })?,
        ))
    }

    fn lift_data<S: LieScalar + RealLift + RealPart + 'static>(
        refs: &Self::RefTuple<'_>,
    ) -> Self::DataTuple<S> {
        (
            <V0::Data as VertexDataFamily>::lift::<S>(refs.0.data()),
            <V1::Data as VertexDataFamily>::lift::<S>(refs.1.data()),
        )
    }

    fn perturb<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        k: usize,
        lane: usize,
    ) {
        match vi {
            0 => <V0::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.0),
            1 => <V1::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.1),
            _ => panic!("vertex index {vi} out of range for 2-vertex edge"),
        }
    }

    fn perturb_batch<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        start: usize,
        lane_count: usize,
    ) {
        match vi {
            0 => <V0::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.0,
            ),
            1 => <V1::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.1,
            ),
            _ => panic!("vertex index {vi} out of range for 2-vertex edge"),
        }
    }

    fn restore_slot<const LANES: usize>(
        dst: &mut Self::DataTuple<DualN<LANES>>,
        src: &Self::DataTuple<DualN<LANES>>,
        vi: usize,
    ) where
        Self::DataTuple<DualN<LANES>>: Copy,
    {
        match vi {
            0 => dst.0 = src.0,
            1 => dst.1 = src.1,
            _ => panic!("vertex index {vi} out of range for 2-vertex edge"),
        }
    }
}

impl<V0, V1, V2> VertexArity<3> for (V0, V1, V2) {}

impl<V0: VertexSpec, V1: VertexSpec, V2: VertexSpec> VertexTupleIds<3> for (V0, V1, V2) {
    type IdTuple = (VertexId<V0>, VertexId<V1>, VertexId<V2>);
    fn into_usize_array(ids: Self::IdTuple) -> [usize; 3] {
        [ids.0.into(), ids.1.into(), ids.2.into()]
    }
}

impl<V0: VertexSpec, V1: VertexSpec, V2: VertexSpec> VertexTuple for (V0, V1, V2) {
    const LEN: usize = 3;
    type RefTuple<'a> = (&'a V0, &'a V1, &'a V2);
    type DataTuple<S: LieScalar + RealLift + RealPart + 'static> = (
        <V0::Data as VertexDataFamily>::Of<S>,
        <V1::Data as VertexDataFamily>::Of<S>,
        <V2::Data as VertexDataFamily>::Of<S>,
    );

    fn type_id_at(idx: usize) -> Option<std::any::TypeId> {
        match idx {
            0 => Some(std::any::TypeId::of::<V0>()),
            1 => Some(std::any::TypeId::of::<V1>()),
            2 => Some(std::any::TypeId::of::<V2>()),
            _ => None,
        }
    }

    fn type_name_at(idx: usize) -> Option<&'static str> {
        match idx {
            0 => Some(std::any::type_name::<V0>()),
            1 => Some(std::any::type_name::<V1>()),
            2 => Some(std::any::type_name::<V2>()),
            _ => None,
        }
    }

    fn optim_size_at(idx: usize) -> usize {
        match idx {
            0 => <V0::Data as VertexDataFamily>::OPTIM_SIZE,
            1 => <V1::Data as VertexDataFamily>::OPTIM_SIZE,
            2 => <V2::Data as VertexDataFamily>::OPTIM_SIZE,
            _ => panic!("vertex index {idx} out of range for 3-vertex edge"),
        }
    }

    fn try_downcast<'s, 'v: 's>(
        v: &'s [&'v dyn VertexTrait],
    ) -> Result<Self::RefTuple<'v>, VertexTupleError> {
        if v.len() != 3 {
            return Err(VertexTupleError::LengthMismatch {
                expected: 3,
                actual: v.len(),
            });
        }
        Ok((
            try_downcast_vertex::<V0>(v[0].as_any()).ok_or_else(|| {
                VertexTupleError::TypeMismatch {
                    slot: 0,
                    expected: std::any::type_name::<V0>(),
                    actual: v[0].type_name(),
                }
            })?,
            try_downcast_vertex::<V1>(v[1].as_any()).ok_or_else(|| {
                VertexTupleError::TypeMismatch {
                    slot: 1,
                    expected: std::any::type_name::<V1>(),
                    actual: v[1].type_name(),
                }
            })?,
            try_downcast_vertex::<V2>(v[2].as_any()).ok_or_else(|| {
                VertexTupleError::TypeMismatch {
                    slot: 2,
                    expected: std::any::type_name::<V2>(),
                    actual: v[2].type_name(),
                }
            })?,
        ))
    }

    fn lift_data<S: LieScalar + RealLift + RealPart + 'static>(
        refs: &Self::RefTuple<'_>,
    ) -> Self::DataTuple<S> {
        (
            <V0::Data as VertexDataFamily>::lift::<S>(refs.0.data()),
            <V1::Data as VertexDataFamily>::lift::<S>(refs.1.data()),
            <V2::Data as VertexDataFamily>::lift::<S>(refs.2.data()),
        )
    }

    fn perturb<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        k: usize,
        lane: usize,
    ) {
        match vi {
            0 => <V0::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.0),
            1 => <V1::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.1),
            2 => <V2::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.2),
            _ => panic!("vertex index {vi} out of range for 3-vertex edge"),
        }
    }

    fn perturb_batch<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        start: usize,
        lane_count: usize,
    ) {
        match vi {
            0 => <V0::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.0,
            ),
            1 => <V1::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.1,
            ),
            2 => <V2::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.2,
            ),
            _ => panic!("vertex index {vi} out of range for 3-vertex edge"),
        }
    }

    fn restore_slot<const LANES: usize>(
        dst: &mut Self::DataTuple<DualN<LANES>>,
        src: &Self::DataTuple<DualN<LANES>>,
        vi: usize,
    ) where
        Self::DataTuple<DualN<LANES>>: Copy,
    {
        match vi {
            0 => dst.0 = src.0,
            1 => dst.1 = src.1,
            2 => dst.2 = src.2,
            _ => panic!("vertex index {vi} out of range for 3-vertex edge"),
        }
    }
}

impl<V0, V1, V2, V3> VertexArity<4> for (V0, V1, V2, V3) {}

impl<V0: VertexSpec, V1: VertexSpec, V2: VertexSpec, V3: VertexSpec> VertexTupleIds<4>
    for (V0, V1, V2, V3)
{
    type IdTuple = (VertexId<V0>, VertexId<V1>, VertexId<V2>, VertexId<V3>);
    fn into_usize_array(ids: Self::IdTuple) -> [usize; 4] {
        [ids.0.into(), ids.1.into(), ids.2.into(), ids.3.into()]
    }
}

impl<V0: VertexSpec, V1: VertexSpec, V2: VertexSpec, V3: VertexSpec> VertexTuple
    for (V0, V1, V2, V3)
{
    const LEN: usize = 4;
    type RefTuple<'a> = (&'a V0, &'a V1, &'a V2, &'a V3);
    type DataTuple<S: LieScalar + RealLift + RealPart + 'static> = (
        <V0::Data as VertexDataFamily>::Of<S>,
        <V1::Data as VertexDataFamily>::Of<S>,
        <V2::Data as VertexDataFamily>::Of<S>,
        <V3::Data as VertexDataFamily>::Of<S>,
    );

    fn type_id_at(idx: usize) -> Option<std::any::TypeId> {
        match idx {
            0 => Some(std::any::TypeId::of::<V0>()),
            1 => Some(std::any::TypeId::of::<V1>()),
            2 => Some(std::any::TypeId::of::<V2>()),
            3 => Some(std::any::TypeId::of::<V3>()),
            _ => None,
        }
    }

    fn type_name_at(idx: usize) -> Option<&'static str> {
        match idx {
            0 => Some(std::any::type_name::<V0>()),
            1 => Some(std::any::type_name::<V1>()),
            2 => Some(std::any::type_name::<V2>()),
            3 => Some(std::any::type_name::<V3>()),
            _ => None,
        }
    }

    fn optim_size_at(idx: usize) -> usize {
        match idx {
            0 => <V0::Data as VertexDataFamily>::OPTIM_SIZE,
            1 => <V1::Data as VertexDataFamily>::OPTIM_SIZE,
            2 => <V2::Data as VertexDataFamily>::OPTIM_SIZE,
            3 => <V3::Data as VertexDataFamily>::OPTIM_SIZE,
            _ => panic!("vertex index {idx} out of range for 4-vertex edge"),
        }
    }

    fn try_downcast<'s, 'v: 's>(
        v: &'s [&'v dyn VertexTrait],
    ) -> Result<Self::RefTuple<'v>, VertexTupleError> {
        if v.len() != 4 {
            return Err(VertexTupleError::LengthMismatch {
                expected: 4,
                actual: v.len(),
            });
        }
        Ok((
            try_downcast_vertex::<V0>(v[0].as_any()).ok_or_else(|| {
                VertexTupleError::TypeMismatch {
                    slot: 0,
                    expected: std::any::type_name::<V0>(),
                    actual: v[0].type_name(),
                }
            })?,
            try_downcast_vertex::<V1>(v[1].as_any()).ok_or_else(|| {
                VertexTupleError::TypeMismatch {
                    slot: 1,
                    expected: std::any::type_name::<V1>(),
                    actual: v[1].type_name(),
                }
            })?,
            try_downcast_vertex::<V2>(v[2].as_any()).ok_or_else(|| {
                VertexTupleError::TypeMismatch {
                    slot: 2,
                    expected: std::any::type_name::<V2>(),
                    actual: v[2].type_name(),
                }
            })?,
            try_downcast_vertex::<V3>(v[3].as_any()).ok_or_else(|| {
                VertexTupleError::TypeMismatch {
                    slot: 3,
                    expected: std::any::type_name::<V3>(),
                    actual: v[3].type_name(),
                }
            })?,
        ))
    }

    fn lift_data<S: LieScalar + RealLift + RealPart + 'static>(
        refs: &Self::RefTuple<'_>,
    ) -> Self::DataTuple<S> {
        (
            <V0::Data as VertexDataFamily>::lift::<S>(refs.0.data()),
            <V1::Data as VertexDataFamily>::lift::<S>(refs.1.data()),
            <V2::Data as VertexDataFamily>::lift::<S>(refs.2.data()),
            <V3::Data as VertexDataFamily>::lift::<S>(refs.3.data()),
        )
    }

    fn perturb<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        k: usize,
        lane: usize,
    ) {
        match vi {
            0 => <V0::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.0),
            1 => <V1::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.1),
            2 => <V2::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.2),
            3 => <V3::Data as VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.3),
            _ => panic!("vertex index {vi} out of range for 4-vertex edge"),
        }
    }

    fn perturb_batch<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        start: usize,
        lane_count: usize,
    ) {
        match vi {
            0 => <V0::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.0,
            ),
            1 => <V1::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.1,
            ),
            2 => <V2::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.2,
            ),
            3 => <V3::Data as VertexDataFamily>::perturb_batch::<LANES>(
                start,
                lane_count,
                &mut data.3,
            ),
            _ => panic!("vertex index {vi} out of range for 4-vertex edge"),
        }
    }

    fn restore_slot<const LANES: usize>(
        dst: &mut Self::DataTuple<DualN<LANES>>,
        src: &Self::DataTuple<DualN<LANES>>,
        vi: usize,
    ) where
        Self::DataTuple<DualN<LANES>>: Copy,
    {
        match vi {
            0 => dst.0 = src.0,
            1 => dst.1 = src.1,
            2 => dst.2 = src.2,
            3 => dst.3 = src.3,
            _ => panic!("vertex index {vi} out of range for 4-vertex edge"),
        }
    }
}

/// Borrow the residual components from a fixed-size residual value.
pub trait ResidualSlice<S> {
    fn residual_slice(&self) -> &[S];
}

impl<G: LieTrait> ResidualSlice<G::Scalar> for TangentW<G> {
    fn residual_slice(&self) -> &[G::Scalar] {
        let n = G::OSIZE;
        self.as_inner()
            .as_scalar_slice()
            .get(..n)
            .expect("LieTrait contract violated: tangent storage slice is shorter than OSIZE")
    }
}

impl<G: LieTrait> ResidualSlice<G::Scalar> for PointW<G> {
    fn residual_slice(&self) -> &[G::Scalar] {
        let n = G::PTOSIZE;
        self.as_inner()
            .as_scalar_slice()
            .get(..n)
            .expect("LieTrait contract violated: point storage slice is shorter than PTOSIZE")
    }
}

impl<S: na::Scalar, const N: usize> ResidualSlice<S> for OVectorf<S, N> {
    fn residual_slice(&self) -> &[S] {
        self.as_slice()
    }
}

impl<S: na::Scalar> ResidualSlice<S> for na::DVector<S> {
    fn residual_slice(&self) -> &[S] {
        self.as_slice()
    }
}

/// A residual formula written once over any scalar of the edge's vertex types.
///
/// Returning a stack-resident residual (for example [`TangentW`], [`PointW`], or
/// a fixed-size vector) makes [`Self::eval_into`] allocation-free whenever the
/// output buffer already has the right length.
pub trait TypedEdge<VertexTypes: VertexTuple> {
    /// The residual formula, written once over any scalar `S`.
    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        data: &VertexTypes::DataTuple<S>,
        refs: &VertexTypes::RefTuple<'_>,
    ) -> impl ResidualSlice<S> + use<Self, VertexTypes, S>;

    /// Owned residual convenience: allocates one dynamic vector.
    fn eval<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        data: &VertexTypes::DataTuple<S>,
        refs: &VertexTypes::RefTuple<'_>,
    ) -> na::DVector<S> {
        let residual = self.residual(data, refs);
        na::DVector::from_column_slice(residual.residual_slice())
    }

    /// Evaluate into a reusable buffer.
    ///
    /// Reuses `out`'s allocation when its length already matches the residual;
    /// otherwise allocates a new buffer.
    fn eval_into<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        out: &mut na::DVector<S>,
        data: &VertexTypes::DataTuple<S>,
        refs: &VertexTypes::RefTuple<'_>,
    ) {
        let residual = self.residual(data, refs);
        let values = residual.residual_slice();
        if out.len() == values.len() {
            out.as_mut_slice().copy_from_slice(values);
        } else {
            *out = na::DVector::from_column_slice(values);
        }
    }
}

/// Hand-written f64 Jacobian linearization for analytic edges.
pub trait AnalyticJacobian<VertexTypes: VertexTuple> {
    fn compute_jacobians_typed(
        &mut self,
        data: &VertexTypes::DataTuple<f64>,
        refs: &VertexTypes::RefTuple<'_>,
    );

    /// Fused residual and Jacobian linearization.
    ///
    /// Analytic edges that share intermediate state between the residual and
    /// Jacobian formulas may override this to evaluate that state once. The
    /// default preserves the separate residual/Jacobian behavior for existing
    /// edge implementations.
    fn compute_residual_and_jacobians_typed(
        &mut self,
        residual: &mut na::DVector<f64>,
        data: &VertexTypes::DataTuple<f64>,
        refs: &VertexTypes::RefTuple<'_>,
    ) where
        Self: TypedEdge<VertexTypes>,
    {
        TypedEdge::eval_into::<f64>(self, residual, data, refs);
        self.compute_jacobians_typed(data, refs);
    }
}

/// Default number of derivative lanes used by [`dual_jacobian`].
pub const DEFAULT_DUAL_LANES: usize = 4;

/// Generic Jacobian blocks and base residual by forward-mode dual numbers.
///
/// Evaluates residuals with `LANES` derivative lanes at a time (multi-lane),
/// reducing residual evaluations compared to one-lane-per-component AD. The
/// base vertex data is lifted to `DualN<LANES>` once and copied per batched
/// perturbation. `blocks` is the fixed-size Jacobian tuple written in place,
/// and the base residual is written into `residual`, reusing its allocation
/// when the length already matches.
///
/// # Panics
///
/// Panics if `LANES == 0`, if `blocks` does not have `V` slots, or if a block's
/// fixed dimensions do not match the residual/vertex dimensions.
pub fn dual_jacobian_lanes<E, VertexTypes, JacobianTypes, const V: usize, const LANES: usize>(
    edge: &E,
    refs: &VertexTypes::RefTuple<'_>,
    blocks: &mut JacobianTypes,
    residual: &mut na::DVector<f64>,
) where
    VertexTypes: VertexTuple,
    VertexTypes::DataTuple<DualN<LANES>>: Copy,
    JacobianTypes: JacobianTupleMut,
    E: TypedEdge<VertexTypes>,
{
    assert!(LANES > 0, "dual_jacobian_lanes requires LANES >= 1");
    assert_eq!(
        <JacobianTypes as JacobianTupleMut>::LEN,
        V,
        "dual_jacobian_lanes block tuple length mismatch"
    );
    let base_f64 = VertexTypes::lift_data::<f64>(refs);
    edge.eval_into::<f64>(residual, &base_f64, refs);
    let residual_len = residual.len();
    let base_dual = VertexTypes::lift_data::<DualN<LANES>>(refs);
    let mut data = base_dual;
    for vi in 0..V {
        let dim = VertexTypes::optim_size_at(vi);
        let (block, block_rows, block_cols) = blocks.get_jacobian_mut(vi);
        assert_eq!(
            block_rows, residual_len,
            "dual_jacobian block {vi} row count mismatch: expected {residual_len}, got {block_rows}"
        );
        assert_eq!(
            block_cols, dim,
            "dual_jacobian block {vi} column count mismatch: expected {dim}, got {block_cols}"
        );
        assert_eq!(
            block.len(),
            residual_len * dim,
            "dual_jacobian block {vi} storage length mismatch: expected {}, got {}",
            residual_len * dim,
            block.len()
        );
        let mut k = 0usize;
        while k < dim {
            let lane_count = core::cmp::min(LANES, dim - k);
            VertexTypes::restore_slot::<LANES>(&mut data, &base_dual, vi);
            VertexTypes::perturb_batch::<LANES>(&mut data, vi, k, lane_count);
            let dual_residual = edge.residual::<DualN<LANES>>(&data, refs);
            let dual_values = dual_residual.residual_slice();
            assert_eq!(
                dual_values.len(),
                residual_len,
                "dual residual length changed for vertex {vi}, perturbation {k}: expected {residual_len}, got {}",
                dual_values.len()
            );
            for lane in 0..lane_count {
                let col = k + lane;
                let dst = &mut block[col * residual_len..(col + 1) * residual_len];
                for (row, slot) in dst.iter_mut().enumerate() {
                    *slot = dual_values[row].eps_lane(lane);
                }
            }
            k += lane_count;
        }
        VertexTypes::restore_slot::<LANES>(&mut data, &base_dual, vi);
    }
}

/// Selects a compile-time autodiff lane count from the maximum optimizable
/// vertex dimension in an edge.
///
/// Policy: `<=3 -> 3`, `<=4 -> 4`, `<=6 -> 6`, else `8`.
#[must_use]
pub const fn autodiff_lane_count_for_max_dim(max_dim: usize) -> usize {
    if max_dim <= 3 {
        3
    } else if max_dim <= 4 {
        4
    } else if max_dim <= 6 {
        6
    } else {
        8
    }
}

/// Dimension-aware autodiff Jacobian dispatch.
///
/// Selects a compile-time lane count from the maximum vertex optimizable
/// dimension across the edge (`VertexTypes::optim_size_at`) and forwards to
/// [`dual_jacobian_lanes`]. Supported lane buckets are 3, 4, 6, and 8.
///
/// # Panics
///
/// Panics under the same conditions as [`dual_jacobian_lanes`].
pub fn dual_jacobian_auto<E, VertexTypes, JacobianTypes, const V: usize>(
    edge: &E,
    refs: &VertexTypes::RefTuple<'_>,
    blocks: &mut JacobianTypes,
    residual: &mut na::DVector<f64>,
) where
    VertexTypes: VertexTuple,
    VertexTypes::DataTuple<DualN<3>>: Copy,
    VertexTypes::DataTuple<DualN<4>>: Copy,
    VertexTypes::DataTuple<DualN<6>>: Copy,
    VertexTypes::DataTuple<DualN<8>>: Copy,
    JacobianTypes: JacobianTupleMut,
    E: TypedEdge<VertexTypes>,
{
    let mut max_dim = 0usize;
    let mut vi = 0usize;
    while vi < V {
        let dim = VertexTypes::optim_size_at(vi);
        if dim > max_dim {
            max_dim = dim;
        }
        vi += 1;
    }
    match autodiff_lane_count_for_max_dim(max_dim) {
        3 => {
            dual_jacobian_lanes::<E, VertexTypes, JacobianTypes, V, 3>(
                edge, refs, blocks, residual,
            );
        }
        4 => {
            dual_jacobian_lanes::<E, VertexTypes, JacobianTypes, V, 4>(
                edge, refs, blocks, residual,
            );
        }
        6 => {
            dual_jacobian_lanes::<E, VertexTypes, JacobianTypes, V, 6>(
                edge, refs, blocks, residual,
            );
        }
        _ => {
            dual_jacobian_lanes::<E, VertexTypes, JacobianTypes, V, 8>(
                edge, refs, blocks, residual,
            );
        }
    }
}

/// Convenience wrapper using [`DEFAULT_DUAL_LANES`].
pub fn dual_jacobian<E, VertexTypes, JacobianTypes, const V: usize>(
    edge: &E,
    refs: &VertexTypes::RefTuple<'_>,
    blocks: &mut JacobianTypes,
    residual: &mut na::DVector<f64>,
) where
    VertexTypes: VertexTuple,
    VertexTypes::DataTuple<DualN<DEFAULT_DUAL_LANES>>: Copy,
    JacobianTypes: JacobianTupleMut,
    E: TypedEdge<VertexTypes>,
{
    dual_jacobian_lanes::<E, VertexTypes, JacobianTypes, V, DEFAULT_DUAL_LANES>(
        edge, refs, blocks, residual,
    );
}
