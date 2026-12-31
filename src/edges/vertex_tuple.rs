use nalgebra as na;

use crate::lie_types::lie::VertexDataFamily;
use crate::lie_types::scalar::{DualN, LieScalar, RealLift, RealPart};

use crate::vertices::vertex::{BaseVertex, VertexTrait};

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
pub trait VertexTuple: 'static + Send + Sync {
    const LEN: usize;
    type RefTuple<'a>;
    type DataTuple<S: LieScalar + RealLift + RealPart>;

    fn type_id_at(idx: usize) -> Option<std::any::TypeId>;
    fn type_name_at(idx: usize) -> Option<&'static str>;
    fn optim_size_at(idx: usize) -> usize;
    /// Downcast erased vertices to the typed vertex tuple.
    ///
    /// # Errors
    ///
    /// Returns [`VertexTupleError`] when arity or vertex types do not match.
    fn try_downcast<'s, 'v: 's>(
        v: &'s [&'v dyn VertexTrait],
    ) -> Result<Self::RefTuple<'v>, VertexTupleError>;

    fn lift_data<S: LieScalar + RealLift + RealPart>(
        refs: &Self::RefTuple<'_>,
    ) -> Self::DataTuple<S>;
    fn perturb<const LANES: usize>(
        data: &mut Self::DataTuple<DualN<LANES>>,
        vi: usize,
        k: usize,
        lane: usize,
    );
}

/// Compile-time marker tying a tuple type's arity to an edge's `V` const.
pub trait VertexArity<const V: usize> {}

/// Typed vertex-id tuple for edge construction.
///
/// Maps each vertex slot to a typed [`crate::vertices::vertex::VertexId`], preventing
/// wrong vertex-type IDs at compile time.
pub trait VertexTupleIds<const N: usize>: VertexTuple {
    type IdTuple;
    fn into_usize_array(ids: Self::IdTuple) -> [usize; N];
}

#[macro_export]
macro_rules! impl_vertex_tuple {
    ($($idx:tt : $V:ident),+ ; $len:expr) => {
        impl<$($V),+> $crate::edges::vertex_tuple::VertexArity<$len> for ($($V,)+) {}

        impl<$($V: $crate::edges::vertex_tuple::VertexSpec),+> $crate::edges::vertex_tuple::VertexTupleIds<$len> for ($($V,)+) {
            type IdTuple = ($($crate::vertices::vertex::VertexId<$V>,)+);
            fn into_usize_array(ids: Self::IdTuple) -> [usize; $len] {
                [$(ids.$idx.into()),+]
            }
        }

        impl<$($V: $crate::edges::vertex_tuple::VertexSpec),+> $crate::edges::vertex_tuple::VertexTuple for ($($V,)+) {
            const LEN: usize = $len;
            type RefTuple<'a> = ($(&'a $V,)+);
            type DataTuple<S: $crate::lie_types::scalar::LieScalar + $crate::lie_types::scalar::RealLift + $crate::lie_types::scalar::RealPart> = ($(<$V::Data as $crate::lie_types::lie::VertexDataFamily>::Of<S>,)+);

            fn type_id_at(idx: usize) -> Option<std::any::TypeId> {
                match idx {
                    $($idx => Some(std::any::TypeId::of::<$V>()),)+
                    _ => None,
                }
            }

            fn type_name_at(idx: usize) -> Option<&'static str> {
                match idx {
                    $($idx => Some(std::any::type_name::<$V>()),)+
                    _ => None,
                }
            }

            fn optim_size_at(idx: usize) -> usize {
                match idx {
                    $($idx => Some(<$V::Data as $crate::lie_types::lie::VertexDataFamily>::OPTIM_SIZE),)+
                    _ => None,
                }
                .unwrap_or_else(|| panic!("vertex index {idx} out of range for {}-vertex edge", $len))
            }

            fn try_downcast<'s, 'v: 's>(v: &'s [&'v dyn $crate::vertices::vertex::VertexTrait]) -> Result<Self::RefTuple<'v>, $crate::edges::vertex_tuple::VertexTupleError> {
                if v.len() != $len {
                    return Err($crate::edges::vertex_tuple::VertexTupleError::LengthMismatch {
                        expected: $len,
                        actual: v.len(),
                    });
                }
                Ok(($(
                    $crate::utils::try_downcast_vertex::<$V>(v[$idx].as_any()).map_err(|_| {
                        $crate::edges::vertex_tuple::VertexTupleError::TypeMismatch {
                            slot: $idx,
                            expected: std::any::type_name::<$V>(),
                            actual: v[$idx].type_name(),
                        }
                    })?,
                )+))
            }

            fn lift_data<S: $crate::lie_types::scalar::LieScalar + $crate::lie_types::scalar::RealLift + $crate::lie_types::scalar::RealPart>(refs: &Self::RefTuple<'_>) -> Self::DataTuple<S> {
                ($(
                    <$V::Data as $crate::lie_types::lie::VertexDataFamily>::lift::<S>(refs.$idx.data()),
                )+)
            }

            fn perturb<const LANES: usize>(data: &mut Self::DataTuple<$crate::lie_types::scalar::DualN<LANES>>, vi: usize, k: usize, lane: usize) {
                match vi {
                    $($idx => <$V::Data as $crate::lie_types::lie::VertexDataFamily>::perturb::<LANES>(k, lane, &mut data.$idx),)+
                    _ => panic!("vertex index {vi} out of range for {}-vertex edge", $len),
                }
            }
        }
    };
}

impl_vertex_tuple!(0: V0 ; 1);
impl_vertex_tuple!(0: V0, 1: V1 ; 2);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2 ; 3);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2, 3: V3 ; 4);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2, 3: V3, 4: V4 ; 5);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2, 3: V3, 4: V4, 5: V5 ; 6);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2, 3: V3, 4: V4, 5: V5, 6: V6 ; 7);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2, 3: V3, 4: V4, 5: V5, 6: V6, 7: V7 ; 8);

/// A residual formula written once over any scalar of the edge's vertex types.
pub trait TypedEdge<VertexTypes: VertexTuple> {
    fn eval<S: LieScalar + RealLift + RealPart>(
        &self,
        data: &VertexTypes::DataTuple<S>,
        refs: &VertexTypes::RefTuple<'_>,
    ) -> na::DVector<S>;

    /// Evaluate into a reusable buffer. Default delegates to [`Self::eval`].
    fn eval_into<S: LieScalar + RealLift + RealPart>(
        &self,
        out: &mut na::DVector<S>,
        data: &VertexTypes::DataTuple<S>,
        refs: &VertexTypes::RefTuple<'_>,
    ) {
        let r = self.eval(data, refs);
        if out.len() == r.len() {
            out.copy_from(&r);
        } else {
            *out = r;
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
}

/// Default number of derivative lanes used by [`dual_jacobian`].
pub const DEFAULT_DUAL_LANES: usize = 4;

/// Generic Jacobian blocks and base residual by forward-mode dual numbers.
///
/// Evaluates residuals with `LANES` derivative lanes at a time (multi-lane),
/// reducing residual evaluations compared to one-lane-per-component AD. The
/// base vertex data is lifted to `DualN<LANES>` once and copied per batched
/// perturbation. `blocks` are resized/reused as scratch.
///
/// # Panics
///
/// Panics if `LANES == 0`.
pub fn dual_jacobian_lanes<E, VertexTypes, const V: usize, const LANES: usize>(
    edge: &E,
    refs: &VertexTypes::RefTuple<'_>,
    blocks: &mut [na::DMatrix<f64>; V],
) -> na::DVector<f64>
where
    VertexTypes: VertexTuple,
    VertexTypes::DataTuple<DualN<LANES>>: Copy,
    E: TypedEdge<VertexTypes>,
{
    assert!(LANES > 0, "dual_jacobian_lanes requires LANES >= 1");
    let base_f64 = VertexTypes::lift_data::<f64>(refs);
    let mut residual = na::DVector::<f64>::zeros(0);
    edge.eval_into::<f64>(&mut residual, &base_f64, refs);
    let residual_len = residual.len();
    let base_dual = VertexTypes::lift_data::<DualN<LANES>>(refs);
    let mut dual_residual = na::DVector::<DualN<LANES>>::zeros(residual_len);
    for (vi, block) in blocks.iter_mut().enumerate() {
        let dim = VertexTypes::optim_size_at(vi);
        if block.nrows() != residual_len || block.ncols() != dim {
            *block = na::DMatrix::zeros(residual_len, dim);
        } else {
            block.fill(0.0);
        }
        let mut k = 0usize;
        while k < dim {
            let mut data = base_dual;
            let lane_count = core::cmp::min(LANES, dim - k);
            for lane in 0..lane_count {
                VertexTypes::perturb::<LANES>(&mut data, vi, k + lane, lane);
            }
            edge.eval_into::<DualN<LANES>>(&mut dual_residual, &data, refs);
            assert_eq!(
                dual_residual.len(),
                residual_len,
                "dual residual length changed for vertex {vi}, perturbation {k}: expected {residual_len}, got {}",
                dual_residual.len()
            );
            for row in 0..residual_len {
                for lane in 0..lane_count {
                    block[(row, k + lane)] = dual_residual[row].eps_lane(lane);
                }
            }
            k += lane_count;
        }
    }
    residual
}

/// Convenience wrapper using [`DEFAULT_DUAL_LANES`].
pub fn dual_jacobian<E, VertexTypes, const V: usize>(
    edge: &E,
    refs: &VertexTypes::RefTuple<'_>,
    blocks: &mut [na::DMatrix<f64>; V],
) -> na::DVector<f64>
where
    VertexTypes: VertexTuple,
    VertexTypes::DataTuple<DualN<DEFAULT_DUAL_LANES>>: Copy,
    E: TypedEdge<VertexTypes>,
{
    dual_jacobian_lanes::<E, VertexTypes, V, DEFAULT_DUAL_LANES>(edge, refs, blocks)
}
