use nalgebra as na;

use crate::lie_types::lie::VertexDataFamily;
use crate::lie_types::scalar::{Dual, LieScalar, RealLift, RealPart};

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
    fn try_downcast<'s, 'v: 's>(
        v: &'s [&'v dyn VertexTrait],
    ) -> Result<Self::RefTuple<'v>, VertexTupleError>;

    fn lift_data<S: LieScalar + RealLift + RealPart>(
        refs: &Self::RefTuple<'_>,
    ) -> Self::DataTuple<S>;
    fn perturb(data: &mut Self::DataTuple<Dual>, vi: usize, k: usize);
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

            fn perturb(data: &mut Self::DataTuple<$crate::lie_types::scalar::Dual>, vi: usize, k: usize) {
                match vi {
                    $($idx => <$V::Data as $crate::lie_types::lie::VertexDataFamily>::perturb(k, &mut data.$idx),)+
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
}

/// Hand-written f64 Jacobian linearization for analytic edges.
pub trait AnalyticJacobian<VertexTypes: VertexTuple> {
    fn compute_jacobians_typed(
        &mut self,
        data: &VertexTypes::DataTuple<f64>,
        refs: &VertexTypes::RefTuple<'_>,
    );
}

/// Generic Jacobian blocks and base residual by forward-mode dual numbers.
///
/// Evaluates the residual once per optimizable tangent/point component (one
/// dual lane per component), plus one base `f64` residual evaluation used for
/// residual-size discovery and caching. The base vertex data is lifted to
/// `Dual` once and copied per perturbation to avoid repeated `f64 -> Dual`
/// storage conversions.
pub fn dual_jacobian<E, VertexTypes, const V: usize>(
    edge: &E,
    refs: &VertexTypes::RefTuple<'_>,
) -> (na::DVector<f64>, [na::DMatrix<f64>; V])
where
    VertexTypes: VertexTuple,
    VertexTypes::DataTuple<Dual>: Copy,
    E: TypedEdge<VertexTypes>,
{
    let mut blocks: [na::DMatrix<f64>; V] = core::array::from_fn(|_| na::DMatrix::zeros(0, 0));
    let base_f64 = VertexTypes::lift_data::<f64>(refs);
    let residual = edge.eval::<f64>(&base_f64, refs);
    let residual_len = residual.len();
    let base_dual = VertexTypes::lift_data::<Dual>(refs);
    for (vi, block) in blocks.iter_mut().enumerate() {
        let dim = VertexTypes::optim_size_at(vi);
        *block = na::DMatrix::zeros(residual_len, dim);
        for k in 0..dim {
            let mut data = base_dual;
            VertexTypes::perturb(&mut data, vi, k);
            let r = edge.eval::<Dual>(&data, refs);
            assert_eq!(
                r.len(),
                residual_len,
                "dual residual length changed for vertex {vi}, perturbation {k}: expected {residual_len}, got {}",
                r.len()
            );
            for row in 0..residual_len {
                block[(row, k)] = r[row].eps;
            }
        }
    }
    (residual, blocks)
}
