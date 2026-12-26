use nalgebra as na;

use crate::lie_types::lie::VertexDataFamily;
use crate::lie_types::scalar::{Dual, LieScalar};
use crate::utils::OrFatal;
use crate::vertices::vertex::{BaseVertex, VertexTrait};

pub trait VertexSpec: VertexTrait + 'static {
    type Data: VertexDataFamily;
    type Storage;
    const OPTIM_SIZE: usize;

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
    const OPTIM_SIZE: usize = T::OPTIM_SIZE;

    fn data(&self) -> T {
        self.data
    }
    fn storage(&self) -> &St {
        &self.storage
    }
}

/// A tuple of vertex types that an edge connects to.
pub trait VertexTuple: 'static + Send + Sync {
    const LEN: usize;
    type RefTuple<'a>;
    type DataTuple<S: LieScalar>;
    type StorageTuple<'a>;

    fn type_id_at(idx: usize) -> Option<std::any::TypeId>;
    fn optim_size_at(idx: usize) -> usize;
    fn downcast<'a>(v: &'a [&'a dyn VertexTrait]) -> Self::RefTuple<'a>;
    fn lift_data<S: LieScalar>(refs: &Self::RefTuple<'_>) -> Self::DataTuple<S>;
    fn storage<'a>(refs: &Self::RefTuple<'a>) -> Self::StorageTuple<'a>;
    fn perturb(data: &mut Self::DataTuple<Dual>, vi: usize, k: usize);
}

/// Compile-time marker tying a tuple type's arity to an edge's `V` const.
pub trait VertexArity<const V: usize> {}

#[macro_export]
macro_rules! impl_vertex_tuple {
    ($($idx:tt : $V:ident),+ ; $len:expr) => {
        impl<$($V),+> $crate::edges::vertex_tuple::VertexArity<$len> for ($($V,)+) {}

        impl<$($V: $crate::edges::vertex_tuple::VertexSpec),+> $crate::edges::vertex_tuple::VertexTuple for ($($V,)+) {
            const LEN: usize = $len;
            type RefTuple<'a> = ($(&'a $V,)+);
            type DataTuple<S: $crate::lie_types::scalar::LieScalar> = ($(<$V::Data as $crate::lie_types::lie::VertexDataFamily>::Of<S>,)+);
            type StorageTuple<'a> = ($(&'a $V::Storage,)+);

            fn type_id_at(idx: usize) -> Option<std::any::TypeId> {
                match idx {
                    $($idx => Some(std::any::TypeId::of::<$V>()),)+
                    _ => None,
                }
            }

            fn optim_size_at(idx: usize) -> usize {
                match idx {
                    $($idx => Some($V::OPTIM_SIZE),)+
                    _ => None,
                }
                .or_fatal(format!("vertex index {idx} out of range for {}-vertex edge", $len))
            }

            fn downcast<'a>(v: &'a [&'a dyn $crate::vertices::vertex::VertexTrait]) -> Self::RefTuple<'a> {
                if v.len() != $len {
                    $crate::utils::fatal(format!("edge expected {} vertices, got {}", $len, v.len()));
                }
                ($(
                    v[$idx].as_any().downcast_ref::<$V>().or_fatal(format!(
                        "edge expected {}", std::any::type_name::<$V>()
                    )),
                )+)
            }

            fn lift_data<S: $crate::lie_types::scalar::LieScalar>(refs: &Self::RefTuple<'_>) -> Self::DataTuple<S> {
                ($(
                    <$V::Data as $crate::lie_types::lie::VertexDataFamily>::lift::<S>(refs.$idx.data()),
                )+)
            }

            fn storage<'a>(refs: &Self::RefTuple<'a>) -> Self::StorageTuple<'a> {
                ($(refs.$idx.storage(),)+)
            }

            fn perturb(data: &mut Self::DataTuple<$crate::lie_types::scalar::Dual>, vi: usize, k: usize) {
                match vi {
                    $($idx => <$V::Data as $crate::lie_types::lie::VertexDataFamily>::perturb(k, &mut data.$idx),)+
                    _ => $crate::utils::fatal(format!("vertex index {vi} out of range for {}-vertex edge", $len)),
                }
            }
        }
    };
}

impl_vertex_tuple!(0: V0 ; 1);
impl_vertex_tuple!(0: V0, 1: V1 ; 2);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2 ; 3);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2, 3: V3 ; 4);

/// A residual formula written once over any scalar of the edge's vertex types.
pub trait TypedEdge<VertexTypes: VertexTuple> {
    fn eval<S: LieScalar>(
        &self,
        data: &VertexTypes::DataTuple<S>,
        storage: &VertexTypes::StorageTuple<'_>,
    ) -> na::DVector<S>;
}

/// Hand-written f64 Jacobian linearization for analytic edges.
pub trait AnalyticJacobian<VertexTypes: VertexTuple> {
    fn compute_jacobians_typed(
        &mut self,
        data: &VertexTypes::DataTuple<f64>,
        storage: &VertexTypes::StorageTuple<'_>,
    );
}

/// Generic Jacobian blocks by forward-mode dual numbers.
pub fn dual_jacobian<E, VertexTypes, const V: usize>(
    edge: &E,
    refs: &VertexTypes::RefTuple<'_>,
) -> [na::DMatrix<f64>; V]
where
    VertexTypes: VertexTuple,
    E: TypedEdge<VertexTypes>,
{
    let mut blocks: [na::DMatrix<f64>; V] = core::array::from_fn(|_| na::DMatrix::zeros(0, 0));
    let storage = VertexTypes::storage(refs);
    for (vi, block) in blocks.iter_mut().enumerate() {
        let dim = VertexTypes::optim_size_at(vi);
        for k in 0..dim {
            let mut data = VertexTypes::lift_data::<Dual>(refs);
            VertexTypes::perturb(&mut data, vi, k);
            let r = edge.eval::<Dual>(&data, &storage);
            if block.is_empty() {
                *block = na::DMatrix::zeros(r.len(), dim);
            }
            let eps = r.map(|d: Dual| d.eps);
            block.column_mut(k).copy_from(&eps);
        }
    }
    blocks
}
