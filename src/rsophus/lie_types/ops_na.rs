use crate::rsophus::lie_types::lie::*;
extern crate nalgebra;
use crate::rsophus::lie_types::ops::*;
use crate::rsophus::na::types::*;
use nalgebra as na;

struct DimensionGuardRotation<const M: usize, const Q: usize>;
impl<const M: usize, const Q: usize> DimensionGuardRotation<M, Q> {
    const CHECK: () = assert!(
        Q == M + 1,
        "CompositionProductRotation is designed for Points padded with a 1 at the end e.g [x0, x1, x2, 1]. Your dimensions do not match"
    );
}

/// Implementation for `CompositionTrait` for multiplicative (rotation) groups
/// This is implemented for Points that are padded with a trailing 1.0 on the
/// last position
impl<T, const M: usize, const Q: usize> CompositionTrait<T> for CompositionProductRotation
where
    T: LieTrait<ManifoldT = OMatrixf<f64, M, M>, PointT = OVectorf<f64, Q>>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner * lhs.inner)
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        #[allow(clippy::let_unit_value)]
        let _ = DimensionGuardRotation::<M, Q>::CHECK;
        let mut pt = T::PointT::zeros();
        pt.fixed_view_mut::<M, 1>(0, 0)
            .copy_from(&(rhs.inner * lhs.inner.fixed_view::<M, 1>(0, 0)));
        //M is the last index on a 0 indexed Q = M +1 array
        pt[(M, 0)] = 1.0;
        pt.into()
    }
}

// use na::{Dyn, Matrix, OMatrix, U2, ViewStorage};
//
// #[test]
// fn test_fixed_om_to_dynamic_view() {
//     let fixed_om: OMatrix<f64, U2, U2> = na::OMatrix::<f64, U2, U2>::identity();
//     // let fixed_om: OMatrix<f64, 3, 3> = na::OMatrix::<f64, U2, U2>::identity();
//     // let view_ref: na::DMatrixView<f64> = fixed_om.as_view();
// }
