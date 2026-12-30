use nalgebra as na;

use crate::lie_types::matrix::{DMatrixViewF64Dyn, FromDMatrix, MatrixTrait, ToDMatrix};

/// Container of per-vertex jacobian blocks, zero-initialized on construction.
pub trait JacobianTuple {
    const LEN: usize;
    fn new_empty() -> Self;
    /// The `idx`-th jacobian block. Panics if `idx` is out of range.
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_>;

    /// Fallible access to the `idx`-th jacobian block.
    ///
    /// # Errors
    ///
    /// Returns `Err(expected_arity)` when `idx` is out of range.
    fn try_get_jacobian(&self, idx: usize) -> Result<DMatrixViewF64Dyn<'_>, usize>;

    /// Replace the `idx`-th jacobian block from an owned f64 matrix.
    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>);
}

/// Compile-time marker tying a tuple type's arity to an edge's `V` const.
pub trait JacobianArity<const V: usize> {}

/// A fixed-size f64 Jacobian block stored in an edge's jacobian tuple.
pub trait JacobianEntry: ToDMatrix + FromDMatrix + MatrixTrait {
    /// Borrow the cached f64 block as a dynamic view (zero copy).
    fn as_view(&self) -> DMatrixViewF64Dyn<'_>;
}

impl<T> JacobianEntry for T
where
    T: ToDMatrix + FromDMatrix + MatrixTrait,
{
    fn as_view(&self) -> DMatrixViewF64Dyn<'_> {
        self.to_dmv()
    }
}

macro_rules! impl_jacobian_tuple {
    ($len:expr; $($idx:tt : $T:ident),+) => {
        impl<$($T),+> $crate::edges::jacobian_tuple::JacobianArity<$len> for ($($T,)+) {}

        impl<$($T: JacobianEntry),+> JacobianTuple for ($($T,)+) {
            const LEN: usize = $len;

            fn new_empty() -> Self {
                ($($T::zeros(),)+)
            }

            fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
                self.try_get_jacobian(idx).unwrap_or_else(|expected| {
                    panic!("Called out of range in get_jacobian: {idx}, tuple has {expected} blocks")
                })
            }

            fn try_get_jacobian(&self, idx: usize) -> Result<DMatrixViewF64Dyn<'_>, usize> {
                match idx {
                    $($idx => Ok(self.$idx.as_view()),)+
                    _ => Err($len),
                }
            }

            fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
                match idx {
                    $($idx => self.$idx = $T::from_dm(block.clone()),)+
                    _ => panic!(
                        "Called out of range in set_jacobian: {idx}, tuple has {} blocks",
                        $len
                    ),
                }
            }
        }
    };
}

impl_jacobian_tuple!(1; 0: T1);
impl_jacobian_tuple!(2; 0: T1, 1: T2);
impl_jacobian_tuple!(3; 0: T1, 1: T2, 2: T3);
impl_jacobian_tuple!(4; 0: T1, 1: T2, 2: T3, 3: T4);
impl_jacobian_tuple!(5; 0: T1, 1: T2, 2: T3, 3: T4, 4: T5);
impl_jacobian_tuple!(6; 0: T1, 1: T2, 2: T3, 3: T4, 4: T5, 5: T6);
impl_jacobian_tuple!(7; 0: T1, 1: T2, 2: T3, 3: T4, 4: T5, 5: T6, 6: T7);
impl_jacobian_tuple!(8; 0: T1, 1: T2, 2: T3, 3: T4, 4: T5, 5: T6, 6: T7, 7: T8);
