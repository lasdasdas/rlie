use nalgebra as na;

use crate::lie_types::matrix::{
    DMatrixViewF64Dyn, FromDMatrix, MatrixTrait, ToDMatrix, ToDMatrixMut,
};

/// Container of per-vertex jacobian blocks, zero-initialized on construction.
pub trait JacobianTuple {
    const LEN: usize;
    fn new_empty() -> Self;
    /// The `idx`-th jacobian block.
    ///
    /// # Panics
    ///
    /// Panics if `idx` is out of range for this tuple.
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_>;

    /// Fallible access to the `idx`-th jacobian block.
    ///
    /// Returns `None` when `idx` is out of range.
    fn try_get_jacobian(&self, idx: usize) -> Option<DMatrixViewF64Dyn<'_>>;

    /// Replace the `idx`-th jacobian block from an owned f64 matrix.
    ///
    /// # Panics
    ///
    /// Panics if `idx` is out of range for this tuple.
    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>);
}

/// Mutable fixed-size Jacobian block output for in-place autodiff writes.
pub trait JacobianTupleMut {
    const LEN: usize;

    /// Mutable column-major data and `(rows, cols)` shape of the `idx`-th block.
    ///
    /// # Panics
    ///
    /// Panics if `idx` is out of range for this tuple.
    fn get_jacobian_mut(&mut self, idx: usize) -> (&mut [f64], usize, usize);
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
    ($n:literal, $(($idx:tt, $T:ident)),+ $(,)?) => {
        impl<$($T),+> JacobianArity<$n> for ($($T,)+) {}

        impl<$($T: JacobianEntry),+> JacobianTuple for ($($T,)+) {
            const LEN: usize = $n;

            fn new_empty() -> Self {
                ($($T::zeros(),)+)
            }

            fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
                self.try_get_jacobian(idx).unwrap_or_else(|| {
                    panic!("Called out of range in get_jacobian: {idx}, tuple has {} blocks", $n)
                })
            }

            fn try_get_jacobian(&self, idx: usize) -> Option<DMatrixViewF64Dyn<'_>> {
                match idx {
                    $($idx => Some(self.$idx.as_view()),)+
                    _ => None,
                }
            }

            fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
                match idx {
                    $($idx => self.$idx = $T::from_dm(block.clone()),)+
                    _ => {
                        panic!("Called out of range in set_jacobian: {idx}, tuple has {} blocks", $n)
                    }
                }
            }
        }

        impl<$($T: ToDMatrixMut),+> JacobianTupleMut for ($($T,)+) {
            const LEN: usize = $n;

            fn get_jacobian_mut(&mut self, idx: usize) -> (&mut [f64], usize, usize) {
                match idx {
                    $($idx => (
                        self.$idx.as_f64_slice_mut(),
                        <$T as MatrixTrait>::nrows(),
                        <$T as MatrixTrait>::ncols(),
                    ),)+
                    _ => panic!(
                        "Called out of range in get_jacobian_mut: {idx}, tuple has {} blocks",
                        $n
                    ),
                }
            }
        }
    };
}

impl_jacobian_tuple!(1, (0, T1));
impl_jacobian_tuple!(2, (0, T1), (1, T2));
impl_jacobian_tuple!(3, (0, T1), (1, T2), (2, T3));
impl_jacobian_tuple!(4, (0, T1), (1, T2), (2, T3), (3, T4));

#[cfg(test)]
mod tests {
    use super::*;
    use na::DMatrix;

    #[derive(Clone, Debug)]
    struct MockBlock(DMatrix<f64>);

    impl MatrixTrait for MockBlock {
        fn nrows() -> usize {
            2
        }
        fn ncols() -> usize {
            3
        }
        fn zeros() -> Self {
            Self(DMatrix::zeros(2, 3))
        }
    }

    impl ToDMatrix for MockBlock {
        fn to_dm(&self) -> DMatrix<f64> {
            self.0.clone()
        }

        fn to_dmv(&self) -> DMatrixViewF64Dyn<'_> {
            self.0.as_view()
        }
    }

    impl FromDMatrix for MockBlock {
        fn from_dm(m: DMatrix<f64>) -> Self {
            Self(m)
        }

        fn from_dv(v: na::DVector<f64>) -> Self {
            Self(DMatrix::from_column_slice(2, 3, v.as_slice()))
        }
    }

    impl ToDMatrixMut for MockBlock {
        fn as_f64_slice_mut(&mut self) -> &mut [f64] {
            self.0.as_mut_slice()
        }
    }

    fn assert_block(j: DMatrixViewF64Dyn<'_>, rows: usize, cols: usize) {
        assert_eq!(j.nrows(), rows);
        assert_eq!(j.ncols(), cols);
    }

    #[test]
    fn jacobian_tuple_arities_1_to_4() {
        let mut j1: (MockBlock,) = JacobianTuple::new_empty();
        let mut j2: (MockBlock, MockBlock) = JacobianTuple::new_empty();
        let mut j3: (MockBlock, MockBlock, MockBlock) = JacobianTuple::new_empty();
        let mut j4: (MockBlock, MockBlock, MockBlock, MockBlock) = JacobianTuple::new_empty();

        assert_eq!(<(MockBlock,) as JacobianTuple>::LEN, 1);
        assert_eq!(<(MockBlock, MockBlock) as JacobianTuple>::LEN, 2);
        assert_eq!(<(MockBlock, MockBlock, MockBlock) as JacobianTuple>::LEN, 3);
        assert_eq!(
            <(MockBlock, MockBlock, MockBlock, MockBlock) as JacobianTuple>::LEN,
            4
        );

        let block = DMatrix::from_element(2, 3, 7.0);
        JacobianTuple::set_jacobian(&mut j1, 0, &block);
        JacobianTuple::set_jacobian(&mut j2, 1, &block);
        JacobianTuple::set_jacobian(&mut j3, 2, &block);
        JacobianTuple::set_jacobian(&mut j4, 3, &block);

        assert_block(JacobianTuple::get_jacobian(&j1, 0), 2, 3);
        assert_block(JacobianTuple::get_jacobian(&j2, 1), 2, 3);
        assert_block(JacobianTuple::get_jacobian(&j3, 2), 2, 3);
        assert_block(JacobianTuple::get_jacobian(&j4, 3), 2, 3);

        assert!(JacobianTuple::try_get_jacobian(&j1, 1).is_none());
        assert!(JacobianTuple::try_get_jacobian(&j2, 2).is_none());
        assert!(JacobianTuple::try_get_jacobian(&j3, 3).is_none());
        assert!(JacobianTuple::try_get_jacobian(&j4, 4).is_none());

        let (s1, r1, c1) = JacobianTupleMut::get_jacobian_mut(&mut j1, 0);
        let (s2, r2, c2) = JacobianTupleMut::get_jacobian_mut(&mut j2, 1);
        let (s3, r3, c3) = JacobianTupleMut::get_jacobian_mut(&mut j3, 2);
        let (s4, r4, c4) = JacobianTupleMut::get_jacobian_mut(&mut j4, 3);
        assert_eq!((s1.len(), r1, c1), (6, 2, 3));
        assert_eq!((s2.len(), r2, c2), (6, 2, 3));
        assert_eq!((s3.len(), r3, c3), (6, 2, 3));
        assert_eq!((s4.len(), r4, c4), (6, 2, 3));
        s1[0] = 3.0;
        s2[1] = 4.0;
        s3[2] = 5.0;
        s4[3] = 6.0;
        assert_eq!(JacobianTuple::get_jacobian(&j1, 0)[(0, 0)], 3.0);
        assert_eq!(JacobianTuple::get_jacobian(&j2, 1)[(1, 0)], 4.0);
        assert_eq!(JacobianTuple::get_jacobian(&j3, 2)[(0, 1)], 5.0);
        assert_eq!(JacobianTuple::get_jacobian(&j4, 3)[(1, 1)], 6.0);
    }
}
