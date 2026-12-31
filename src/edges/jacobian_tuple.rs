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

impl<T1> JacobianArity<1> for (T1,) {}

impl<T1: JacobianEntry> JacobianTuple for (T1,) {
    const LEN: usize = 1;

    fn new_empty() -> Self {
        (T1::zeros(),)
    }

    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        self.try_get_jacobian(idx).unwrap_or_else(|| {
            panic!("Called out of range in get_jacobian: {idx}, tuple has 1 blocks")
        })
    }

    fn try_get_jacobian(&self, idx: usize) -> Option<DMatrixViewF64Dyn<'_>> {
        match idx {
            0 => Some(self.0.as_view()),
            _ => None,
        }
    }

    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            _ => panic!("Called out of range in set_jacobian: {idx}, tuple has 1 blocks"),
        }
    }
}

impl<T1: ToDMatrixMut> JacobianTupleMut for (T1,) {
    const LEN: usize = 1;

    fn get_jacobian_mut(&mut self, idx: usize) -> (&mut [f64], usize, usize) {
        match idx {
            0 => (
                self.0.as_f64_slice_mut(),
                <T1 as MatrixTrait>::nrows(),
                <T1 as MatrixTrait>::ncols(),
            ),
            _ => panic!("Called out of range in get_jacobian_mut: {idx}, tuple has 1 blocks"),
        }
    }
}

impl<T1, T2> JacobianArity<2> for (T1, T2) {}

impl<T1: JacobianEntry, T2: JacobianEntry> JacobianTuple for (T1, T2) {
    const LEN: usize = 2;

    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros())
    }

    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        self.try_get_jacobian(idx).unwrap_or_else(|| {
            panic!("Called out of range in get_jacobian: {idx}, tuple has 2 blocks")
        })
    }

    fn try_get_jacobian(&self, idx: usize) -> Option<DMatrixViewF64Dyn<'_>> {
        match idx {
            0 => Some(self.0.as_view()),
            1 => Some(self.1.as_view()),
            _ => None,
        }
    }

    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            1 => self.1 = T2::from_dm(block.clone()),
            _ => panic!("Called out of range in set_jacobian: {idx}, tuple has 2 blocks"),
        }
    }
}

impl<T1: ToDMatrixMut, T2: ToDMatrixMut> JacobianTupleMut for (T1, T2) {
    const LEN: usize = 2;

    fn get_jacobian_mut(&mut self, idx: usize) -> (&mut [f64], usize, usize) {
        match idx {
            0 => (
                self.0.as_f64_slice_mut(),
                <T1 as MatrixTrait>::nrows(),
                <T1 as MatrixTrait>::ncols(),
            ),
            1 => (
                self.1.as_f64_slice_mut(),
                <T2 as MatrixTrait>::nrows(),
                <T2 as MatrixTrait>::ncols(),
            ),
            _ => panic!("Called out of range in get_jacobian_mut: {idx}, tuple has 2 blocks"),
        }
    }
}

impl<T1, T2, T3> JacobianArity<3> for (T1, T2, T3) {}

impl<T1: JacobianEntry, T2: JacobianEntry, T3: JacobianEntry> JacobianTuple for (T1, T2, T3) {
    const LEN: usize = 3;

    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros(), T3::zeros())
    }

    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        self.try_get_jacobian(idx).unwrap_or_else(|| {
            panic!("Called out of range in get_jacobian: {idx}, tuple has 3 blocks")
        })
    }

    fn try_get_jacobian(&self, idx: usize) -> Option<DMatrixViewF64Dyn<'_>> {
        match idx {
            0 => Some(self.0.as_view()),
            1 => Some(self.1.as_view()),
            2 => Some(self.2.as_view()),
            _ => None,
        }
    }

    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            1 => self.1 = T2::from_dm(block.clone()),
            2 => self.2 = T3::from_dm(block.clone()),
            _ => panic!("Called out of range in set_jacobian: {idx}, tuple has 3 blocks"),
        }
    }
}

impl<T1: ToDMatrixMut, T2: ToDMatrixMut, T3: ToDMatrixMut> JacobianTupleMut for (T1, T2, T3) {
    const LEN: usize = 3;

    fn get_jacobian_mut(&mut self, idx: usize) -> (&mut [f64], usize, usize) {
        match idx {
            0 => (
                self.0.as_f64_slice_mut(),
                <T1 as MatrixTrait>::nrows(),
                <T1 as MatrixTrait>::ncols(),
            ),
            1 => (
                self.1.as_f64_slice_mut(),
                <T2 as MatrixTrait>::nrows(),
                <T2 as MatrixTrait>::ncols(),
            ),
            2 => (
                self.2.as_f64_slice_mut(),
                <T3 as MatrixTrait>::nrows(),
                <T3 as MatrixTrait>::ncols(),
            ),
            _ => panic!("Called out of range in get_jacobian_mut: {idx}, tuple has 3 blocks"),
        }
    }
}

impl<T1, T2, T3, T4> JacobianArity<4> for (T1, T2, T3, T4) {}

impl<T1: JacobianEntry, T2: JacobianEntry, T3: JacobianEntry, T4: JacobianEntry> JacobianTuple
    for (T1, T2, T3, T4)
{
    const LEN: usize = 4;

    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros(), T3::zeros(), T4::zeros())
    }

    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        self.try_get_jacobian(idx).unwrap_or_else(|| {
            panic!("Called out of range in get_jacobian: {idx}, tuple has 4 blocks")
        })
    }

    fn try_get_jacobian(&self, idx: usize) -> Option<DMatrixViewF64Dyn<'_>> {
        match idx {
            0 => Some(self.0.as_view()),
            1 => Some(self.1.as_view()),
            2 => Some(self.2.as_view()),
            3 => Some(self.3.as_view()),
            _ => None,
        }
    }

    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            1 => self.1 = T2::from_dm(block.clone()),
            2 => self.2 = T3::from_dm(block.clone()),
            3 => self.3 = T4::from_dm(block.clone()),
            _ => panic!("Called out of range in set_jacobian: {idx}, tuple has 4 blocks"),
        }
    }
}

impl<T1: ToDMatrixMut, T2: ToDMatrixMut, T3: ToDMatrixMut, T4: ToDMatrixMut> JacobianTupleMut
    for (T1, T2, T3, T4)
{
    const LEN: usize = 4;

    fn get_jacobian_mut(&mut self, idx: usize) -> (&mut [f64], usize, usize) {
        match idx {
            0 => (
                self.0.as_f64_slice_mut(),
                <T1 as MatrixTrait>::nrows(),
                <T1 as MatrixTrait>::ncols(),
            ),
            1 => (
                self.1.as_f64_slice_mut(),
                <T2 as MatrixTrait>::nrows(),
                <T2 as MatrixTrait>::ncols(),
            ),
            2 => (
                self.2.as_f64_slice_mut(),
                <T3 as MatrixTrait>::nrows(),
                <T3 as MatrixTrait>::ncols(),
            ),
            3 => (
                self.3.as_f64_slice_mut(),
                <T4 as MatrixTrait>::nrows(),
                <T4 as MatrixTrait>::ncols(),
            ),
            _ => panic!("Called out of range in get_jacobian_mut: {idx}, tuple has 4 blocks"),
        }
    }
}
