use nalgebra as na;

use crate::lie_types::lie::{DMatrixViewF64Dyn, FromDMatrix, MatrixTrait, ToDMatrix};
use crate::utils::{OrFatal, fatal};

/// Container of per-vertex jacobian blocks, zero-initialized on construction.
pub trait JacobianTuple {
    fn new_empty() -> Self;
    /// The `idx`-th jacobian block. Panics if `idx` is out of range.
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_>;

    /// Replace the `idx`-th jacobian block from an owned f64 matrix.
    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>);
}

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

impl<T1> JacobianTuple for (T1,)
where
    T1: JacobianEntry,
{
    fn new_empty() -> Self {
        (T1::zeros(),)
    }
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        match idx {
            0 => Some(self.0.as_view()),
            _ => None,
        }
        .or_fatal(format!(
            "Called out of range in get_jacobian: {idx}, tuple has 1 block"
        ))
    }
    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            _ => fatal(format!(
                "Called out of range in set_jacobian: {idx}, tuple has 1 block"
            )),
        }
    }
}

impl<T1, T2> JacobianTuple for (T1, T2)
where
    T1: JacobianEntry,
    T2: JacobianEntry,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        match idx {
            0 => Some(self.0.as_view()),
            1 => Some(self.1.as_view()),
            _ => None,
        }
        .or_fatal(format!(
            "Called out of range in get_jacobian: {idx}, tuple has 2 blocks"
        ))
    }
    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            1 => self.1 = T2::from_dm(block.clone()),
            _ => fatal(format!(
                "Called out of range in set_jacobian: {idx}, tuple has 2 blocks"
            )),
        }
    }
}

impl<T1, T2, T3> JacobianTuple for (T1, T2, T3)
where
    T1: JacobianEntry,
    T2: JacobianEntry,
    T3: JacobianEntry,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros(), T3::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        match idx {
            0 => Some(self.0.as_view()),
            1 => Some(self.1.as_view()),
            2 => Some(self.2.as_view()),
            _ => None,
        }
        .or_fatal(format!(
            "Called out of range in get_jacobian: {idx}, tuple has 3 blocks"
        ))
    }
    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            1 => self.1 = T2::from_dm(block.clone()),
            2 => self.2 = T3::from_dm(block.clone()),
            _ => fatal(format!(
                "Called out of range in set_jacobian: {idx}, tuple has 3 blocks"
            )),
        }
    }
}

impl<T1, T2, T3, T4> JacobianTuple for (T1, T2, T3, T4)
where
    T1: JacobianEntry,
    T2: JacobianEntry,
    T3: JacobianEntry,
    T4: JacobianEntry,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros(), T3::zeros(), T4::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        match idx {
            0 => Some(self.0.as_view()),
            1 => Some(self.1.as_view()),
            2 => Some(self.2.as_view()),
            3 => Some(self.3.as_view()),
            _ => None,
        }
        .or_fatal(format!(
            "Called out of range in get_jacobian: {idx}, tuple has 4 blocks"
        ))
    }
    fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            1 => self.1 = T2::from_dm(block.clone()),
            2 => self.2 = T3::from_dm(block.clone()),
            3 => self.3 = T4::from_dm(block.clone()),
            _ => fatal(format!(
                "Called out of range in set_jacobian: {idx}, tuple has 4 blocks"
            )),
        }
    }
}
