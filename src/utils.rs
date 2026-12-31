use std::any::Any;
use std::time::Instant;

use crate::lie_types::matrix::DMatrixViewF64Dyn;

#[macro_export]
macro_rules! assert_matrices_approx_eq {
    ($matrix_a:expr, $matrix_b:expr, $threshold:expr) => {{
        let a = &$matrix_a;
        let b = &$matrix_b;
        let threshold = $threshold;

        if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
            panic!("Assertion failed: Matrices of different size \n\n",);
        } else {
            let mut are_equal = true;
            for r in 0..a.nrows() {
                for c in 0..a.ncols() {
                    if (a[(r, c)] - b[(r, c)]).abs() > threshold {
                        eprintln!("Matrices differ at ({}, {})", r, c,);
                        if (a.nrows() < 10 && a.ncols() < 10) {
                            eprintln!("Matrix 1 is:  {}", a);
                            eprintln!("Matrix 2 is:  {}", b);
                        }
                        are_equal = false;
                        break; // Exit inner loop
                    }
                }
                if !are_equal {
                    break; // Exit outer loop
                }
            }
            if !are_equal {
                panic!("Assertion failed: Matrices are not equal  \n\n",);
            }
            are_equal
        }
    }};
}

pub trait CastAsAny {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Concrete type name for diagnostics.
    fn type_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
}
impl<T: 'static> CastAsAny for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Downcast a vertex to a concrete type, returning `None` on mismatch.
///
/// This is a small internal helper used by typed vertex-tuple downcasting;
/// callers map `None` to [`crate::edges::vertex_tuple::VertexTupleError`].
pub(crate) fn try_downcast_vertex<T: 'static>(v: &dyn Any) -> Option<&T> {
    v.downcast_ref::<T>()
}

/// Minimal non-stdout timer for internal profiling hooks.
///
/// It intentionally does not print on drop and does not panic.
#[derive(Debug, Clone)]
pub(crate) struct Timer {
    t: Instant,
    _tag: &'static str,
}

impl Timer {
    pub(crate) fn new(tag: &'static str) -> Self {
        Self {
            t: Instant::now(),
            _tag: tag,
        }
    }

    pub(crate) fn now_and_reset(&mut self, _label: &str) {
        self.reset();
    }

    pub(crate) fn reset(&mut self) {
        self.t = Instant::now();
    }

    #[allow(dead_code)]
    pub(crate) fn elapsed(&self) -> std::time::Duration {
        self.t.elapsed()
    }
}

pub(crate) const INFO_SYMMETRY_REL_TOL: f64 = 1e-9;

#[inline]
pub(crate) fn is_symmetric_dmv(m: &DMatrixViewF64Dyn<'_>) -> bool {
    if m.nrows() != m.ncols() {
        return false;
    }
    for r in 0..m.nrows() {
        for c in (r + 1)..m.ncols() {
            let a = m[(r, c)];
            let b = m[(c, r)];
            let scale = a.abs().max(b.abs()).max(1.0);
            if (a - b).abs() > INFO_SYMMETRY_REL_TOL * scale {
                return false;
            }
        }
    }
    true
}
