use crate::na::types::*;
use nalgebra as na;
use std::time::SystemTime;

use std::any::Any;

#[macro_export]
macro_rules! py_create_interface {
    ($name: ident, $wrapper_type: ident, $type: ident) => {
        #[pyclass]
        pub struct $name {
            inner: $wrapper_type<$type>,
        }
        #[pymethods]
        impl $name {
            #[new]
            pub fn new(data: $type) -> Self {
                Self {
                    inner: $wrapper_type { inner: data },
                }
            }
        }
    };
}

#[macro_export]
macro_rules! assert_non_zero {
    ($matrix:expr) => {{
        let mut all_zero = true;
        for x in $matrix.iter() {
            if *x != 0.0 {
                all_zero = false;
                break;
            }
        }
        if all_zero {
            panic!("Assertion failed: matrix is zero!\nMatrix:\n{}", $matrix);
        }
    }};
}

#[macro_export]
#[cfg(debug_assertions)]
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
#[macro_export]
#[cfg(not(debug_assertions))]
macro_rules! assert_matrices_approx_eq {
    ($matrix_a:expr, $matrix_b:expr, $threshold:expr) => {{}};
}

#[macro_export]
#[cfg(debug_assertions)]
macro_rules! assert_no_nan {
    ($matrix:expr) => {{
        let mat_ref = &$matrix;
        let contains_nan = mat_ref.iter().any(|&x| x.is_nan());

        if contains_nan {
            panic!(
                "Assertion failed: Matrix '{}' has NaN values \n{}\n",
                stringify!($matrix),
                mat_ref
            );
        }
    }};
}

#[macro_export]
#[cfg(not(debug_assertions))]
macro_rules! assert_no_nan {
    ($matrix:expr) => {{}};
}

#[macro_export]
#[cfg(debug_assertions)]
macro_rules! assert_is_symetric_d {
    ($m:expr) => {{
        assert!(($m - $m.transpose()).norm() < 1e-4);
    }};
}

#[macro_export]
#[cfg(not(debug_assertions))]
macro_rules! assert_is_symetric_d {
    ($matrix:expr) => {{}};
}

pub trait CastAsAny {
    fn as_any(&self) -> &dyn Any;

    /// Concrete type name for diagnostics.
    fn type_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
}
impl<T: 'static> CastAsAny for T {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A vertex of the wrong type was passed to an edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexCastError {
    pub expected: &'static str,
}

impl std::fmt::Display for VertexCastError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "expected a vertex of type {}", self.expected)
    }
}

impl std::error::Error for VertexCastError {}

/// Downcast a vertex, reporting the expected type instead of panicking.
pub fn try_downcast_vertex<T: 'static>(v: &dyn Any) -> Result<&T, VertexCastError> {
    v.downcast_ref::<T>().ok_or(VertexCastError {
        expected: std::any::type_name::<T>(),
    })
}

pub(crate) struct SillyTimer {
    t: std::time::Duration,
    tag: String,
}
fn timers_enabled() -> bool {
    std::env::var_os("RSOPHUS_TIMERS").is_some()
}

impl SillyTimer {
    pub fn new(tag_in: &str) -> Self {
        SillyTimer {
            t: SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap(),
            tag: tag_in.to_string(),
        }
    }

    pub fn now(&self, tag_in: &str) {
        let t2 = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        if timers_enabled() {
            println!(
                "Timer: {} in tag {} : {:.4} ms",
                self.tag,
                tag_in,
                (t2 - self.t).as_micros() as f64 / 1000.0
            );
        }
    }
    pub fn now_and_reset(&mut self, tag_in: &str) {
        self.now(tag_in);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.t = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
    }
}

impl Drop for SillyTimer {
    // Required method
    fn drop(&mut self) {
        let t2 = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        if timers_enabled() {
            println!(
                "Timer: {} in : {:.4} ms",
                self.tag,
                (t2 - self.t).as_micros() as f64 / 1000.0
            );
        }
    }
}

#[inline(always)]
pub fn smatrix_to_dmatrix<T: na::Scalar, const R: usize, const C: usize>(
    smatrix: &OMatrixf<T, R, C>,
) -> na::DMatrix<T> {
    na::DMatrix::<T>::from_iterator(R, C, smatrix.iter().cloned())
}

#[inline(always)]
pub fn svec_to_dvec<T: na::Scalar, const R: usize>(svec: &OVectorf<T, R>) -> na::DVector<T> {
    na::DVector::<T>::from_iterator(R, svec.iter().cloned())
}

#[inline(always)]
pub fn is_symetric<const R: usize>(m: &OMatrixf<f64, R, R>) -> bool {
    (m - m.transpose()).norm() < 1e-4
}
#[inline(always)]
pub(crate) fn is_symetric_dmv(m: &crate::lie_types::matrix::DMatrixViewF64Dyn<'_>) -> bool {
    if m.nrows() != m.ncols() {
        return false;
    }
    for r in 0..m.nrows() {
        for c in (r + 1)..m.ncols() {
            if (m[(r, c)] - m[(c, r)]).abs() >= 1e-4 {
                return false;
            }
        }
    }
    true
}

#[inline(always)]
pub fn eq<const R: usize, const C: usize>(
    m1: OMatrixf<f64, R, C>,
    m2: OMatrixf<f64, R, C>,
    eps: f64,
) -> bool {
    m1.iter().zip(m2.iter()).all(|(a, b)| (*a - *b).abs() < eps)
}
