#![allow(dead_code)]

use nalgebra as na;

/// Tolerance policy: a value is close when
/// `abs_diff <= atol + rtol * abs_expected.max(1.0)`.
fn tolerance_limit(expected: f64, atol: f64, rtol: f64) -> f64 {
    atol + rtol * expected.abs().max(1.0)
}

fn is_close(got: f64, expected: f64, atol: f64, rtol: f64) -> bool {
    (got - expected).abs() <= tolerance_limit(expected, atol, rtol)
}

fn format_small_matrix(m: &na::DMatrix<f64>) -> String {
    const MAX_ELEMS: usize = 144;
    if m.len() <= MAX_ELEMS {
        format!("{m}")
    } else {
        format!("<{}x{} matrix omitted>", m.nrows(), m.ncols())
    }
}

/// Asserts two scalars are close under `abs_diff <= atol + rtol * abs_expected.max(1.0)`.
///
/// # Panics
///
/// Panics when the values differ beyond the tolerance.
pub fn assert_scalar_close(label: &str, got: f64, expected: f64, atol: f64, rtol: f64) {
    let diff = (got - expected).abs();
    let limit = tolerance_limit(expected, atol, rtol);
    assert!(
        diff <= limit,
        "{label}: scalar mismatch\n  got: {got}\n  expected: {expected}\n  abs_diff: {diff}\n  limit: {limit} (atol={atol}, rtol={rtol})"
    );
}

/// Asserts two vectors are close elementwise.
///
/// # Panics
///
/// Panics on shape mismatch or when any element differs beyond tolerance.
pub fn assert_vector_close(
    label: &str,
    got: &na::DVectorView<'_, f64>,
    expected: &na::DVectorView<'_, f64>,
    atol: f64,
    rtol: f64,
) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: shape mismatch\n  got len: {}\n  expected len: {}",
        got.len(),
        expected.len()
    );
    let mut max_diff = 0.0f64;
    let mut max_idx = 0usize;
    let mut first: Option<(usize, f64, f64, f64, f64)> = None;
    for i in 0..got.len() {
        let g = got[i];
        let e = expected[i];
        let diff = (g - e).abs();
        if diff > max_diff {
            max_diff = diff;
            max_idx = i;
        }
        if first.is_none() && !is_close(g, e, atol, rtol) {
            first = Some((i, g, e, diff, tolerance_limit(e, atol, rtol)));
        }
    }
    if let Some((i, g, e, diff, limit)) = first {
        panic!(
            "{label}: vector mismatch\n  shape: {}\n  first mismatch index: {i}\n  got[{i}]: {g}\n  expected[{i}]: {e}\n  abs_diff: {diff}\n  limit: {limit} (atol={atol}, rtol={rtol})\n  max_diff: {max_diff} at index {max_idx}",
            got.len()
        );
    }
}

/// Asserts two matrices are close elementwise.
///
/// Diagnostics include label, shape, first mismatching index/value, max diff,
/// and small-matrix contents when practical.
///
/// # Panics
///
/// Panics on shape mismatch or when any element differs beyond tolerance.
pub fn assert_matrix_close(
    label: &str,
    got: &na::DMatrixView<'_, f64>,
    expected: &na::DMatrixView<'_, f64>,
    atol: f64,
    rtol: f64,
) {
    assert_eq!(
        got.shape(),
        expected.shape(),
        "{label}: shape mismatch\n  got: {:?}\n  expected: {:?}",
        got.shape(),
        expected.shape()
    );
    let mut max_diff = 0.0f64;
    let mut max_idx = (0usize, 0usize);
    let mut first: Option<(usize, usize, f64, f64, f64, f64)> = None;
    for r in 0..got.nrows() {
        for c in 0..got.ncols() {
            let g = got[(r, c)];
            let e = expected[(r, c)];
            let diff = (g - e).abs();
            if diff > max_diff {
                max_diff = diff;
                max_idx = (r, c);
            }
            if first.is_none() && !is_close(g, e, atol, rtol) {
                first = Some((r, c, g, e, diff, tolerance_limit(e, atol, rtol)));
            }
        }
    }
    if let Some((r, c, g, e, diff, limit)) = first {
        let got_owned = got.clone_owned();
        let expected_owned = expected.clone_owned();
        panic!(
            "{label}: matrix mismatch\n  shape: {:?}\n  first mismatch: ({r}, {c})\n  got[{r},{c}]: {g}\n  expected[{r},{c}]: {e}\n  abs_diff: {diff}\n  limit: {limit} (atol={atol}, rtol={rtol})\n  max_diff: {max_diff} at ({}, {})\n  got:\n{}\n  expected:\n{}",
            got.shape(),
            max_idx.0,
            max_idx.1,
            format_small_matrix(&got_owned),
            format_small_matrix(&expected_owned),
        );
    }
}

/// Asserts two Jacobian/block sequences are close elementwise.
///
/// # Panics
///
/// Panics on block-count/shape mismatch or when any element differs beyond tolerance.
pub fn assert_blocks_close(
    label: &str,
    got: &[na::DMatrix<f64>],
    expected: &[na::DMatrix<f64>],
    atol: f64,
    rtol: f64,
) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: block count mismatch\n  got: {}\n  expected: {}",
        got.len(),
        expected.len()
    );
    for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_matrix_close(
            &format!("{label} block {i}"),
            &g.as_view(),
            &e.as_view(),
            atol,
            rtol,
        );
    }
}
