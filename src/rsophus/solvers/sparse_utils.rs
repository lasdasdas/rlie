#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::error::Error;
use std::path::Path;

use image::{ImageBuffer, Rgb, RgbImage};
use rand::Rng;

use faer::sparse::SparseColMat;
use faer::sparse::SparseColMatRef;

/// .
///
/// # Panics
///
/// Panics if any check fails
pub fn assert_sparsecolmat_equal(a: &SparseColMat<usize, f64>, b: &SparseColMat<usize, f64>) {
    // 1. Check dimensions
    assert_eq!(
        a.nrows(),
        b.nrows(),
        // "Row count mismatch: {} != {}",
        // a.nrows(),
        // b.nrows()
    );
    assert_eq!(
        a.ncols(),
        b.ncols(),
        // "Column count mismatch: {} != {}",
        // a.ncols(),
        // b.ncols()
    );

    // 2. Check column pointers
    assert_eq!(
        a.col_ptr(),
        b.col_ptr(),
        // "Column pointers differ:\n{:?}\n!=\n{:?}",
        // a.col_ptr(),
        // b.col_ptr()
    );

    // 3. Check row indices
    assert!(
        a.row_idx() == b.row_idx(),
        "check failed" // "Values differ:\n{:?}\n!=\n{:?}",
                       // "Row indices differ:\n{:?}\n!=\n{:?}",
                       // a.row_idx(),
                       // b.row_idx()
    );

    // 4. Check values
    assert_eq!(
        a.val(),
        b.val(),
        "check failed" // "Values differ:\n{:?}\n!=\n{:?}",
                       // a.val(),
                       // b.val()
    );
}
#[must_use]
pub fn is_lower_triangular(mat: &SparseColMat<usize, f64>) -> bool {
    let ncols = mat.ncols();
    let col_ptrs = mat.col_ptr();
    let row_indices = mat.row_idx();

    for j in 0..ncols {
        let start = col_ptrs[j];
        let end = col_ptrs[j + 1];

        for &i in &row_indices[start..end] {
            if i < j {
                return false;
            }
        }
    }

    true
}

#[must_use]
pub fn is_upper_triangular(mat: &SparseColMat<usize, f64>) -> bool {
    let ncols = mat.ncols();
    let col_ptrs = mat.col_ptr();
    let row_indices = mat.row_idx();

    for j in 0..ncols {
        let start = col_ptrs[j];
        let end = col_ptrs[j + 1];

        for &i in &row_indices[start..end] {
            if i > j {
                return false;
            }
        }
    }

    true
}

pub fn print_sparse_mat(matrix: &SparseColMat<usize, f64>) {
    for t in matrix.triplet_iter() {
        println!("r:{} c:{} -> {}", t.row, t.col, t.val);
    }
}

fn generate_random_rgb() -> Rgb<u8> {
    let mut rng = rand::rng();
    let r: u8 = rng.random_range(0..=255);
    let g: u8 = rng.random_range(0..=255);
    let b: u8 = rng.random_range(0..=255);
    Rgb([r, g, b])
}

// This function is a test
#[allow(warnings)]
pub fn sparse_matrix_to_sparsity_map(
    matrix: SparseColMatRef<'_, usize, f64>,
    path: impl AsRef<Path>,
) -> Result<(), Box<dyn Error>> {
    let rows = matrix.nrows();
    let cols = matrix.ncols();

    let width = cols as u32;
    let height = rows as u32;

    let mut img: RgbImage = ImageBuffer::from_fn(width, height, |_, _| Rgb([255, 255, 255]));

    for trip in matrix.triplet_iter() {
        // Black pixel for non-zero entries: R=0, G=0, B=0

        let color = generate_random_rgb();
        let x = trip.col as u32;
        let y = trip.row as u32;

        if x < width && y < height {
            img.put_pixel(x, y, color);
        }
    }

    img.save(path)?;

    Ok(())
}
