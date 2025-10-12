extern crate nalgebra;

mod nalgebra_lie;
// mod sophus;

pub mod sophus_na;
// #[pyo3::pymodule]
// mod pyo3_example {
//     use crate::sophus_na::lie_types::core::*;
//     use crate::sophus_na::lie_types::so3::SO3;
//     use pyo3::prelude::*;
//
//     /// Formats the sum of two numbers as string.
//     #[pyfunction]
//     fn sum_as_string(a: usize, b: usize) -> PyResult<String> {
//         Ok((a + b).to_string())
//     }
//     use crate::sophus_na::py::*;
//     /// This module is implemented in Rust.
//
//     #[pyclass]
//     pub struct So3M(ManifoldW<SO3>);
//
//     #[pyclass]
//     pub struct So3W(ManifoldW<SO3>);
// }

// Re-export the SE2 type from the sophus_na module
// pub use self::sophus_na::lie_types::se2::SE2;
