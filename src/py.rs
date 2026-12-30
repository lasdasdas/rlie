// PyO3 binding surface includes generated names / Rust-side helpers not all used internally.
#![allow(dead_code)]
#![allow(non_snake_case)]

use nalgebra as na;
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use paste::paste;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use pyo3::types::PyList;

use crate::edges::binary_lie_between::*;
use crate::edges::edge::EdgeEvaluateTrait;
use crate::lie_types::lie::*;
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::lie_types::so3::SO3;
use crate::vertices::vertex::{SE2Vertex, SE3Vertex, SO3Vertex, VertexTrait};
macro_rules! pyrophus_export_type {
        ($pymodule: ident, $lie_t: ident, $wrapper_type: ident, $wrapper_postfix: ident) => {
            // $lie_t: underlying lie type for impl: e.g. SE3, SO3
            // Wrapper type: name of the type of the wrapper. e.g. Tangent, Manifold
            // Wrapper postfix: depending on the wrapper type: T, M ...
            paste! {

                    #[pyclass]
                    pub struct [<Py $lie_t $wrapper_postfix >]([<$wrapper_type W>]<$lie_t>);
                    $pymodule.add_class::< [<Py $lie_t $wrapper_postfix >] >()?;

                    #[pymethods]
                    impl [<Py $lie_t $wrapper_postfix >] {
                        #[new]
                        fn new(obj: Bound<'_, PyAny>) -> PyResult<Self>{
                            let expected = <$lie_t as LieTrait>::[<$wrapper_type T>]::zeros();
                            let (er, ec) = (expected.nrows(), expected.ncols());
                            let expected_len = er * ec;
                            if let Ok(mat) = obj.extract::<PyReadonlyArray2<f64>>() {
                                let arr = mat.as_array();
                                let shape = arr.shape();
                                if shape.len() != 2 || shape[0] != er || shape[1] != ec {
                                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                        "expected shape ({er}, {ec}) (or length {expected_len}), got {:?}",
                                        shape
                                    )));
                                }
                                if arr.iter().any(|v| !v.is_finite()) {
                                    return Err(pyo3::exceptions::PyValueError::new_err(
                                        "input must contain only finite values",
                                    ));
                                }
                                let v = <$lie_t as LieTrait>::[<$wrapper_type T>]::from_row_iterator(arr.iter().cloned());
                                Ok(Self([<$wrapper_type W>]::<$lie_t>::new(v)))
                            } else if let Ok(mat) = obj.extract::<PyReadonlyArray1<f64>>() {
                                let arr = mat.as_array();
                                let shape = arr.shape();
                                if shape.len() != 1 || shape[0] != expected_len {
                                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                        "expected length {expected_len} (or shape ({er}, {ec})), got {:?}",
                                        shape
                                    )));
                                }
                                if arr.iter().any(|v| !v.is_finite()) {
                                    return Err(pyo3::exceptions::PyValueError::new_err(
                                        "input must contain only finite values",
                                    ));
                                }
                                let v = <$lie_t as LieTrait>::[<$wrapper_type T>]::from_row_iterator(arr.iter().cloned());
                                Ok(Self([<$wrapper_type W>]::<$lie_t>::new(v)))
                            } else {
                                Err(pyo3::exceptions::PyTypeError::new_err(
                                    "expected either a 1D or 2D numpy array of floats",
                                ))
                            }
                        }

                        fn __repr__(&self) -> String {
                            format!("{}\n", self.0.as_inner())
                        }

                        #[getter]
                        fn matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
                            self.0.as_inner().to_pyarray(py)
                        }

                        pub fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
                            self.0.as_inner().to_pyarray(py)
                        }
                    }

                    impl From<[<$wrapper_type W>]<$lie_t> > for [<Py $lie_t $wrapper_postfix >] {
                        fn from(t: [<$wrapper_type W>]<$lie_t>) -> Self {
                            Self(t)
                        }
                    }

                    impl From<[<Py $lie_t $wrapper_postfix >] > for [<$wrapper_type W>]<$lie_t> {
                        fn from(t: [<Py $lie_t $wrapper_postfix >]) -> Self {
                            t.0
                        }
                    }
            }
        };
    }

macro_rules! pyrophus_interface {
    ($lie_t: ident) => {
        // $lie_t: underlying lie type for impl: e.g. SE3, SO3
        paste! {
            #[pymethods]
            impl [<Py $lie_t M >]{
                pub fn llog(&self) -> [<Py $lie_t T >] {
                    self.0.llog().into()
                }
                pub fn log(&self) -> [<Py $lie_t A >] {
                    self.0.log().into()
                }
                pub fn adjoint(&self) -> [<Py $lie_t J >] {
                    self.0.adjoint().into()
                }
            }
            #[pymethods]
            impl [<Py $lie_t A >]{
                pub fn exp(&self) -> [<Py $lie_t M >] {
                    self.0.exp().into()
                }
                pub fn vee(&self) -> [<Py $lie_t T >] {
                    self.0.vee().into()
                }
            }
            #[pymethods]
            impl [<Py $lie_t T >]{
                pub fn eexp(&self) -> [<Py $lie_t M >] {
                    self.0.eexp().into()
                }
                pub fn hat(&self) -> [<Py $lie_t A >] {
                    self.0.hat().into()
                }
                pub fn left_jacobian(&self) -> [<Py $lie_t J >] {
                    self.0.left_jacobian().into()
                }
                pub fn right_jacobian(&self) -> [<Py $lie_t J >] {
                    self.0.right_jacobian().into()
                }
                pub fn right_jacobian_inv(&self) -> [<Py $lie_t J >] {
                    self.0.right_jacobian_inv().into()
                }
                pub fn left_jacobian_inv(&self) -> [<Py $lie_t J >] {
                    self.0.left_jacobian_inv().into()
                }
            }
        }
    };
}

macro_rules! pyrophus_export_lie {
    ($pymodule:ident, $lie_type: ident) => {
        paste! {
                pyrophus_export_type!($pymodule, $lie_type, Manifold , M);
                pyrophus_export_type!($pymodule, $lie_type, Algebra , A);
                pyrophus_export_type!($pymodule, $lie_type, Tangent , T);
                pyrophus_export_type!($pymodule, $lie_type, Jacobian , J);

                pyrophus_interface!($lie_type);


        }
    };
}

macro_rules! pyrophus_export_vertex {
    ($pymodule:ident, $vertex_type: ident, $lie_type: ident ) => {
        paste! {

                #[pyclass (extends = PyVertex)]
                pub struct [<Py $vertex_type >];
                $pymodule.add_class::< [<Py $vertex_type >] >()?;
                #[pymethods]
                impl [<Py $vertex_type >] {
                    #[new]
                    fn new(obj: Bound<'_, PyAny>) -> PyResult<(Self, PyVertex)> {
                        let expected = <$lie_type as LieTrait>::ManifoldT::zeros();
                        let (er, ec) = (expected.nrows(), expected.ncols());
                        let expected_len = er * ec;
                        let man: ManifoldW<$lie_type> = if let Ok(mat) = obj.extract::<PyReadonlyArray2<f64>>() {
                            let arr = mat.as_array();
                            let shape = arr.shape();
                            if shape.len() != 2 || shape[0] != er || shape[1] != ec {
                                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                    "expected shape ({er}, {ec}) (or length {expected_len}), got {:?}",
                                    shape
                                )));
                            }
                            if arr.iter().any(|v| !v.is_finite()) {
                                return Err(pyo3::exceptions::PyValueError::new_err(
                                    "input must contain only finite values",
                                ));
                            }
                            <$lie_type as LieTrait>::ManifoldT::from_row_iterator(arr.iter().cloned()).into()
                        } else if let Ok(mat) = obj.extract::<PyReadonlyArray1<f64>>() {
                            let arr = mat.as_array();
                            let shape = arr.shape();
                            if shape.len() != 1 || shape[0] != expected_len {
                                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                    "expected length {expected_len} (or shape ({er}, {ec})), got {:?}",
                                    shape
                                )));
                            }
                            if arr.iter().any(|v| !v.is_finite()) {
                                return Err(pyo3::exceptions::PyValueError::new_err(
                                    "input must contain only finite values",
                                ));
                            }
                            <$lie_type as LieTrait>::ManifoldT::from_row_iterator(arr.iter().cloned()).into()
                        } else {
                            return Err(pyo3::exceptions::PyTypeError::new_err(
                                "expected either a 1D or 2D numpy array of floats",
                            ));
                        };

                        let e = $vertex_type::new(man, true);
                        let b = Box::<$vertex_type>::new(e.clone());
                        let pyv = PyVertex { inner: b };
                        Ok((Self, pyv))
                    }
                }
            }
    };
}

macro_rules! pyrophus_export_edge {
    ($pymodule:ident, $edge_type: ident, $lie_type: ident) => {
        paste! {

            #[pyclass]
            pub struct [<Py $edge_type >]($edge_type );
            $pymodule.add_class::< [<Py $edge_type >] >()?;

            #[pymethods]
            impl [<Py $edge_type >] {
            #[new]
            fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
                let expected = <$lie_type as LieTrait>::ManifoldT::zeros();
                let (er, ec) = (expected.nrows(), expected.ncols());
                let expected_len = er * ec;
                let v: ManifoldW<$lie_type> = if let Ok(mat) = obj.extract::<PyReadonlyArray2<f64>>() {
                    let arr = mat.as_array();
                    let shape = arr.shape();
                    if shape.len() != 2 || shape[0] != er || shape[1] != ec {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "expected shape ({er}, {ec}) (or length {expected_len}), got {:?}",
                            shape
                        )));
                    }
                    if arr.iter().any(|v| !v.is_finite()) {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "input must contain only finite values",
                        ));
                    }
                    <$lie_type as LieTrait>::ManifoldT::from_row_iterator(arr.iter().cloned()).into()
                } else if let Ok(mat) = obj.extract::<PyReadonlyArray1<f64>>() {
                    let arr = mat.as_array();
                    let shape = arr.shape();
                    if shape.len() != 1 || shape[0] != expected_len {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "expected length {expected_len} (or shape ({er}, {ec})), got {:?}",
                            shape
                        )));
                    }
                    if arr.iter().any(|v| !v.is_finite()) {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "input must contain only finite values",
                        ));
                    }
                    <$lie_type as LieTrait>::ManifoldT::from_row_iterator(arr.iter().cloned()).into()
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "expected either a 1D or 2D numpy array of floats",
                    ));
                };

                let i = <$lie_type as LieTrait>::JacobianT::identity();
                let edge = <$edge_type>::try_new_raw(v, [0; 2], i)
                    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
                Ok(Self(edge))
            }

            // pub fn get_jacobians<'py>(
            //     &self,
            //     vertices: &Bound<'py, PyList>,
            //     py: Python<'py>,
            // ) -> PyResult<Bound<'py, PyList>>
            //     {
            //     let mut py_vertex_refs: Vec<PyRef<'py, PyVertex>> = Vec::new();
            //
            //     for item in vertices.iter() {
            //         let py_any: &Bound<'py, PyAny> = &item;
            //         let py_vertex: PyRef<'py, PyVertex> = py_any.extract()?;
            //         py_vertex_refs.push(py_vertex);
            //     }
            //
            //     let rust_vertices: Vec<&dyn VertexTrait> = py_vertex_refs
            //         .iter()
            //         .map(|v| v.get_ref() as &dyn VertexTrait)
            //         .collect();
            //
            //     // let ret: Vec<na::DMatrix<f64>> = self.0.get_jacobian(&rust_vertices);
            //     let vertices_size = EdgeTrait::get_vertices_size(&self.0);
            //
            //     let ret = 0..vertices_size.iter(|i| EdgeTrait::get_jacobian(&self.0, i ).clone()).collect();
            //
            //     let py_arrays = ret.iter().map(|mat| mat.to_pyarray(py));
            //
            //     PyList::new(py, py_arrays)
            //
            // }

            pub fn get_residual<'py>(
                &self,
                vertices: &Bound<'py, PyList>,
                py: Python<'py>,
            ) ->  PyResult<Bound<'py, PyArray2<f64>>>{
                let mut py_vertex_refs: Vec<PyRef<'py, PyVertex>> = Vec::new();

                for item in vertices.iter() {
                    let py_any: &Bound<'py, PyAny> = &item;
                    let py_vertex: PyRef<'py, PyVertex> = py_any.extract()?;
                    py_vertex_refs.push(py_vertex);
                }

                let rust_vertices: Vec<&dyn VertexTrait> = py_vertex_refs
                    .iter()
                    .map(|v| v.get_ref() as &dyn VertexTrait)
                    .collect();

                let ret: na::DVector<f64> = self
                    .0
                    .try_get_residual(&rust_vertices)
                    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
                let py_array = ret.to_pyarray(py);

                Ok(py_array)
            }
            }
        };
    };
}
#[pyclass(subclass)]
pub struct PyVertex {
    inner: Box<dyn VertexTrait + Send + Sync>,
}

impl PyVertex {
    fn get_ref(&self) -> &(dyn VertexTrait + Send + Sync) {
        &*self.inner
    }
}

#[pymodule]
fn rsophus(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVertex>()?;

    pyrophus_export_lie!(m, SO3);
    pyrophus_export_lie!(m, SE3);
    pyrophus_export_lie!(m, SE2);

    pyrophus_export_vertex!(m, SE3Vertex, SE3);
    pyrophus_export_vertex!(m, SO3Vertex, SO3);
    pyrophus_export_vertex!(m, SE2Vertex, SE2);

    pyrophus_export_edge!(m, BetweenSE3EdgeAnalytic, SE3);
    pyrophus_export_edge!(m, BetweenSE2EdgeAnalytic, SE2);

    Ok(())
}
