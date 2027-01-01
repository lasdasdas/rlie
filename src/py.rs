//! Python binding surface (`pymodule` feature).
//!
//! Scope: Lie-group / Jacobian experimentation and parity testing.
//! This is not a full SLAM Python API (no Graph/solver/g2o bindings).
// PyO3 binding surface includes generated names / Rust-side helpers not all used internally.
#![allow(dead_code)]
#![allow(non_snake_case)]

use nalgebra as na;
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::PyClassInitializer;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use pyo3::types::PyList;

fn extract_fixed_matrix_rows(obj: &Bound<'_, PyAny>, er: usize, ec: usize) -> PyResult<Vec<f64>> {
    let expected_len = er * ec;
    if let Ok(mat) = obj.extract::<PyReadonlyArray2<f64>>() {
        let arr = mat.as_array();
        let shape = arr.shape();
        if shape.len() != 2 || shape[0] != er || shape[1] != ec {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected shape ({er}, {ec}) (or length {expected_len}), got {shape:?}"
            )));
        }
        if arr.iter().any(|v| !v.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "input must contain only finite values",
            ));
        }
        Ok(arr.iter().copied().collect())
    } else if let Ok(mat) = obj.extract::<PyReadonlyArray1<f64>>() {
        let arr = mat.as_array();
        let shape = arr.shape();
        if shape.len() != 1 || shape[0] != expected_len {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected length {expected_len} (or shape ({er}, {ec})), got {shape:?}"
            )));
        }
        if arr.iter().any(|v| !v.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "input must contain only finite values",
            ));
        }
        Ok(arr.iter().copied().collect())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "expected either a 1D or 2D numpy array of floats",
        ))
    }
}

use crate::edges::edge::EdgeEvaluateTrait;
use crate::edges::impls::binary_lie_between::*;
use crate::lie_types::groups::se2::SE2;
use crate::lie_types::groups::se3::SE3;
use crate::lie_types::groups::so3::SO3;
use crate::lie_types::lie::*;
use crate::vertices::vertex::{
    BoxedVertex, GraphVertex, SE2Vertex, SE3Vertex, SO3Vertex, VertexTrait,
};

// --- SO3 wrappers ---

#[pyclass]
pub struct PySO3M(ManifoldW<SO3>);

#[pymethods]
impl PySO3M {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SO3 as LieTrait>::ManifoldT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SO3 as LieTrait>::ManifoldT::from_row_iterator(data);
        Ok(Self(ManifoldW::<SO3>::new(v)))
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

impl From<ManifoldW<SO3>> for PySO3M {
    fn from(t: ManifoldW<SO3>) -> Self {
        Self(t)
    }
}

impl From<PySO3M> for ManifoldW<SO3> {
    fn from(t: PySO3M) -> Self {
        t.0
    }
}

#[pyclass]
pub struct PySO3A(AlgebraW<SO3>);

#[pymethods]
impl PySO3A {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SO3 as LieTrait>::AlgebraT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SO3 as LieTrait>::AlgebraT::from_row_iterator(data);
        Ok(Self(AlgebraW::<SO3>::new(v)))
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

impl From<AlgebraW<SO3>> for PySO3A {
    fn from(t: AlgebraW<SO3>) -> Self {
        Self(t)
    }
}

impl From<PySO3A> for AlgebraW<SO3> {
    fn from(t: PySO3A) -> Self {
        t.0
    }
}

#[pyclass]
pub struct PySO3T(TangentW<SO3>);

#[pymethods]
impl PySO3T {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SO3 as LieTrait>::TangentT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SO3 as LieTrait>::TangentT::from_row_iterator(data);
        Ok(Self(TangentW::<SO3>::new(v)))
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

impl From<TangentW<SO3>> for PySO3T {
    fn from(t: TangentW<SO3>) -> Self {
        Self(t)
    }
}

impl From<PySO3T> for TangentW<SO3> {
    fn from(t: PySO3T) -> Self {
        t.0
    }
}

#[pyclass]
pub struct PySO3J(JacobianW<SO3>);

#[pymethods]
impl PySO3J {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SO3 as LieTrait>::JacobianT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SO3 as LieTrait>::JacobianT::from_row_iterator(data);
        Ok(Self(JacobianW::<SO3>::new(v)))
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

impl From<JacobianW<SO3>> for PySO3J {
    fn from(t: JacobianW<SO3>) -> Self {
        Self(t)
    }
}

impl From<PySO3J> for JacobianW<SO3> {
    fn from(t: PySO3J) -> Self {
        t.0
    }
}

#[pymethods]
impl PySO3M {
    pub fn llog(&self) -> PySO3T {
        self.0.llog().into()
    }
    pub fn log(&self) -> PySO3A {
        self.0.log().into()
    }
    pub fn adjoint(&self) -> PySO3J {
        self.0.adjoint().into()
    }
}

#[pymethods]
impl PySO3A {
    pub fn exp(&self) -> PySO3M {
        self.0.exp().into()
    }
    pub fn vee(&self) -> PySO3T {
        self.0.vee().into()
    }
}

#[pymethods]
impl PySO3T {
    pub fn eexp(&self) -> PySO3M {
        self.0.eexp().into()
    }
    pub fn hat(&self) -> PySO3A {
        self.0.hat().into()
    }
    pub fn left_jacobian(&self) -> PySO3J {
        self.0.left_jacobian().into()
    }
    pub fn right_jacobian(&self) -> PySO3J {
        self.0.right_jacobian().into()
    }
    pub fn right_jacobian_inv(&self) -> PySO3J {
        self.0.right_jacobian_inv().into()
    }
    pub fn left_jacobian_inv(&self) -> PySO3J {
        self.0.left_jacobian_inv().into()
    }
}

// --- SE3 wrappers ---

#[pyclass]
pub struct PySE3M(ManifoldW<SE3>);

#[pymethods]
impl PySE3M {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE3 as LieTrait>::ManifoldT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SE3 as LieTrait>::ManifoldT::from_row_iterator(data);
        Ok(Self(ManifoldW::<SE3>::new(v)))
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

impl From<ManifoldW<SE3>> for PySE3M {
    fn from(t: ManifoldW<SE3>) -> Self {
        Self(t)
    }
}

impl From<PySE3M> for ManifoldW<SE3> {
    fn from(t: PySE3M) -> Self {
        t.0
    }
}

#[pyclass]
pub struct PySE3A(AlgebraW<SE3>);

#[pymethods]
impl PySE3A {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE3 as LieTrait>::AlgebraT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SE3 as LieTrait>::AlgebraT::from_row_iterator(data);
        Ok(Self(AlgebraW::<SE3>::new(v)))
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

impl From<AlgebraW<SE3>> for PySE3A {
    fn from(t: AlgebraW<SE3>) -> Self {
        Self(t)
    }
}

impl From<PySE3A> for AlgebraW<SE3> {
    fn from(t: PySE3A) -> Self {
        t.0
    }
}

#[pyclass]
pub struct PySE3T(TangentW<SE3>);

#[pymethods]
impl PySE3T {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE3 as LieTrait>::TangentT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SE3 as LieTrait>::TangentT::from_row_iterator(data);
        Ok(Self(TangentW::<SE3>::new(v)))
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

impl From<TangentW<SE3>> for PySE3T {
    fn from(t: TangentW<SE3>) -> Self {
        Self(t)
    }
}

impl From<PySE3T> for TangentW<SE3> {
    fn from(t: PySE3T) -> Self {
        t.0
    }
}

#[pyclass]
pub struct PySE3J(JacobianW<SE3>);

#[pymethods]
impl PySE3J {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE3 as LieTrait>::JacobianT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SE3 as LieTrait>::JacobianT::from_row_iterator(data);
        Ok(Self(JacobianW::<SE3>::new(v)))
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

impl From<JacobianW<SE3>> for PySE3J {
    fn from(t: JacobianW<SE3>) -> Self {
        Self(t)
    }
}

impl From<PySE3J> for JacobianW<SE3> {
    fn from(t: PySE3J) -> Self {
        t.0
    }
}

#[pymethods]
impl PySE3M {
    pub fn llog(&self) -> PySE3T {
        self.0.llog().into()
    }
    pub fn log(&self) -> PySE3A {
        self.0.log().into()
    }
    pub fn adjoint(&self) -> PySE3J {
        self.0.adjoint().into()
    }
}

#[pymethods]
impl PySE3A {
    pub fn exp(&self) -> PySE3M {
        self.0.exp().into()
    }
    pub fn vee(&self) -> PySE3T {
        self.0.vee().into()
    }
}

#[pymethods]
impl PySE3T {
    pub fn eexp(&self) -> PySE3M {
        self.0.eexp().into()
    }
    pub fn hat(&self) -> PySE3A {
        self.0.hat().into()
    }
    pub fn left_jacobian(&self) -> PySE3J {
        self.0.left_jacobian().into()
    }
    pub fn right_jacobian(&self) -> PySE3J {
        self.0.right_jacobian().into()
    }
    pub fn right_jacobian_inv(&self) -> PySE3J {
        self.0.right_jacobian_inv().into()
    }
    pub fn left_jacobian_inv(&self) -> PySE3J {
        self.0.left_jacobian_inv().into()
    }
}

// --- SE2 wrappers ---

#[pyclass]
pub struct PySE2M(ManifoldW<SE2>);

#[pymethods]
impl PySE2M {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE2 as LieTrait>::ManifoldT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SE2 as LieTrait>::ManifoldT::from_row_iterator(data);
        Ok(Self(ManifoldW::<SE2>::new(v)))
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

impl From<ManifoldW<SE2>> for PySE2M {
    fn from(t: ManifoldW<SE2>) -> Self {
        Self(t)
    }
}

impl From<PySE2M> for ManifoldW<SE2> {
    fn from(t: PySE2M) -> Self {
        t.0
    }
}

#[pyclass]
pub struct PySE2A(AlgebraW<SE2>);

#[pymethods]
impl PySE2A {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE2 as LieTrait>::AlgebraT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SE2 as LieTrait>::AlgebraT::from_row_iterator(data);
        Ok(Self(AlgebraW::<SE2>::new(v)))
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

impl From<AlgebraW<SE2>> for PySE2A {
    fn from(t: AlgebraW<SE2>) -> Self {
        Self(t)
    }
}

impl From<PySE2A> for AlgebraW<SE2> {
    fn from(t: PySE2A) -> Self {
        t.0
    }
}

#[pyclass]
pub struct PySE2T(TangentW<SE2>);

#[pymethods]
impl PySE2T {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE2 as LieTrait>::TangentT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SE2 as LieTrait>::TangentT::from_row_iterator(data);
        Ok(Self(TangentW::<SE2>::new(v)))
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

impl From<TangentW<SE2>> for PySE2T {
    fn from(t: TangentW<SE2>) -> Self {
        Self(t)
    }
}

impl From<PySE2T> for TangentW<SE2> {
    fn from(t: PySE2T) -> Self {
        t.0
    }
}

#[pyclass]
pub struct PySE2J(JacobianW<SE2>);

#[pymethods]
impl PySE2J {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE2 as LieTrait>::JacobianT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = <SE2 as LieTrait>::JacobianT::from_row_iterator(data);
        Ok(Self(JacobianW::<SE2>::new(v)))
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

impl From<JacobianW<SE2>> for PySE2J {
    fn from(t: JacobianW<SE2>) -> Self {
        Self(t)
    }
}

impl From<PySE2J> for JacobianW<SE2> {
    fn from(t: PySE2J) -> Self {
        t.0
    }
}

#[pymethods]
impl PySE2M {
    pub fn llog(&self) -> PySE2T {
        self.0.llog().into()
    }
    pub fn log(&self) -> PySE2A {
        self.0.log().into()
    }
    pub fn adjoint(&self) -> PySE2J {
        self.0.adjoint().into()
    }
}

#[pymethods]
impl PySE2A {
    pub fn exp(&self) -> PySE2M {
        self.0.exp().into()
    }
    pub fn vee(&self) -> PySE2T {
        self.0.vee().into()
    }
}

#[pymethods]
impl PySE2T {
    pub fn eexp(&self) -> PySE2M {
        self.0.eexp().into()
    }
    pub fn hat(&self) -> PySE2A {
        self.0.hat().into()
    }
    pub fn left_jacobian(&self) -> PySE2J {
        self.0.left_jacobian().into()
    }
    pub fn right_jacobian(&self) -> PySE2J {
        self.0.right_jacobian().into()
    }
    pub fn right_jacobian_inv(&self) -> PySE2J {
        self.0.right_jacobian_inv().into()
    }
    pub fn left_jacobian_inv(&self) -> PySE2J {
        self.0.left_jacobian_inv().into()
    }
}

#[pyclass(subclass)]
pub struct PyVertex {
    inner: BoxedVertex,
}

impl PyVertex {
    fn get_ref(&self) -> &dyn GraphVertex {
        &*self.inner
    }
}

#[pyclass(extends = PyVertex)]
pub struct PySE3Vertex;

#[pymethods]
impl PySE3Vertex {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
        let expected = <SE3 as LieTrait>::ManifoldT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let man = ManifoldW::<SE3>::new(<SE3 as LieTrait>::ManifoldT::from_row_iterator(data));

        let e = SE3Vertex::new(man, true);
        let b = Box::<SE3Vertex>::new(e.clone());
        let pyv = PyVertex { inner: b };
        Ok(PyClassInitializer::from(pyv).add_subclass(Self))
    }
}

#[pyclass(extends = PyVertex)]
pub struct PySO3Vertex;

#[pymethods]
impl PySO3Vertex {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
        let expected = <SO3 as LieTrait>::ManifoldT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let man = ManifoldW::<SO3>::new(<SO3 as LieTrait>::ManifoldT::from_row_iterator(data));

        let e = SO3Vertex::new(man, true);
        let b = Box::<SO3Vertex>::new(e.clone());
        let pyv = PyVertex { inner: b };
        Ok(PyClassInitializer::from(pyv).add_subclass(Self))
    }
}

#[pyclass(extends = PyVertex)]
pub struct PySE2Vertex;

#[pymethods]
impl PySE2Vertex {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
        let expected = <SE2 as LieTrait>::ManifoldT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let man = ManifoldW::<SE2>::new(<SE2 as LieTrait>::ManifoldT::from_row_iterator(data));

        let e = SE2Vertex::new(man, true);
        let b = Box::<SE2Vertex>::new(e.clone());
        let pyv = PyVertex { inner: b };
        Ok(PyClassInitializer::from(pyv).add_subclass(Self))
    }
}

#[pyclass]
pub struct PyBetweenSE3EdgeAnalytic(BetweenSE3EdgeAnalytic);

#[pymethods]
impl PyBetweenSE3EdgeAnalytic {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE3 as LieTrait>::ManifoldT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = ManifoldW::<SE3>::new(<SE3 as LieTrait>::ManifoldT::from_row_iterator(data));

        let i = <SE3 as LieTrait>::JacobianT::identity();
        let edge = <BetweenSE3EdgeAnalytic>::try_new_raw(v, [0; 2], i)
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
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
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

#[pyclass]
pub struct PyBetweenSE2EdgeAnalytic(BetweenSE2EdgeAnalytic);

#[pymethods]
impl PyBetweenSE2EdgeAnalytic {
    #[new]
    fn new(obj: Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = <SE2 as LieTrait>::ManifoldT::zeros();
        let (er, ec) = (expected.nrows(), expected.ncols());
        let data = extract_fixed_matrix_rows(&obj, er, ec)?;
        let v = ManifoldW::<SE2>::new(<SE2 as LieTrait>::ManifoldT::from_row_iterator(data));

        let i = <SE2 as LieTrait>::JacobianT::identity();
        let edge = <BetweenSE2EdgeAnalytic>::try_new_raw(v, [0; 2], i)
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
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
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

#[pymodule]
fn rlie(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVertex>()?;

    m.add_class::<PySO3M>()?;
    m.add_class::<PySO3A>()?;
    m.add_class::<PySO3T>()?;
    m.add_class::<PySO3J>()?;
    m.add_class::<PySE3M>()?;
    m.add_class::<PySE3A>()?;
    m.add_class::<PySE3T>()?;
    m.add_class::<PySE3J>()?;
    m.add_class::<PySE2M>()?;
    m.add_class::<PySE2A>()?;
    m.add_class::<PySE2T>()?;
    m.add_class::<PySE2J>()?;

    m.add_class::<PySE3Vertex>()?;
    m.add_class::<PySO3Vertex>()?;
    m.add_class::<PySE2Vertex>()?;

    m.add_class::<PyBetweenSE3EdgeAnalytic>()?;
    m.add_class::<PyBetweenSE2EdgeAnalytic>()?;

    Ok(())
}
