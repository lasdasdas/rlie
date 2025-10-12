#![allow(dead_code)]
#![allow(non_snake_case)]
mod qq {
    // #![warn(
    //     clippy::all,
    //     clippy::pedantic,
    //     clippy::nursery,
    //     clippy::cargo,
    // )]

    extern crate nalgebra;
    use crate::py_create_interface;
    use crate::sophus_na::io::sophus_io::Iter;
    use crate::sophus_na::lie_types::core::*;
    use crate::sophus_na::lie_types::se2::SE2;
    use crate::sophus_na::lie_types::se3::SE3;
    use crate::sophus_na::lie_types::so3::SO3;
    use nalgebra as na;
    use numpy::ndarray::array;
    use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray2, ToPyArray};
    use paste::paste;
    use pyo3::exceptions::PyAssertionError;
    use pyo3::prelude::*;
    use std::ops::Deref;

    use pyo3::prelude::*;

    #[pyfunction]
    pub fn double(x: usize) -> usize {
        x * 2
    }

    /// This module is implemented in Rust.
    #[pymodule]
    pub fn my_extension(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(double, m)?)
    }

    #[pyclass]
    pub struct So3M(ManifoldW<SO3>);

    impl From<ManifoldW<SO3>> for So3M {
        fn from(t: ManifoldW<SO3>) -> Self {
            Self(t)
        }
    }

    #[pyclass]
    pub struct So3T(TangentW<SO3>);

    impl From<TangentW<SO3>> for So3T {
        fn from(t: TangentW<SO3>) -> Self {
            Self(t)
        }
    }

    #[pyclass]
    pub struct So3A(AlgebraW<SO3>);

    impl From<AlgebraW<SO3>> for So3A {
        fn from(t: AlgebraW<SO3>) -> Self {
            Self(t)
        }
    }

    impl Deref for So3T {
        type Target = TangentW<SO3>;

        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    #[pymethods]
    impl So3M {
        #[new]
        fn new(mat: PyReadonlyArray2<f64>) -> PyResult<Self> {
            let mat = mat.as_array();

            if mat.shape() != [3, 3] {
                return Err(PyAssertionError::new_err("Expected a 3x3 rotation matrix"));
            }

            let v = <SO3 as LieTrait>::ManifoldT::from_iterator(mat.into_iter().cloned());
            Ok(So3M(ManifoldW::<SO3>::new(v)))
        }

        #[getter]
        fn matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
            self.0.into_inner().to_pyarray(py)
        }

        pub fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
            self.0.into_inner().to_pyarray(py)
        }

        fn __repr__(&self) -> String {
            format!("{}\n", self.0.into_inner())
        }

        pub fn Log(&self) -> So3T {
            self.0.Log().into()
        }
        pub fn log(&self) -> So3A {
            self.0.log().into()
        }
    }

    #[macro_export]
    macro_rules! oneshot_py_wrapper {
        ($name: ident, $lie_t: ident, $wrapper_type:ident, $wrapper_under:ident) => {
            #[pyclass]
            pub struct $name($wrapper_type<$lie_t>);

            #[pymethods]
            impl $name {
                #[new]
                fn new(mat: PyReadonlyArray2<f64>) -> PyResult<Self> {
                    let mat = mat.as_array();

                    if mat.shape() != [3, 3] {
                        return Err(PyAssertionError::new_err("Expected a 3x3 rotation matrix"));
                    }

                    let v = <$lie_t as LieTrait>::$wrapper_under::from_iterator(
                        mat.into_iter().cloned(),
                    );
                    Ok($name($wrapper_type::<$lie_t>::new(v)))
                }
                fn __repr__(&self) -> String {
                    format!("{}\n", self.0.into_inner())
                }

                //
                // impl Deref for So3T {
                //     type Target = TangentW<SO3>;
                //
                //     fn deref(&self) -> &Self::Target {
                //         &self.0
                //     }
                // }
            }

            impl From<$wrapper_type<$lie_t>> for $name {
                fn from(t: AlgebraW<SO3>) -> Self {
                    Self(t)
                }
            }
        };
    }
    #[macro_export]
    #[pyclass]
    pub struct MM(usize);

    oneshot_py_wrapper!(SQ3, SO3, AlgebraW, AlgebraT);
    // impl SQ3 {}
    #[pymodule]
    fn pyrophus(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<SQ3>()?;

        macro_rules! pyrophus_interface {
            ($lie_t: ident) => {
                // $lie_t: underlying lie type for impl: e.g. SE3, SO3
                // Wrapper type: name of the type of the wrapper. e.g. Tangent, Manifold
                // Wrapper postfix: depending on the wrapper type: T, M ...
                paste! {
                    #[pymethods]
                    impl [<Py $lie_t M >]{
                        pub fn Log(&self) -> [<Py $lie_t T >] {
                            self.0.Log().into()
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
                        pub fn Exp(&self) -> [<Py $lie_t M >] {
                            self.0.Exp().into()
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

        macro_rules! pyrophus_export_type {
        ($lie_t: ident, $wrapper_type: ident, $wrapper_postfix: ident) => {
            // $lie_t: underlying lie type for impl: e.g. SE3, SO3
            // Wrapper type: name of the type of the wrapper. e.g. Tangent, Manifold
            // Wrapper postfix: depending on the wrapper type: T, M ...
                paste! {

                        #[pyclass]
                        pub struct [<Py $lie_t $wrapper_postfix >]([<$wrapper_type W>]<$lie_t>);
                        m.add_class::< [<Py $lie_t $wrapper_postfix >] >()?;

                        #[pymethods]
                        impl [<Py $lie_t $wrapper_postfix >] {

                            #[new]
                            fn new(mat: PyReadonlyArray2<f64>) -> PyResult<Self> {
                                let mat = mat.as_array();
                                // TODO check ranges

                                // if mat.shape() != [3, 3] {
                                //     return Err(PyAssertionError::new_err(
                                //         "Expected a 3x3 rotation matrix",
                                //     ));
                                // }

                                let v = <$lie_t as LieTrait>::[<$wrapper_type T>]::from_iterator(
                                    mat.into_iter().cloned(),
                                );
                                Ok(Self([<$wrapper_type W>]::<$lie_t>::new(v)))
                            }
                            fn __repr__(&self) -> String {
                                format!("{}\n", self.0.into_inner())
                            }
                        }

                        impl From<[<$wrapper_type W>]<$lie_t> > for [<Py $lie_t $wrapper_postfix >] {
                            fn from(t: [<$wrapper_type W>]<$lie_t>) -> Self {
                                Self(t)
                            }
                        }
                }
            };
        }
        macro_rules! pyrophus_export_lie {
            ($lie_type: ident) => {
                paste! {
                        pyrophus_export_type!($lie_type, Manifold , M);
                        pyrophus_export_type!($lie_type, Algebra , A);
                        pyrophus_export_type!($lie_type, Tangent , T);
                        pyrophus_export_type!($lie_type, Jacobian , J);

                        pyrophus_interface!($lie_type);


                }
            };
        }

        pyrophus_export_lie!(SO3);
        pyrophus_export_lie!(SE3);
        pyrophus_export_lie!(SE2);

        Ok(())
    }
}
