#![allow(non_snake_case)]
#![allow(dead_code)]

use std::collections::LinkedList;
use std::ops::Add;
use std::ops::AddAssign;
use std::ops::Index;
use std::ops::IndexMut;
use std::ops::Mul;
use std::ops::MulAssign;
use std::ops::Neg;
use std::ops::Sub;

// Minimum matrix requirement trait
pub trait MatrixTraits<T>: std::fmt::Display {
    fn zeros() -> T;
}
// Minimum matrix requirement trait - square matrices
pub trait SqMatrixTraits<T> {
    fn identity() -> T;
    fn exp(&self) -> T;
    fn inv(&self) -> T;
    fn log(&self) -> T;
}

pub trait LieTypes
where
    Self: SqMatrixTraitsDispatch<Self::SqMatrixtype, Self::Xtype, Self::Thattype>,
{
    // X belongs in the manifold space SE(3) 4x4  // cursive M
    type Xtype;

    // X belongs in the tangent space space SE(3) 4x4 // cursive m
    type Thattype;

    // X belongs in the tangent space vector.
    // TSIZE must be its size
    type Ttype;
    type Compositiontype;
    type SqMatrixtype;
    const TSIZE: usize;

    // Type of point i.e. the object that the lie group
    // that implements this has an action
    type Pttype;
    type Ptarrtype;

    // Type of tsize x tsize. Used for adjoints
    // and also jacobians
    type Adjtype;

    // Type of the action jacobian ptsize x tsize
    type Appjtype;

    fn get(&self) -> Self::Ttype;
    fn set(&mut self, a: Self::Ttype);
    fn hat(a: &Self::Ttype) -> Self::Thattype;
    fn vee(a: &Self::Thattype) -> Self::Ttype;
}

pub trait CompositionTrait<M, J> {
    fn compose(a: &J, b: &J) -> J;
}
pub struct MultCompositionM {}

impl<T: LieTypes> CompositionTrait<MultCompositionM, T::Xtype> for T
where
    T::Xtype: for<'a> Mul<&'a T::Xtype, Output = T::Xtype> + Clone,
{
    fn compose(a: &T::Xtype, b: &T::Xtype) -> T::Xtype {
        a.clone() * b
    }
}

struct SumCompositionM {}
impl<T: LieTypes> CompositionTrait<SumCompositionM, T::Xtype> for T
where
    T::Xtype: Add<T::Xtype, Output = T::Xtype> + Clone,
{
    fn compose(a: &T::Xtype, b: &T::Xtype) -> T::Xtype {
        a.clone() + b.clone()
    }
}

pub trait SqMatrixTraitsDispatch<M, J, T> {
    fn inv(a: &J) -> J;
    fn log(a: &J) -> T;
    fn exp(a: &T) -> J;
}
pub struct NumericSq {}

impl<T: LieTypes> SqMatrixTraitsDispatch<NumericSq, T::Xtype, T::Thattype> for T
where
    T::Xtype: for<'a> Mul<&'a T::Xtype, Output = T::Xtype> + Clone,
    T::Xtype: MatrixTraits<T::Xtype> + SqMatrixTraits<T::Xtype>,
    T::Thattype: MatrixTraits<T::Thattype> + SqMatrixTraits<T::Thattype>,
    T::Xtype: From<T::Thattype>,
    T::Thattype: From<T::Xtype>,
{
    fn log(a: &T::Xtype) -> T::Thattype {
        a.log().into()
    }
    fn exp(a: &T::Thattype) -> T::Xtype {
        a.exp().into()
    }
    fn inv(a: &T::Xtype) -> T::Xtype {
        a.inv()
    }
}

pub trait LieCommon
where
    Self: LieTypes,
    Self::Adjtype: Index<(usize, usize), Output = f64>,
    Self::Adjtype: IndexMut<(usize, usize), Output = f64>,
    Self::Adjtype: MatrixTraits<Self::Adjtype>,
    //
    Self::Ptarrtype: Mul<Self::Xtype, Output = Self::Ptarrtype>,
    //
    Self::Thattype: Add<Self::Thattype, Output = Self::Thattype>,
    Self::Thattype: Copy,
    Self::Thattype: From<Self::Xtype>,
    Self::Thattype: MatrixTraits<Self::Thattype> + SqMatrixTraits<Self::Thattype>,
    Self::Thattype: Mul<Self::Pttype, Output = Self::Pttype>,
    Self::Thattype: Mul<Self::Thattype, Output = Self::Thattype>,
    Self::Thattype: Mul<Self::Xtype, Output = Self::Xtype>,
    //
    Self::Ttype: Index<(usize, usize), Output = f64>,
    Self::Ttype: IndexMut<(usize, usize), Output = f64>,
    Self::Ttype: MatrixTraits<Self::Ttype>,
    //
    Self::Xtype: Add<Self::Thattype, Output = Self::Xtype>,
    Self::Xtype: Add<Self::Xtype, Output = Self::Xtype>, // a = xtype1 + xtype2
    Self::Xtype: AddAssign<Self::Xtype>,                 // a =+ xtype2
    Self::Xtype: Copy,
    Self::Xtype: From<Self::Thattype>,
    Self::Xtype: MatrixTraits<Self::Xtype> + SqMatrixTraits<Self::Xtype>,
    Self::Xtype: Mul<Self::Pttype, Output = Self::Pttype>,
    Self::Xtype: Mul<Self::Thattype, Output = Self::Xtype>, //TODO review
    Self::Xtype: Mul<Self::Xtype, Output = Self::Xtype>,
    Self::Xtype: MulAssign,
    Self::Xtype: Neg<Output = Self::Xtype>,
    Self::Xtype: Sub<Self::Xtype, Output = Self::Xtype>,
    f64: Mul<Self::Xtype, Output = Self::Xtype>,
{
    fn apply(&self, _in_: Self::Pttype) -> Self::Pttype {
        unimplemented!();
        // <Self::Compositiontype>::compose(&Self::Exp(&self.get()), &_in_)
    }

    #[inline]
    fn exp(_in_: &Self::Thattype) -> Self::Xtype {
        _in_.exp().into()
    }

    // se puede generalizar
    fn Exp(in_: &Self::Ttype) -> Self::Xtype {
        <Self as SqMatrixTraitsDispatch<Self::SqMatrixtype, Self::Xtype, Self::Thattype>>::exp(
            &Self::hat(in_),
        )
    }
    #[inline]
    fn log(_in_: &Self::Xtype) -> Self::Thattype {
        SqMatrixTraits::<Self::Xtype>::log(_in_).into()
    }

    // se puede generalizar
    fn Log(_in_: &Self::Xtype) -> Self::Ttype {
        Self::vee(&<Self as SqMatrixTraitsDispatch<
            Self::SqMatrixtype,
            Self::Xtype,
            Self::Thattype,
        >>::log(_in_))
    }

    // se puede generalizar
    fn get_that(&self) -> Self::Thattype {
        Self::hat(&self.get())
    }

    // se puede generalizar
    fn get_x(&self) -> Self::Xtype {
        Self::Exp(&self.get())
    }

    // se puede generalizar
    fn get_t(&self) -> Self::Ttype {
        self.get()
    }

    // Eqn 25
    fn right_plus<T, Q>(x: &Self::Xtype, x_tau: &Self::Ttype) -> Self::Xtype
    where
        Self: LieTypes<Xtype = Q, Compositiontype = T>,
        Self: CompositionTrait<T, Q>,
    {
        <Self as CompositionTrait<T, Self::Xtype>>::compose(x, &Self::Exp(x_tau))
    }

    // Eqn 26
    fn right_minus<T, Q>(y: &Self::Xtype, x: &Self::Xtype) -> Self::Ttype
    where
        Self: LieTypes<Xtype = Q, Compositiontype = T>,
        Self: CompositionTrait<T, Q>,
    {
        <Self as CompositionTrait<T, Q>>::compose(y, y);
        Self::Log(&(x.inv() * *y))
    }

    // Eqn 27
    fn left_plus(eps_tau: &Self::Ttype, x: &Self::Xtype) -> Self::Xtype {
        Self::Exp(eps_tau) * *x
    }

    // Eqn 28
    fn left_minus(y: &Self::Xtype, x: &Self::Xtype) -> Self::Ttype {
        Self::Log(&(*y * x.inv()))
    }

    // Eqn ??
    fn adjoint_vee(&self, a: &Self::Ttype) -> Self::Ttype {
        let tau = Self::hat(a);
        let X = <Self as LieCommon>::exp(&self.get_that());

        Self::vee(&(X * tau * X.inv()).into())
    }

    // fn adjoint_m_at_x(&self) -> Self::Thattype {
    //     let tau = self.get_that();
    //     let X = Self::exp(&tau);
    //     (X * tau * X.inv()).into()
    // }

    // fn adjoint_matrix(&self) -> Self::Adjtype {
    //     let mut adj_ret: Self::Adjtype = Self::Adjtype::zeros();
    //
    //     for i in 0..Self::TSIZE {
    //         let mut v = Self::Ttype::zeros();
    //         v[(i, 0)] = 1.0;
    //         let v2 = self.adjoint_vee(&v);
    //
    //         for j in 0..Self::TSIZE {
    //             adj_ret[(i, j)] = v2[(j, 0)];
    //         }
    //     }
    //     adj_ret
    // }
    fn delta_update(&mut self, d: &Self::Ttype) {
        // A tutorial on SE(3) JL Blanco calls for this instead of Exp
        let approx_delta = Self::Thattype::identity() + Self::hat(d);
        // This could be Log of left_plus // TODO
        let a = Self::Log(&(self.get_x() * approx_delta));
        self.set(a);
    }
}

pub trait LieJacobianTrait: LieTypes {
    fn inv_jacobian(&self) -> <Self as LieTypes>::Adjtype;

    fn app_jacobian(&self, p: &<Self as LieTypes>::Pttype) -> <Self as LieTypes>::Appjtype;
    //TODO Review?  Add type?
    //fn app_jacobian_wrt_p(&self) -> <Self as LieTypes>::Appjtype;

    fn composition_jacobian(&self) -> <Self as LieTypes>::Adjtype;
    fn right_jacobian(&self) -> <Self as LieTypes>::Adjtype;
    fn left_jacobian(&self) -> <Self as LieTypes>::Adjtype;
}
