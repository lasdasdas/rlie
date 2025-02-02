#![allow(non_snake_case)]
#![allow(dead_code)]

extern crate num_traits;
extern crate typenum;
use std::marker::Sized;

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
    fn exp(self) -> T;
    fn inv(self) -> T;
    fn log(self) -> T;
}

pub trait LieTypes
where
    Self::Xtype: MulAssign,
    Self::Thattype: Add<Self::Thattype, Output = Self::Thattype>,
    Self::Thattype: Copy,
    Self::Thattype: From<Self::Xtype>,
    Self::Thattype: MatrixTraits<Self::Thattype> + SqMatrixTraits<Self::Thattype>,
    Self::Thattype: Mul<Self::Pttype, Output = Self::Pttype>,
    Self::Thattype: Mul<Self::Thattype, Output = Self::Thattype>,
    Self::Thattype: Mul<Self::Xtype, Output = Self::Xtype>,

    Self::Xtype: Add<Self::Xtype, Output = Self::Xtype>,
    Self::Xtype: AddAssign<Self::Xtype>,
    Self::Xtype: Copy,
    Self::Xtype: From<Self::Thattype>,
    Self::Xtype: MatrixTraits<Self::Xtype> + SqMatrixTraits<Self::Xtype>,
    Self::Xtype: Mul<Self::Pttype, Output = Self::Pttype>,
    Self::Xtype: Mul<Self::Thattype, Output = Self::Xtype>,
    Self::Xtype: Mul<Self::Xtype, Output = Self::Xtype>,
    Self::Xtype: Neg<Output = Self::Xtype>,
    Self::Xtype: Sub<Self::Xtype, Output = Self::Xtype>,

    Self::Ttype: MatrixTraits<Self::Ttype>,
    Self::Ttype: Index<(usize, usize), Output = f64>,
    Self::Ttype: IndexMut<(usize, usize), Output = f64>,

    Self::Adjtype: MatrixTraits<Self::Adjtype>,
    Self::Adjtype: Index<(usize, usize), Output = f64>,
    Self::Adjtype: IndexMut<(usize, usize), Output = f64>,
{
    // X belongs in the manifold space SE(3) 4x4  // cursive M
    type Xtype;

    // X belongs in the tangent space space SE(3) 4x4 // cursive m
    type Thattype;

    // X belongs in the tangent space SE(3) R6
    type Ttype;
    type Pttype;

    type Adjtype;

    fn get(&self) -> Self::Ttype;
    fn set(&mut self, a: Self::Ttype) -> ();
    fn hat(a: Self::Ttype) -> Self::Thattype;
    fn vee(a: Self::Thattype) -> Self::Ttype;
}

pub trait LieCommon<const N: usize, const M: usize>: LieTypes
where
    f64: Mul<Self::Xtype, Output = Self::Xtype>,
{
    fn apply(&mut self, _in_: Self::Pttype) -> Self::Pttype {
        return Self::Exp(self.get()) * _in_;
    }

    fn apply2<T>(&mut self, _in_: T) -> T
    where Self::Xtype: Mul<T, Output = T>,
    {
        return Self::Exp(self.get()) * _in_;
    }

    fn exp(_in_: Self::Thattype) -> Self::Xtype {
        return _in_.exp().into();
    }

    fn Exp(in_: Self::Ttype) -> Self::Xtype {
        return Self::exp(Self::hat(in_)).into();
    }

    fn log(_in_: Self::Xtype) -> Self::Thattype {
        return SqMatrixTraits::<Self::Xtype>::log(_in_).into();
    }

    fn Log(_in_: Self::Xtype) -> Self::Ttype {
        return Self::vee(SqMatrixTraits::<Self::Xtype>::log(_in_).into());
    }

    fn get_that(&self) -> Self::Thattype {
        return Self::hat(self.get());
    }

    fn get_x(&self) -> Self::Xtype {
        return Self::exp(Self::hat(self.get()));
    }

    fn get_t(&self) -> Self::Ttype {
        return self.get();
    }

    // Eqn 25
    fn right_plus(x: Self::Xtype, x_tau: Self::Ttype) -> Self::Xtype {
        return x * Self::Exp(x_tau);
    }

    // Eqn 26
    fn right_minus(y: Self::Xtype, x: Self::Xtype) -> Self::Ttype {
        return Self::Log(x.inv() * y);
    }

    // Eqn 27
    fn left_plus(eps_tau: Self::Ttype, x: Self::Xtype) -> Self::Xtype {
        return Self::Exp(eps_tau) * x;
    }

    // Eqn 28
    fn left_minus(y: Self::Xtype, x: Self::Xtype) -> Self::Ttype {
        return Self::Log(y * x.inv());
    }

    // Eqn ??
    fn adjoint_vee(&self, a: Self::Ttype) -> Self::Ttype {
        let tau = Self::hat(a);
        let X = Self::exp(self.get_that());

        return Self::vee((X * tau * X.inv()).into());
    }

    fn adjoint_m_at_x(&self) -> Self::Thattype {
        let tau = self.get_that();
        let X = Self::exp(tau);
        return (X * tau * X.inv()).into();
    }

    fn adjoint_matrix(&self) -> Self::Adjtype {
        let mut adj_ret: Self::Adjtype = Self::Adjtype::zeros();

        for i in 0..M {
            let mut v = Self::Ttype::zeros();
            v[(i, 0)] = 1.0;
            let v2 = self.adjoint_vee(v);

            for j in 0..M {
                adj_ret[(i, j)] = v2[(j, 0)];
            }
        }
        return adj_ret;
    }
}

