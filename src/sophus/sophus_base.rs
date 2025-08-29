#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(unused_variables)]

use std::ops::Add;
use std::ops::Mul;

// Minimum matrix requirement trait
pub trait MatrixTraits<T>: std::fmt::Display {
    fn zeros() -> T;
}

pub trait LieTypes
where
    Self: SqMatrixTrait<Self::SqMatrixtype, Self::Xtype, Self::Thattype>,
    Self: CompositionTrait<Self::Compositiontype, Self::Xtype>,
    Self: PtCompositionTrait<Self::Ptcompositiontype, Self::Xtype, Self::Pttype>,
{
    const USIZE: usize;

    const EPS: f64 = 1e-5;
    // X belongs in the manifold space
    type Xtype;

    // That  belongs in the manifold space
    type Thattype;

    // X belongs in the tangent space vector.
    type Ttype;
    // What implementation do we need for operations?
    type Ptcompositiontype;
    type Compositiontype;
    type SqMatrixtype;

    // Type of point i.e. the object that the lie group
    // that implements this has an action on
    type Pttype;
    type Ptarrtype;

    //TODO maybe move to Jacobian traits
    //Adjoint size
    type Adjtype;

    // Type of the action jacobian ptsize x tsize
    type Appjtype;

    fn get_x(&self) -> Self::Xtype;
    // TODO: Rename to set_x
    fn hat(a: &Self::Ttype) -> Self::Thattype;
    fn vee(a: &Self::Thattype) -> Self::Ttype;
    fn inverse(&self) -> Self;
    fn from_x(a: &Self::Xtype) -> Self;

    fn into_iterator(self) -> impl Iterator<Item = f64>;
    fn from_iterator(i: &[f64]) -> Self;
}

pub trait PtCompositionTrait<M, J, T> {
    fn pt_compose(a: &J, pt: &T) -> T;
}

pub struct PtCompostitionSOM {}
impl<T: LieTypes> PtCompositionTrait<PtCompostitionSOM, T::Xtype, T::Pttype> for T
where
    T::Xtype: for<'a> Mul<&'a T::Pttype, Output = T::Pttype> + Clone,
{
    fn pt_compose(a: &T::Xtype, b: &T::Pttype) -> T::Pttype {
        a.clone() * b
    }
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

pub trait SqMatrixTrait<M, J, T> {
    fn identity() -> J;
    fn inv(a: &J) -> J;
    fn log(a: &J) -> T;
    fn exp(a: &T) -> J;
}

pub trait LieCommon
where
    Self: LieTypes,
    Self::Xtype: std::fmt::Display,
    Self::Ttype: std::fmt::Display,
{
    fn apply(&self, pt: &Self::Pttype) -> Self::Pttype {
        // <Self::Compositiontype>::compose(&Self::Exp(&self.get()), &_in_)
        Self::pt_compose(&self.get_x(), pt)
    }

    fn Exp(in_: &Self::Ttype) -> Self::Xtype {
        // <Self as SqMatrixTrait<Self::SqMatrixtype, Self::Xtype, Self::Thattype>>::exp(_in_)
        // would be the "right" way to call log and exp. But I will not do that, thats insane
        Self::exp(&Self::hat(in_))
    }
    // fn Exp_inner(in_: &Self::Ttype) -> Self::Xtype {
    //     // <Self as SqMatrixTrait<Self::SqMatrixtype, Self::Xtype, Self::Thattype>>::exp(_in_)
    //     // would be the "right" way to call log and exp. But I will not do that, thats insane
    // }

    fn Log(_in_: &Self::Xtype) -> Self::Ttype {
        Self::Log_inner(_in_)
    }

    fn Log_inner(_in_: &Self::Xtype) -> Self::Ttype {
        Self::vee(&Self::log(_in_))
    }

    fn get_t(&self) -> Self::Ttype {
        Self::Log(&self.get_x())
    }

    // Eqn 25
    fn right_plus<T, Q>(x: &Self::Xtype, x_tau: &Self::Ttype) -> Self::Xtype
    where
        Self: LieTypes<Xtype = Q, Compositiontype = T>,
        Self: CompositionTrait<T, Q>,
    {
        <Self as CompositionTrait<T, Self::Xtype>>::compose(x, &Self::Exp(x_tau))
    }

    fn inner_composition(x: &Self::Xtype, y: &Self::Xtype) -> Self::Xtype
    where
        Self: CompositionTrait<Self::Compositiontype, Self::Xtype>,
    {
        <Self as CompositionTrait<
            Self::Compositiontype, //
            Self::Xtype,
        >>::compose(x, y)
    }

    // Eqn 26
    fn right_minus(y: &Self::Xtype, x: &Self::Xtype) -> Self::Ttype {
        Self::Log(&Self::compose(&Self::inv(x), y))
    }

    // Eqn 27
    fn left_plus(eps_tau: &Self::Ttype, x: &Self::Xtype) -> Self::Xtype {
        Self::compose(&Self::Exp(eps_tau), x)
    }

    // Eqn 28
    fn left_minus(y: &Self::Xtype, x: &Self::Xtype) -> Self::Ttype {
        Self::Log(&Self::compose(x, &Self::inv(y)))
    }
    // Eqn ??
    // fn adjoint_vee(&self, a: &Self::Ttype) -> Self::Ttype {
    //     let tau = Self::hat(a);
    //     let X = self.get_x();
    //     // TODO
    //     // Unclear what composition is needed here
    //     Self::vee(&(X * tau * Self::inv(&X)).into())
    // }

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
    fn delta_update(&mut self, d: &Self::Ttype)
    where
        Self: Sized,
    {
        // TODO
        // TODO
        // TODO
        // TODO
        // A bit of thought is required here still, commenting for now
        // A tutorial on SE(3) JL Blanco calls for this instead of Exp
        //let approx_delta = Self::Thattype::identity() + Self::hat(d);
        // This could be Log of left_plus // TODO
        //let a = Self::Log(&(self.get_x() * approx_delta));

        let a = Self::compose(&self.get_x(), &Self::Exp(d));
        *self = Self::from_x(&a);
    }
    fn print(&self) {
        println!("{}", self.get_t());
    }
}

pub trait LieAdjointTrait: LieTypes {
    fn adjoint_matrix(&self) -> Self::Adjtype;
}

pub trait LieJacobianTrait: LieTypes {
    fn inv_jacobian(&self) -> <Self as LieTypes>::Adjtype;

    fn app_jacobian(&self, p: &<Self as LieTypes>::Pttype) -> <Self as LieTypes>::Appjtype;
    //TODO Review?  Add type?
    //fn app_jacobian_wrt_p(&self) -> <Self as LieTypes>::Appjtype;

    fn composition_jacobian(&self) -> <Self as LieTypes>::Adjtype;
    fn right_jacobian(&self) -> <Self as LieTypes>::Adjtype;
    fn left_jacobian(&self) -> <Self as LieTypes>::Adjtype;
    fn right_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype;
    fn left_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype;
}
