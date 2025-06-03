#![allow(warnings)]
use std::ops::Add;
use std::ops::Mul;

// This defines two types: One is a numeric : Xtype,
// and CompositionType is the type of composition,
// it could be additive, multiplicative or something else
// enterely, for this example composition
// yields Xtype. Xtype = Xtype *composition* Xtype
pub trait OperationTypes {
    type Xtype;
    type Compositiontype;
}

// This trait defines the composition function
pub trait CompositionTrait<M, J> {
    fn compose(a: &J, b: &J) -> J;
}

// Uses the maker pattern with MultCompositionM for
// multiplicative implementations in the future.
pub struct MultCompositionM {}
impl<T: OperationTypes> CompositionTrait<MultCompositionM, T::Xtype> for T
where
    T::Xtype: for<'a> Mul<&'a T::Xtype, Output = T::Xtype> + Clone,
{
    fn compose(a: &T::Xtype, b: &T::Xtype) -> T::Xtype {
        a.clone() * b // I excuse myself
    }
}

struct SumCompositionM {}
impl<T: OperationTypes> CompositionTrait<SumCompositionM, T::Xtype> for T
where
    T::Xtype: for<'a> Add<&'a T::Xtype, Output = T::Xtype> + Clone,
{
    fn compose(a: &T::Xtype, b: &T::Xtype) -> T::Xtype {
        a.clone() + b // :/
    }
}

pub trait Operation
where
    Self::Xtype: Clone,
    Self: OperationTypes,
    Self: CompositionTrait<Self::Compositiontype, Self::Xtype>,
{
    fn uses_composition(a: &Self::Xtype, b: &Self::Xtype) -> Self::Xtype {
        let a_modified = Self::pre_composition(a.clone());
        let b_modified = Self::pre_composition(b.clone());
        Self::compose(&a_modified, &b_modified)
    }
    fn pre_composition(a: Self::Xtype) -> Self::Xtype {
        // stuff done here:
        a
    }
}

// It should be possible for a struct to aqquire a default impl
// by just adding the right Compositiontype in Operationtypes
struct SampleStruct1 {}

impl OperationTypes for SampleStruct1 {
    type Compositiontype = MultCompositionM;
    type Xtype = f64;
}

impl Operation for SampleStruct1 {}

// It should be possible for a struct to do the
// "last free override" if needed
struct SampleStruct2 {}
impl SampleStruct2 {
    fn get_dummy() -> f64 {
        2.0
    }
}

impl OperationTypes for SampleStruct2 {
    type Compositiontype = MultCompositionM;
    type Xtype = f64;
}

impl Operation for SampleStruct2 {
    fn pre_composition(a: Self::Xtype) -> Self::Xtype {
        Self::get_dummy()
    }
}

// It should be possible for a struct to do the
// "last free override" on the impl if needed: also
// on the generic function
struct SampleStruct3 {}

impl OperationTypes for SampleStruct3 {
    type Compositiontype = MultCompositionM;
    type Xtype = f64;
}

impl Operation for SampleStruct3 {
    fn uses_composition(a: &Self::Xtype, b: &Self::Xtype) -> Self::Xtype {
        let a_modified = Self::pre_composition(a.clone());
        let b_modified = Self::pre_composition(b.clone());
        let c = <Self as CompositionTrait<Self::Compositiontype, Self::Xtype>>::compose(
            &a_modified,
            &b_modified,
        );
        let c_modified = Self::pre_composition(c.clone());
        c_modified
    }
}

// An unrelated requirement is that the structs that
// implment Operation when added to a struct,
// can do dynamic dispatch
struct PacksSS3 {
    s: SampleStruct3,
}
trait Commonpack {}

impl Commonpack for PacksSS3 {}

#[cfg(test)]
mod test_toy {

    use super::*;

    #[test]
    fn test1() {
        let s = SampleStruct3 {};
        let v1: f64 = 2.0;
        let v2: f64 = 3.0;
        // Does not need
        let cv = SampleStruct3::uses_composition(&v1, &v2);

        let pss = PacksSS3 { s: s };
        let cbox: Box<dyn Commonpack> = Box::new(pss);
    }
    #[test]
    fn test2() {}
}
