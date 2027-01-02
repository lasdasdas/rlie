use crate::lie_types::scalar::{LieScalar, RealLift, RealPart};
use crate::na::types::OMatrixf;

pub(super) fn rotation_block<S, const N: usize, const M: usize>(
    m: &OMatrixf<S, M, M>,
) -> OMatrixf<S, N, N>
where
    S: LieScalar + RealLift + RealPart + 'static,
{
    m.fixed_view::<N, N>(0, 0).into_owned()
}

pub(super) fn translation_block<S, const N: usize, const M: usize>(
    m: &OMatrixf<S, M, M>,
) -> OMatrixf<S, N, 1>
where
    S: LieScalar + RealLift + RealPart + 'static,
{
    m.fixed_view::<N, 1>(0, N).into_owned()
}

pub(super) fn inverse<S, const N: usize, const M: usize>(m: &OMatrixf<S, M, M>) -> OMatrixf<S, M, M>
where
    S: LieScalar + RealLift + RealPart + 'static,
{
    let r = rotation_block::<S, N, M>(m);
    let t = translation_block::<S, N, M>(m);
    let rt = r.transpose();
    let mut out = OMatrixf::<S, M, M>::identity();
    out.fixed_view_mut::<N, N>(0, 0).copy_from(&rt);
    out.fixed_view_mut::<N, 1>(0, N).copy_from(&(-&rt * t));
    out
}
