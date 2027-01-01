use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};

use rlie::lie_types::groups::se3::SE3;
use rlie::lie_types::groups::so3::SO3;
use rlie::lie_types::lie::TangentW;

fn bench_so3(c: &mut Criterion) {
    let t = TangentW::<SO3>::na_new([0.1, -0.2, 0.3]);
    let g = t.eexp();
    let g2 = TangentW::<SO3>::na_new([-0.05, 0.02, 0.1]).eexp();

    c.bench_function("so3_exp", |b| b.iter(|| black_box(t).eexp()));
    c.bench_function("so3_log", |b| b.iter(|| black_box(g).llog()));
    c.bench_function("so3_compose", |b| b.iter(|| black_box(g) * black_box(g2)));
    c.bench_function("so3_adjoint", |b| b.iter(|| black_box(g).adjoint()));
    c.bench_function("so3_left_jacobian", |b| {
        b.iter(|| black_box(t).left_jacobian());
    });
}

fn bench_se3(c: &mut Criterion) {
    let t = TangentW::<SE3>::na_new([0.2, -0.1, 0.3, 0.05, -0.02, 0.03]);
    let g = t.eexp();
    let g2 = TangentW::<SE3>::na_new([0.1, 0.0, -0.1, -0.01, 0.02, 0.01]).eexp();

    c.bench_function("se3_exp", |b| b.iter(|| black_box(t).eexp()));
    c.bench_function("se3_log", |b| b.iter(|| black_box(g).llog()));
    c.bench_function("se3_compose", |b| b.iter(|| black_box(g) * black_box(g2)));
    c.bench_function("se3_adjoint", |b| b.iter(|| black_box(g).adjoint()));
    c.bench_function("se3_left_jacobian", |b| {
        b.iter(|| black_box(t).left_jacobian());
    });
}

criterion_group!(benches, bench_so3, bench_se3);
criterion_main!(benches);
