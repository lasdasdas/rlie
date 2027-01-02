use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};

use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::groups::se3::SE3;
use rlie::lie_types::groups::so3::SO3;
use rlie::lie_types::lie::{LieTrait, TangentW};
use rlie::lie_types::matrix::FromDMatrix;

fn bench_lie_group<G: LieTrait<Scalar = f64>>(
    c: &mut Criterion,
    prefix: &str,
    t_sample: &[f64],
    g2_sample: &[f64],
) {
    let t = TangentW::<G>::from_dv_slice(t_sample);
    let g = t.eexp();
    let g2 = TangentW::<G>::from_dv_slice(g2_sample).eexp();

    c.bench_function(&format!("{prefix}_exp"), |b| {
        b.iter(|| black_box(t).eexp());
    });
    c.bench_function(&format!("{prefix}_log"), |b| {
        b.iter(|| black_box(g).llog());
    });
    c.bench_function(&format!("{prefix}_compose"), |b| {
        b.iter(|| black_box(g) * black_box(g2));
    });
    c.bench_function(&format!("{prefix}_adjoint"), |b| {
        b.iter(|| black_box(g).adjoint());
    });
    c.bench_function(&format!("{prefix}_left_jacobian"), |b| {
        b.iter(|| black_box(t).left_jacobian());
    });
}

fn bench_so3(c: &mut Criterion) {
    bench_lie_group::<SO3>(c, "so3", &[0.1, -0.2, 0.3], &[-0.05, 0.02, 0.1]);
}

fn bench_se2(c: &mut Criterion) {
    bench_lie_group::<SE2>(c, "se2", &[0.2, -0.1, 0.3], &[0.1, 0.0, -0.1]);
}

fn bench_se3(c: &mut Criterion) {
    bench_lie_group::<SE3>(
        c,
        "se3",
        &[0.2, -0.1, 0.3, 0.05, -0.02, 0.03],
        &[0.1, 0.0, -0.1, -0.01, 0.02, 0.01],
    );
}

criterion_group!(benches, bench_so3, bench_se2, bench_se3);
criterion_main!(benches);
