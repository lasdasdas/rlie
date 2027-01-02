use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

#[path = "common/mod.rs"]
mod common;

fn bench_mt_sparse_lm(c: &mut Criterion) {
    let cases = [
        (
            "mt_sparse_lm_sphere_bignoise_se3",
            "sphere_bignoise_vertex3.g2o",
            3,
        ),
        ("mt_sparse_lm_torus3d_se3", "torus3D.g2o", 3),
        ("mt_sparse_lm_grid3d_se3", "grid3D.g2o", 1),
    ];
    let mut group = c.benchmark_group("mt_solver");
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(3));
    group.sample_size(10);
    for (bench_name, dataset, max_iter) in cases {
        let base = common::load_pinned_dataset(dataset);
        group.bench_function(bench_name, |b| {
            common::bench_sparse_lm_batched(b, &base, max_iter);
        });
    }
    group.finish();
}

criterion_group!(benches, bench_mt_sparse_lm);
criterion_main!(benches);
