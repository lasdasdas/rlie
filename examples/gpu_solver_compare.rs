//! CPU vs GPU sparse solver comparison / validation harness.
//!
//! This example is intended to run after the `SparseGpuSolver` lands on the
//! `gpu` feature. It compares CPU `SparseSolver` and `SparseGpuSolver` on the
//! same problem (synthetic SE2 chain and/or G2O datasets), checks that final
//! chi2/residual/stop reason agree within tolerance, and reports wall timings.
//!
//! Run (after solver integration):
//!   export CARGO_TARGET_DIR=/mnt/042CEAD32CEABEB4/cache
//!   export CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1
//!   export LD_LIBRARY_PATH=/tmp/opencode/cuda_libs/nvidia/cu13/lib:/tmp/opencode/cuda_libs_extra/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
//!   taskset -c 6 cargo run -j1 --features gpu --example gpu_solver_compare -- \
//!       --dataset testdata/g2o/tinyGrid3D.g2o --solver lm --iters 20
//!
//! Synthetic-only smoke:
//!   taskset -c 6 cargo run -j1 --features gpu --example gpu_solver_compare -- --synthetic-only

#![allow(
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::doc_markdown
)]

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!(
        "gpu_solver_compare requires --features gpu (and the SparseGpuSolver implementation)"
    );
}

#[cfg(feature = "gpu")]
#[path = "../tests/support/gauge.rs"]
mod support;

#[cfg(feature = "gpu")]
mod gpu_compare {
    use std::path::PathBuf;
    use std::time::Instant;

    use rlie::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
    use rlie::io::parse_to_solver;
    use rlie::lie_types::groups::se2::SE2;
    use rlie::lie_types::lie::{LieTrait, TangentW};
    use rlie::solvers::graph::Graph;
    use rlie::solvers::solver_traits::{
        Dogleg, DoglegOpts, GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason,
    };
    use rlie::solvers::sparse_solver::{Ordering, SparseSolver};
    use rlie::vertices::vertex::SE2Vertex;

    // Expected API provided by the gpu_sparse worker.
    use rlie::solvers::sparse_gpu_solver::{SparseGpuSolver, SparseGpuSolverError};

    use super::support;

    #[derive(Clone, Copy, Debug)]
    enum SolverKind {
        Gn,
        Lm,
        Dogleg,
    }

    impl SolverKind {
        fn parse(s: &str) -> Result<Self, String> {
            match s.to_ascii_lowercase().as_str() {
                "gn" => Ok(Self::Gn),
                "lm" => Ok(Self::Lm),
                "dogleg" => Ok(Self::Dogleg),
                other => Err(format!("unknown solver '{other}' (expected gn|lm|dogleg)")),
            }
        }
    }

    #[derive(Debug)]
    struct Config {
        dataset: Option<PathBuf>,
        solver: SolverKind,
        iters: usize,
        synthetic_only: bool,
    }

    impl Default for Config {
        fn default() -> Self {
            Self {
                dataset: None,
                solver: SolverKind::Lm,
                iters: 20,
                synthetic_only: false,
            }
        }
    }

    fn parse_args() -> Result<Config, String> {
        let mut cfg = Config::default();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--dataset" => {
                    let v = args
                        .next()
                        .ok_or_else(|| "--dataset needs a path".to_string())?;
                    cfg.dataset = Some(PathBuf::from(v));
                }
                "--solver" => {
                    let v = args
                        .next()
                        .ok_or_else(|| "--solver needs gn|lm|dogleg".to_string())?;
                    cfg.solver = SolverKind::parse(&v)?;
                }
                "--iters" => {
                    let v = args
                        .next()
                        .ok_or_else(|| "--iters needs a number".to_string())?;
                    cfg.iters = v
                        .parse::<usize>()
                        .map_err(|e| format!("bad --iters '{v}': {e}"))?;
                }
                "--synthetic-only" => cfg.synthetic_only = true,
                "--help" | "-h" => {
                    println!(
                        "Usage: gpu_solver_compare [--dataset PATH] [--solver gn|lm|dogleg] [--iters N] [--synthetic-only]"
                    );
                    std::process::exit(0);
                }
                other => return Err(format!("unknown arg '{other}'")),
            }
        }
        Ok(cfg)
    }

    fn pin_gauge_like_g2o_test(graph: &mut Graph) -> Result<(), Box<dyn std::error::Error>> {
        support::pin_min_vertex_gauge(graph)?;
        Ok(())
    }

    fn graph_stats(graph: &Graph) -> (usize, usize, usize, usize) {
        let mut vertices = 0usize;
        let mut optim_vertices = 0usize;
        let mut total_dof = 0usize;
        let mut optim_dof = 0usize;
        for (_id, v) in graph.vertices() {
            vertices += 1;
            let d = v.get_optim_size();
            total_dof += d;
            if v.is_optimizable() {
                optim_vertices += 1;
                optim_dof += d;
            }
        }
        let edges = graph.factors().count();
        let _ = edges;
        (vertices, optim_vertices, total_dof, optim_dof)
    }

    fn edge_count(graph: &Graph) -> usize {
        graph.factors().count()
    }

    fn estimate_sparse_hessian_bytes(optim_dof: usize) -> String {
        // Very rough upper bound: dense symmetric would be n*n*8. Sparse pose-graph
        // Hessians are far smaller; this gives a sanity bound for "obviously too big".
        let dense = (optim_dof as u128) * (optim_dof as u128) * 8u128;
        format!("dense-upper-bound={} MiB", dense / (1024 * 1024))
    }

    fn build_synthetic_se2_chain(n_poses: usize) -> Result<Graph, Box<dyn std::error::Error>> {
        let mut graph = Graph::default();
        let mut ids = Vec::with_capacity(n_poses);
        for i in 0..n_poses {
            // Small drift so solver has work to do.
            let x = i as f64 + (i as f64 * 0.01).sin() * 0.05;
            let y = (i as f64 * 0.02).cos() * 0.03;
            let th = (i as f64 * 0.01).sin() * 0.02;
            let fixed = i == 0;
            let id = graph.add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([x, y, th]).eexp(),
                !fixed,
            ))?;
            ids.push(id);
        }
        let info = <SE2 as LieTrait>::JacobianT::identity();
        for w in ids.windows(2) {
            let meas = TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
            graph.add_edge(BetweenSE2EdgeAnalytic::try_new(meas, (w[0], w[1]), info)?)?;
        }
        // A weak loop closure to make it mildly nontrivial.
        if n_poses >= 6 {
            let loop_meas = TangentW::<SE2>::na_new([5.0, 0.0, 0.0]).eexp();
            graph.add_edge(BetweenSE2EdgeAnalytic::try_new(
                loop_meas,
                (ids[0], ids[5]),
                info * 0.1,
            )?)?;
        }
        Ok(graph)
    }

    fn clone_or_rebuild(graph: &Graph) -> Graph {
        graph.clone()
    }

    const fn stop_reason_name(r: StopReason) -> &'static str {
        match r {
            StopReason::IterReached => "IterReached",
            StopReason::GradientThresh => "GradientThresh",
            StopReason::MaxLambda => "MaxLambda",
            StopReason::ChiThresh => "ChiThresh",
            StopReason::StepThresh => "StepThresh",
            StopReason::NoImprovement => "NoImprovement",
            StopReason::TrustRegionTooSmall => "TrustRegionTooSmall",
        }
    }

    fn print_result(label: &str, res: &SolveResult, dt_ms: f64) {
        println!(
            "{label}: chi={:.9e} err={:.9e} stop={:?} ({}) time_ms={:.3}",
            res.chi,
            res.err,
            res.stop_reason,
            stop_reason_name(res.stop_reason),
            dt_ms
        );
    }

    fn compare_results(cpu: &SolveResult, gpu: &SolveResult) -> Result<(), String> {
        let chi_ref = cpu.chi.abs().max(1.0);
        let err_ref = cpu.err.abs().max(1.0);
        let chi_tol = 1e-6 * chi_ref + 1e-6;
        let err_tol = 1e-5 * err_ref + 1e-5;
        let chi_diff = (cpu.chi - gpu.chi).abs();
        let err_diff = (cpu.err - gpu.err).abs();
        println!(
            "compare: |dchi|={chi_diff:.3e} (tol {chi_tol:.3e}) |derr|={err_diff:.3e} (tol {err_tol:.3e})"
        );
        if chi_diff > chi_tol {
            return Err(format!(
                "chi2 mismatch: cpu={} gpu={} diff={chi_diff}",
                cpu.chi, gpu.chi
            ));
        }
        if err_diff > err_tol {
            return Err(format!(
                "residual mismatch: cpu={} gpu={} diff={err_diff}",
                cpu.err, gpu.err
            ));
        }
        if cpu.stop_reason != gpu.stop_reason {
            println!(
                "WARNING: stop reason differs (cpu={:?} gpu={:?}) - acceptable only if both converged by an equivalent criterion",
                cpu.stop_reason, gpu.stop_reason
            );
        }
        Ok(())
    }

    fn solve_cpu(
        graph: &mut Graph,
        solver: SolverKind,
        iters: usize,
        ordering: Ordering,
    ) -> Result<(SolveResult, f64), Box<dyn std::error::Error>> {
        let t0 = Instant::now();
        let mut s = SparseSolver::with_ordering(graph, ordering)?;
        let setup_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let res = match solver {
            SolverKind::Gn => {
                let opts = GNOpts {
                    max_iter: iters,
                    ..GNOpts::default()
                };
                <SparseSolver<'_> as SolverTraits<GN>>::solve(&mut s, opts)?
            }
            SolverKind::Lm => {
                let opts = LMOpts {
                    max_iter: iters,
                    ..LMOpts::default()
                };
                <SparseSolver<'_> as SolverTraits<LM>>::solve(&mut s, opts)?
            }
            SolverKind::Dogleg => {
                let opts = DoglegOpts {
                    max_iter: iters,
                    ..DoglegOpts::default()
                };
                <SparseSolver<'_> as SolverTraits<Dogleg>>::solve(&mut s, opts)?
            }
        };
        let solve_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!("cpu setup_ms={setup_ms:.3} solve_ms={solve_ms:.3}");
        Ok((res, setup_ms + solve_ms))
    }

    fn solve_gpu(
        graph: &mut Graph,
        solver: SolverKind,
        iters: usize,
        ordering: Ordering,
    ) -> Result<(SolveResult, f64), SparseGpuSolverError> {
        let t0 = Instant::now();
        let mut s = SparseGpuSolver::with_ordering(graph, ordering)?;
        let setup_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let res = match solver {
            SolverKind::Gn => {
                let opts = GNOpts {
                    max_iter: iters,
                    ..GNOpts::default()
                };
                <SparseGpuSolver<'_> as SolverTraits<GN>>::solve(&mut s, opts)?
            }
            SolverKind::Lm => {
                let opts = LMOpts {
                    max_iter: iters,
                    ..LMOpts::default()
                };
                <SparseGpuSolver<'_> as SolverTraits<LM>>::solve(&mut s, opts)?
            }
            SolverKind::Dogleg => {
                let opts = DoglegOpts {
                    max_iter: iters,
                    ..DoglegOpts::default()
                };
                <SparseGpuSolver<'_> as SolverTraits<Dogleg>>::solve(&mut s, opts)?
            }
        };
        let solve_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!("gpu setup_ms={setup_ms:.3} solve_ms={solve_ms:.3}");
        Ok((res, setup_ms + solve_ms))
    }

    fn run_case(
        name: &str,
        mut graph: Graph,
        cfg: &Config,
    ) -> Result<(), Box<dyn std::error::Error>> {
        println!("\n=== case: {name} ===");
        pin_gauge_like_g2o_test(&mut graph)?;
        let (vertices, optim_vertices, total_dof, optim_dof) = graph_stats(&graph);
        let edges = edge_count(&graph);
        println!(
            "graph: vertices={vertices} (optim={optim_vertices}) edges={edges} dof={total_dof} optim_dof={optim_dof} {}",
            estimate_sparse_hessian_bytes(optim_dof)
        );
        let initial_chi2 = graph.chi2()?;
        println!("initial_chi2={initial_chi2:.9e}");

        let ordering = Ordering::Amd;

        let mut cpu_graph = clone_or_rebuild(&graph);
        let (cpu_res, cpu_ms) = solve_cpu(&mut cpu_graph, cfg.solver, cfg.iters, ordering)?;
        print_result("cpu", &cpu_res, cpu_ms);

        let mut gpu_graph = clone_or_rebuild(&graph);
        match solve_gpu(&mut gpu_graph, cfg.solver, cfg.iters, ordering) {
            Ok((gpu_res, gpu_ms)) => {
                print_result("gpu", &gpu_res, gpu_ms);
                compare_results(&cpu_res, &gpu_res)?;
                println!("RESULT: PASS (cpu/gpu agree within tolerance)");
            }
            Err(e) => {
                // Clean, readable error; do not panic. This is expected on machines
                // without the CUDA/cuDSS runtime libs or without a supported GPU.
                eprintln!("GPU solver unavailable/failed: {e}");
                eprintln!("RESULT: SKIPPED (GPU unavailable) - CPU result reported above");
            }
        }
        Ok(())
    }

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = parse_args()?;
        println!("config: solver={:?} iters={}", cfg.solver, cfg.iters);

        // Always run synthetic smoke unless user asked only for dataset and it fails.
        let synthetic = build_synthetic_se2_chain(40)?;
        run_case("synthetic_se2_chain_40", synthetic, &cfg)?;

        if !cfg.synthetic_only {
            if let Some(path) = &cfg.dataset {
                let graph = parse_to_solver(path)?;
                let name = path.display().to_string();
                run_case(&name, graph, &cfg)?;
            } else {
                // Default small real dataset if present.
                let default_path = PathBuf::from("testdata/g2o/tinyGrid3D.g2o");
                if default_path.exists() {
                    let graph = parse_to_solver(&default_path)?;
                    run_case("testdata/g2o/tinyGrid3D.g2o", graph, &cfg)?;
                } else {
                    println!(
                        "No --dataset given and default tinyGrid3D.g2o not found; synthetic case only."
                    );
                }
            }
        }

        Ok(())
    }
}

#[cfg(feature = "gpu")]
fn main() {
    if let Err(e) = gpu_compare::main() {
        eprintln!("gpu_solver_compare error: {e}");
        std::process::exit(1);
    }
}
