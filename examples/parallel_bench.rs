//! Standalone optimization-only profiling harness for local rlie builds.
//!
//! Timed region per repeat:
//!   graph clone (untimed) -> `SparseSolver::with_ordering` -> solve
//! Parse/setup and the per-repeat graph clone are intentionally outside timing.

use std::error::Error;
use std::io;
use std::path::PathBuf;
use std::time::Instant;

use rlie::io::parse_to_solver;
use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::{GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason};
use rlie::solvers::sparse_solver::{Ordering, SparseSolver};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Algorithm {
    Gn,
    Lm,
}

impl Algorithm {
    fn parse(value: &str) -> Result<Self, io::Error> {
        match value.to_ascii_lowercase().as_str() {
            "gn" => Ok(Self::Gn),
            "lm" => Ok(Self::Lm),
            other => Err(invalid_arg(format!(
                "invalid --algorithm '{other}' (expected gn or lm)"
            ))),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Gn => "gn",
            Self::Lm => "lm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrderingArg {
    Auto,
    Amd,
    Metis,
    BlockMetis,
    BlockAmd,
    BlockColamd,
}

impl OrderingArg {
    fn parse(value: &str) -> Result<Self, io::Error> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "amd" => Ok(Self::Amd),
            "metis" => Ok(Self::Metis),
            "blockmetis" => Ok(Self::BlockMetis),
            "blockamd" => Ok(Self::BlockAmd),
            "colamd" | "blockcolamd" => Ok(Self::BlockColamd),
            other => Err(invalid_arg(format!(
                "invalid --ordering '{other}' (expected auto, amd, metis, blockmetis, blockamd, colamd, or blockcolamd)"
            ))),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Amd => "amd",
            Self::Metis => "metis",
            Self::BlockMetis => "blockmetis",
            Self::BlockAmd => "blockamd",
            Self::BlockColamd => "blockcolamd",
        }
    }

    const fn to_ordering(self) -> Ordering {
        match self {
            Self::Auto => Ordering::Auto,
            Self::Amd => Ordering::Amd,
            Self::Metis => Ordering::Metis,
            Self::BlockMetis => Ordering::BlockMetis,
            Self::BlockAmd => Ordering::BlockAmd,
            Self::BlockColamd => Ordering::BlockColamd,
        }
    }
}

struct Cli {
    dataset: PathBuf,
    algorithm: Algorithm,
    ordering: OrderingArg,
    repeats: usize,
    max_iterations: usize,
    tolerance: f64,
    json: bool,
}

fn invalid_arg(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

const fn usage() -> &'static str {
    "Usage: parallel_bench --dataset <path> [--algorithm <gn|lm>] \
     [--ordering <auto|amd|metis|blockmetis|blockamd|colamd|blockcolamd>] [--repeats <n>] \
     [--max-iterations <n>] [--tolerance <f>] [--json]"
}

fn parse_cli() -> Result<Cli, io::Error> {
    let mut dataset: Option<PathBuf> = None;
    let mut algorithm = Algorithm::Gn;
    let mut ordering = OrderingArg::Auto;
    let mut repeats: usize = 5;
    let mut max_iterations: usize = 100;
    let mut tolerance: f64 = 1e-6;
    let mut json = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) if flag.starts_with("--") => {
                (flag.to_string(), Some(value.to_string()))
            }
            _ => (arg, None),
        };

        let mut take_value = |flag: &str| -> Result<String, io::Error> {
            if let Some(value) = inline_value.clone() {
                return Ok(value);
            }
            args.next()
                .ok_or_else(|| invalid_arg(format!("missing value for {flag}")))
        };

        match flag.as_str() {
            "--dataset" => dataset = Some(PathBuf::from(take_value("--dataset")?)),
            "--algorithm" => algorithm = Algorithm::parse(&take_value("--algorithm")?)?,
            "--ordering" => ordering = OrderingArg::parse(&take_value("--ordering")?)?,
            "--repeats" => {
                let raw = take_value("--repeats")?;
                repeats = raw.parse::<usize>().map_err(|_| {
                    invalid_arg(format!(
                        "invalid --repeats '{raw}' (expected positive integer)"
                    ))
                })?;
                if repeats == 0 {
                    return Err(invalid_arg("--repeats must be >= 1"));
                }
            }
            "--max-iterations" => {
                let raw = take_value("--max-iterations")?;
                max_iterations = raw.parse::<usize>().map_err(|_| {
                    invalid_arg(format!(
                        "invalid --max-iterations '{raw}' (expected non-negative integer)"
                    ))
                })?;
            }
            "--tolerance" => {
                let raw = take_value("--tolerance")?;
                tolerance = raw.parse::<f64>().map_err(|_| {
                    invalid_arg(format!(
                        "invalid --tolerance '{raw}' (expected finite number)"
                    ))
                })?;
                if !tolerance.is_finite() || tolerance < 0.0 {
                    return Err(invalid_arg("--tolerance must be finite and >= 0"));
                }
            }
            "--json" => {
                if inline_value.is_some() {
                    return Err(invalid_arg("--json does not take a value"));
                }
                json = true;
            }
            "-h" | "--help" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other => {
                return Err(invalid_arg(format!(
                    "unknown argument '{other}'\n{}",
                    usage()
                )));
            }
        }
    }

    let dataset =
        dataset.ok_or_else(|| invalid_arg(format!("--dataset is required\n{}", usage())))?;

    Ok(Cli {
        dataset,
        algorithm,
        ordering,
        repeats,
        max_iterations,
        tolerance,
        json,
    })
}

fn pin_gauge(graph: &mut Graph) -> Result<(), Box<dyn Error>> {
    let gauge_min = graph
        .vertices()
        .map(|(id, _)| id)
        .min()
        .ok_or_else(|| invalid_arg("dataset contains no vertices"))?;
    graph
        .vertex_mut(gauge_min)
        .ok_or_else(|| invalid_arg("failed to access minimum vertex for gauge pinning"))?
        .optimizable(false);
    Ok(())
}

fn solve_once(
    base: &Graph,
    algorithm: Algorithm,
    ordering: Ordering,
    cli: &Cli,
) -> Result<(SolveResult, f64), Box<dyn Error>> {
    let mut graph = base.clone();
    let start = Instant::now();
    let mut solver = SparseSolver::with_ordering(&mut graph, ordering)?;
    let result = match algorithm {
        Algorithm::Gn => {
            let opts = GNOpts {
                max_iter: cli.max_iterations,
                grad_tol: cli.tolerance,
                chi2_tol: cli.tolerance,
            };
            <SparseSolver<'_> as SolverTraits<GN>>::solve(&mut solver, opts)?
        }
        Algorithm::Lm => {
            let opts = LMOpts {
                max_iter: cli.max_iterations,
                chi2_tol: cli.tolerance,
                step_tol: cli.tolerance,
                grad_tol: cli.tolerance,
                ..LMOpts::default()
            };
            <SparseSolver<'_> as SolverTraits<LM>>::solve(&mut solver, opts)?
        }
    };
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    drop(solver);
    Ok((result, elapsed_ms))
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn json_escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            c if c.is_control() => {
                use std::fmt::Write as _;
                let _ = write!(escaped, "\\u{:04x}", u32::from(c));
            }
            c => escaped.push(c),
        }
    }
    escaped
}

fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".to_string()
    }
}

const fn stop_reason_str(reason: StopReason) -> &'static str {
    match reason {
        StopReason::IterReached => "IterReached",
        StopReason::GradientThresh => "GradientThresh",
        StopReason::MaxLambda => "MaxLambda",
        StopReason::ChiThresh => "ChiThresh",
        StopReason::StepThresh => "StepThresh",
        StopReason::NoImprovement => "NoImprovement",
        StopReason::TrustRegionTooSmall => "TrustRegionTooSmall",
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let cli = parse_cli()?;

    let mut base_graph = parse_to_solver(&cli.dataset)?;
    let vertex_count = base_graph.vertices().count();
    let factor_count = base_graph.factors().count();
    pin_gauge(&mut base_graph)?;
    let initial_chi2 = base_graph.chi2()?;

    let ordering = cli.ordering.to_ordering();
    let mut times_ms = Vec::with_capacity(cli.repeats);
    let mut last_result: Option<SolveResult> = None;

    for _ in 0..cli.repeats {
        let (result, elapsed_ms) = solve_once(&base_graph, cli.algorithm, ordering, &cli)?;
        times_ms.push(elapsed_ms);
        last_result = Some(result);
    }

    let result = last_result.ok_or_else(|| invalid_arg("no repeats were executed"))?;
    let mut sorted = times_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let min_ms = sorted[0];
    let median_ms = median(&sorted);
    let mean_ms = mean(&times_ms);
    let dataset_str = cli.dataset.display().to_string();
    let status = stop_reason_str(result.stop_reason);

    if cli.json {
        let times_json = times_ms
            .iter()
            .map(|value| json_f64(*value))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            concat!(
                "{{\"library\":\"rlie-local-profile\",\"algorithm\":\"{}\",",
                "\"dataset\":\"{}\",\"ordering\":\"{}\",\"repeats\":{},",
                "\"times_ms\":[{}],\"median_ms\":{},\"min_ms\":{},",
                "\"mean_ms\":{},\"final_cost\":{},\"status\":\"{}\"}}"
            ),
            cli.algorithm.as_str(),
            json_escape(&dataset_str),
            cli.ordering.as_str(),
            cli.repeats,
            times_json,
            json_f64(median_ms),
            json_f64(min_ms),
            json_f64(mean_ms),
            json_f64(result.chi),
            status,
        );
    } else {
        println!("library: rlie-local-profile");
        println!("dataset: {dataset_str}");
        println!("algorithm: {}", cli.algorithm.as_str());
        println!("ordering: {}", cli.ordering.as_str());
        println!("repeats: {}", cli.repeats);
        println!("max_iterations: {}", cli.max_iterations);
        println!("tolerance: {}", cli.tolerance);
        println!("vertices: {vertex_count}");
        println!("factors: {factor_count}");
        println!("initial_chi2: {}", json_f64(initial_chi2));
        println!(
            "times_ms: [{}]",
            times_ms
                .iter()
                .map(|value| format!("{value:.3}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!("median_ms: {median_ms:.3}");
        println!("min_ms: {min_ms:.3}");
        println!("mean_ms: {mean_ms:.3}");
        println!("final_cost: {}", json_f64(result.chi));
        println!("status: {status}");
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("parallel_bench: {err}");
        std::process::exit(2);
    }
}
