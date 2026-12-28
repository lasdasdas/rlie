# RSOPHUS

A Rust graph SLAM library.

## Build

```bash
cargo build
```

The build is self-contained (no external system probing/linking in `build.rs`).

## Test

```bash
cargo test --lib
```

## Lint / checks

```bash
cargo fmt --check
cargo clippy --lib
scripts/check_layering.bash
```

## Documentation

The documentation uses
[katex](https://docs.rs/rustdoc-katex-demo/0.1.5/rustdoc_katex_demo/)
to render math equations. The HTML header is generated from `markdown.html`.

```bash
RUSTDOCFLAGS="--html-in-header markdown.html" cargo doc --lib --no-deps
```

## Python bindings (optional)

Python bindings are behind the `pymodule` feature.

```bash
python3 -m venv .venv
source .venv/bin/activate
maturin develop
```

## Notes

- Solver/graph APIs are fallible (`Result`-returning) and use validated constructors where applicable.
- Robust kernels use edge convention `chi2 = r^T * S * r` (un-halved) as kernel input.
