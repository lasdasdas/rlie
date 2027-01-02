# Test support modules

`tests/support/*.rs` are shared test-only helpers. They are not part of the public library API.

## Inclusion patterns

### Integration tests (`tests/integration/*.rs`, separate crate roots)

Support modules that use `rlie::...` directly can be included as a sibling module:

```rust
#[path = "../support/gauge.rs"]
mod support;
```

Use a descriptive module name when a test includes more than one support module:

```rust
#[path = "../support/alloc_count.rs"]
mod alloc_count;
```

### Benches and examples (separate crate roots)

Use a path from the crate root file to `tests/support`:

```rust
#[path = "../tests/support/gauge.rs"]
mod support;
```

```rust
#[path = "../tests/support/se2_chain.rs"]
mod se2_chain_support;
```

### In-crate tests (`src/...`, `#[cfg(test)]` modules)

In-crate tests compile inside the library crate, so `::rlie::...` is not the crate root.
Support modules that need to work both as `rlie::...` (integration/bench/example) and as
`crate::...` (in-crate) must go through a small shim provided by the including module.

Canonical shim for `se2_chain.rs`:

```rust
mod se2_chain_scope {
    pub mod rlie {
        // Integration tests / benches / examples:
        pub use ::rlie::{edges, lie_types, solvers, vertices};
        // In-crate tests: replace the line above with:
        // pub use crate::{edges, lie_types, solvers, vertices};
    }
}

#[path = "../../tests/support/se2_chain.rs"] // adjust depth for src/ modules
mod se2_chain_support;
```

Keep the shim adjacent to the `#[path = ...]` include. Only include the `rlie` submodules
the support file actually uses. `tests/support/robot_sim.rs` follows the same pattern with
a `robot_sim_scope` shim exporting `edges`, `lie_types`, `na`, `solvers`, and `vertices`.

### `include!`

Prefer `#[path = "..."] mod ...;` so the support file stays a normal Rust module.
Use `include!` only when a file must be spliced into an existing module (rare).

## Support module rules

- Keep support code test-only; do not expose it from `src/lib.rs` or public APIs.
- Keep helpers small and reusable; do not hide solver/edge/vertex math in support code.
- Use `#[allow(dead_code)]` only when a module/item is intentionally shared across
  multiple consumers and some consumers do not use every item. Prefer narrow item-level
  `#[allow(dead_code)]` over blanket allows when practical.
- Support modules that use `rlie::...` are fine for integration tests, benches, and
  examples. If a support module must also be included from in-crate tests, use the
  `se2_chain_scope` shim pattern instead of hard-coding `rlie::...`.
- Do not add dependencies or feature gates in support modules beyond what the tests
  already need.

## Checklist: add a support module

- Add `tests/support/<name>.rs`.
- Pick the inclusion pattern that matches consumers (direct `rlie::...` or shimmed).
- Add `#[allow(dead_code)]` only where sharing requires it.
- Update or add a consumer (`tests/integration/...`, bench, example, or in-crate test).
- If the module is part of a documented contract suite, mention it in this README.

## Checklist: add an integration test target

- Add `tests/integration/<name>.rs`.
- Register it in `Cargo.toml`:

```toml
[[test]]
name = "<name>"
path = "tests/integration/<name>.rs"
required-features = ["integration"]
```

- Gate test-only support includes as needed; keep the target buildable with
  `cargo test --features integration --test <name> -j1`.
- Prefer `#[path = "../support/<name>.rs"] mod ...;` for shared helpers.
