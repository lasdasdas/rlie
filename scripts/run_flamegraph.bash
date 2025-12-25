cargo run --release --bin sphere
flamegraph -- target/release/sphere
firefox flamegraph.svg
