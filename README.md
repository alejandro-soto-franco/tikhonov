# tikhonov

![Rust · Harmony2](https://img.shields.io/badge/Rust-Harmony2-26675f?style=flat-square)

Tikhonov implements Harmony2 for integrating single-cell datasets.

- [`tikhonov`](crates/tikhonov) is the Rust crate on crates.io.
- `cargo install tikhonov-cli` installs the `tikhonov` binary.
- `pip install tikhonov` installs the Python package `tikhonov`.

## Status

Version 0.1.1 continues development. The target is numerical parity with [harmony-R 1.2.4](https://github.com/immunogenomics/harmony) to `1e-6` on small fixtures and to `1e-3` in the convergence metrics on mid-size fixtures. Each crate README has a quickstart.

## License

Apache-2.0. See `LICENSE`.
