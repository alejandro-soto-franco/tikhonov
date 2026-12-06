# Changelog

## Unreleased

- The Patikas scale benchmark has not run. It needs the tahoe dataset and a 16-CPU machine.
- The Tier-1 goldens (harmony-R 1.2.4 parity at `1e-6`) wait on an R environment with harmony 1.2.4.

## 0.1.0 (target)

- Core `tikhonov` crate: full harmony-R 1.2.4 algorithm, `f64` throughout, `faer 0.22` Cholesky, rayon-ready kernels and a deterministic ChaCha8 RNG.
- `tikhonov-cli` binary with Patikas `RunHarmony.R` flag parity and Patikas-schema JSON emitter.
- `tikhonov-py`: PyO3 bindings and Python package with `tikhonov.integrate(adata, key=...)` and `tikhonov.run_harmony(Z, meta, vars_use, ...)`.
- CI matrix: fmt, clippy, core test on ubuntu/macos/windows, Python 3.10 + 3.12.
- Tirosh 2016 oligodendroglioma functional integration test (`@pytest.mark.integration`).
- Patikas sweep scripts (`benchmarks/patikas/`) and the `compare.py` plotter.
