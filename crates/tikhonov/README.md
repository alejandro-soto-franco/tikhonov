# tikhonov

Pure-Rust implementation of the Harmony2 single-cell integration algorithm ([Patikas et al. 2026](https://github.com/immunogenomics/harmony2-ms)). It aims at numerical parity with [harmony-R](https://github.com/immunogenomics/harmony) 1.2.4.

## Quickstart

```rust
use ndarray::array;
use tikhonov::{HarmonyConfig, run_harmony};

// z is the d x n PC embedding (d PCs, n cells). labels holds n x n_cov batch codes (u32).
let z = array![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]];
let labels = array![[0], [1], [0]];
let config = HarmonyConfig::new().with_nclust(2).with_max_iter(10);
let out = run_harmony(z.view(), labels.view(), &config)?;
println!("converged in {} iters", out.n_iter);
```

## Numerical parity

- Tier 1 target: maximum relative error `1e-6` against harmony-R 1.2.4 on three synthetic fixtures.
- Tier 2 target: maximum relative error `1e-3` and cluster majority of at least 99% on Tirosh 2016 oligodendroglioma.
- Patikas tahoe scale (Tier 3) has no results yet.

These are parity targets, not established reference-agreement results; the current unit tests cover the implementation and synthetic cases.

## License

Apache-2.0.
