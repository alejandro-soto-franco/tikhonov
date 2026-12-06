# tikhonov-cli

Command-line Harmony2 for single-cell integration. It reads an `.h5ad` file, runs Harmony2 on a PC embedding, writes the corrected embedding back to the file and emits benchmark JSON in the Patikas schema.

## Install

```bash
cargo install tikhonov-cli
```

This installs the `tikhonov` binary.

## Quickstart

```bash
tikhonov \
  --input data.h5ad \
  --pc-key X_pca \
  --covariate-factors sample \
  --output-key X_harmony \
  --iterations 10 \
  --num-pcs 20 \
  --num-clusters 50 \
  --sigma 0.1 \
  --theta 2.0 \
  --ncpus 16 \
  --bench-json results/run.json
```

The corrected embedding lands in `obsm["X_harmony"]` of the input file.

## Patikas benchmark reproduction

The flags match `RunHarmony.R` from [Patikas et al. 2026](https://github.com/immunogenomics/harmony2-ms) plus `--input <path>`. The emitted JSON follows the schema at `harmony2-ms/tahoe/benchmark/results/` and loads in their notebook unchanged.

## HDF5 dependency

This crate links against `libhdf5`, which is `hdf5-devel` on Fedora (`dnf`), `hdf5` on macOS (`brew`) and `libhdf5-dev` on Ubuntu (`apt`). The `static` feature of `hdf5-metno` builds HDF5 from source and lengthens compilation.

## License

Apache-2.0.
