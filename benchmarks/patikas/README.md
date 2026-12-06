# Patikas 2026 benchmark reproduction

Runs the scale benchmark from [Patikas et al. 2026](https://github.com/immunogenomics/harmony2-ms) with the `tikhonov` CLI in place of `RunHarmony.R`.

## Schema compatibility

`tikhonov-cli` emits JSON with the key set of the Patikas scripts (see `harmony2-ms/tahoe/benchmark/results/*.txt`). The output loads in their comparison notebook unchanged.

## Layout

```
benchmarks/patikas/
├── README.md           this file
├── run_tikhonov.sh     wrapper: translates Patikas-style env + magic tag to CLI flags
├── cmd-tikhonov.txt    sweep list mirroring cmd-new.txt
├── scripts/            supporting scripts (slurm, env)
├── results/            emitted JSON (gitignored)
└── compare.py          plots our results against the harmony-R 1.2.4 results
```

## Running the sweep

Requires an `.h5ad` file with `obsm["X_pca"]` and an `obs` batch column. On a 16-CPU machine with the tahoe dataset staged as `tahoe-profile.h5ad`:

```bash
bash run_tikhonov.sh tahoe-profile.h5ad
```

The script runs `tikhonov-cli` once per line of `cmd-tikhonov.txt` with the Patikas flag set and writes JSON to `results/`.

## Comparing to harmony-R 1.2.4

```bash
python compare.py \
  --ours benchmarks/patikas/results \
  --theirs path/to/harmony2-ms/tahoe/benchmark/results \
  --out benchmarks/patikas/fig_scaling.png
```

`compare.py` loads both JSON directories, groups by `(batches_included, cells_included)` and plots median ± IQR runtime and peak memory for tikhonov and harmony-R 1.2.4.

## Omitted runs

The 4M, 8M and 16M cell runs of the Patikas sweep need 32–64 GB of RAM and are omitted. The default sweep ends at 1M and 2M cells.
