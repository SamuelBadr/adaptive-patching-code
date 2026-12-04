# Adaptive patching for tensor trains: code

Code, results and plotting scripts for the following parts of

> G. Grosso, S. Badr, M. K. Ritter, S. Rohshap, A. Kauch, M. Wallerberger, J. von Delft, H. Shinaoka,
> *Adaptive Patching for Tensor Train Computations*, arXiv:2602.22372.

This code is archived on Zenodo, [doi:10.5281/zenodo.25398661](https://doi.org/10.5281/zenodo.25398661).

| Paper | What | Code | Results |
|---|---|---|---|
| Sec. 3, e.g. Fig. 8 | patched QTCI of the 2D Green's function | `green2d/` | |
| Sec. 5.1, Figs. 13 and 14 | patched element-wise product of the Matsubara bubble | `matsubara_bubble/` | `matsubara_bubble/results/` (Fig. 13(e), Fig. 14) |
| Sec. 5.2, Fig. 15 | patched element-wise product of the real-frequency bubble against the bond cap χ_p | `bubble/` | `bubble/results/` |
| App. E, Fig. 22 | patching and alternating cross interpolation (ACI) for the same product | `bubble/` | `bubble/results/` |
| Sec. 6, Fig. 16 | vertices of the single-impurity Anderson model and their patches | `bse/` | `bse/results/` |
| Sec. 6, Fig. 17 | patched and monolithic Bethe-Salpeter contraction: pairs, time, peak memory | `bse/` | `bse/results/` |

`plotting/` makes Figs. 14, 15, 16, 17 and 22 from the results (`figures/`). `green2d/` and the original scripts in
`matsubara_bubble/` are those of G. Grosso as used for the paper, built on
[TCIAlgorithms.jl](https://github.com/tensor4all/TCIAlgorithms.jl) and
[PartitionedMPSs.jl](https://github.com/tensor4all/PartitionedMPSs.jl), included as they are; Fig. 14 was measured
again with the kernels of `bubble/` (`matsubara_bubble/README.md`).

The input data are on Zenodo, [doi:10.5281/zenodo.24831862](https://doi.org/10.5281/zenodo.24831862); `./fetch_data.sh` downloads them into `bse/data/` and `bubble/data/`
and checks their SHA-256 sums. Requirements: Julia 1.13 (results: 1.13.1), Rust (results: rustc 1.99.1), Python 3
(standard library only), Linux for the memory measurements.

## `bse/`: Bethe-Salpeter contraction (Sec. 6)

A Rust program (`src/`) built on [tensor4all-rs](https://github.com/tensor4all/tensor4all-rs) at commit `dcc91f5` with
three changes (`tensor4all-rs.patch`): a bond cap and SVD policy for the zip-up start of the variational fit, an
O(χ³) instead of O(χ⁴) loop for the norm of a tensor train, and one retry of a failed SVD on the rescaled matrix
(successful SVDs are unchanged). One run is one contraction, monolithic or patched, of
the magnetic-channel vertices in `data/vertices.h5`, checked against the exact contraction at the 4096 points of
`data/reference.csv`. These lie on 16 planes of fixed ω (ω = 0 and 15 random ones); on each plane 128 points are
drawn uniformly over the (ν, ν') plane and 128 from the central 128 × 128 block, where the vertices vary most. The
reported error is the relative L2 error over these points, all weighted equally (`scripts/prepare/dense_to_bse.jl`).

```sh
cd bse
./setup.sh                    # clones tensor4all-rs at dcc91f5 and applies the patch
cargo build --release
python3 scripts/run.py r1e-8_ib8_mono r1e-8_ib7_f0.7_omega      # about a minute each on 12 cores
```

`scripts/run.py` runs contractions given by their labels: `r1e-10_ib9_f0.2_cycle_bt12` is input tolerance τ = 1e-10,
start bond 9 of the variational fit, cap χ_p = 0.2 χ (χ from `data/bonds.csv`), patches split alternately along ω and
the external frequency (`omega`: along ω only), bubble tolerance 1e-12; `mono` is the unpatched contraction. A suffix
`_rep<tag>` marks a repeat; `_repprof` also records the memory of the process over time. Each run appends a row to
`out/runs.csv` (12 threads; `THREADS` and `OUT` change that). `python3 scripts/summarize.py out/runs.csv out` makes the
tables of Fig. 17 from them.

The published runs are in `results/runs.csv`, one row per run, on an AMD Ryzen 9 7900X (12 threads, 122 GB) except
ten at τ ≤ 1e-11, among them the two largest monolithic contractions, which were run for their memory on a node with
1.1 TB (AMD EPYC 9654). They were made with an earlier
version of the program that did the same computation and are given in the column layout of the current one. To repeat
all of them: `python3 scripts/run.py $(tail -n +2 results/runs.csv | cut -d, -f1 | sort -u)`; the monolithic runs at
τ = 1e-12 and 1e-13 need 117 and 236 GB. `results/summary.csv` and `configs.csv` come from
`python3 scripts/summarize.py`; `results/traces/` holds the memory over time of three runs at τ = 1e-10.

The Julia scripts (environment: `julia --project=scripts -e 'using Pkg; Pkg.instantiate()'`):

| Result | Command (from `bse/`) |
|---|---|
| Fig. 16 planes | `julia --project=scripts scripts/fig16_planes.jl data/vertices.h5 out/fig16_planes.h5` |
| Fig. 16 patches (`results/fig16_patches.h5`) | `julia --project=scripts scripts/fig16_patches.jl data/vertices.h5 out/fig16_patches.h5 1e-10 "0.45 0.35 0.25"` |
| Fig. 17(a) pairs (`results/pairs_1e-10_*.csv`) | `julia --project=scripts scripts/pair_scan.jl data/vertices.h5 out/pairs_1e-10_omega.csv 1e-10 omega "0.9 0.8 0.7 0.6 0.5 0.45 0.4 0.35 0.3 0.25"`, and the same with `cycle` |

`data/vertices.h5`, `reference.csv`, `bonds.csv` and the conversion log `check.txt` were made from a dense parquet
solution of the impurity model (U = 1.5, V = 1, half bandwidth 2, β = 1000, 1024 Matsubara frequencies per axis)
computed with the solver of S. Rohshap et al., Phys. Rev. Research 7, 023087 (2025), which is not public, by
`scripts/prepare/extract_channel.jl` and `scripts/prepare/dense_to_bse.jl`. The vertices were then stored under the
names `Gamma_d`, `F_d`, `Phi_d` that `check.txt` uses; they are now `Gamma`, `F`, `Phi`.

## `bubble/`: element-wise product of the real-frequency bubble (Sec. 5.2, App. E)

Julia scripts. The patched product, the unpatched product with the same kernels and the merge are in
`src/PatchedProduct.jl`; ACI is [AlternatingCrossInterpolation.jl](https://github.com/tensor4all/AlternatingCrossInterpolation.jl)
at commit `969373d`.

```sh
cd bubble
julia --project=. -e 'using Pkg; Pkg.instantiate()'
OPENBLAS_NUM_THREADS=12 julia -t 12 --project=. scripts/fig15.jl "0.3:1 0.3:10 0.3:100 0.3:1000 0.2:100 0.1:100"
OPENBLAS_NUM_THREADS=12 julia -t 12 --project=. scripts/front.jl "0.1:100" "61 142"
OPENBLAS_NUM_THREADS=12 julia -t 12 --project=. scripts/front.jl "0.3:100" "61 81"
OPENBLAS_NUM_THREADS=12 julia -t 12 --project=. scripts/aci_vs_patched.jl "0.1:100 0.2:100 0.3:100"
```

The scripts append to `out/*.jsonl`; the published results are in `results/` (AMD Ryzen 9 7900X, 12 threads).
`fig15.jl` makes two passes itself and `aci_vs_patched.jl` was run twice; the plots take the shorter time of each
configuration (for δ = 0.1, the shortest of four runs). In Fig. 22, each line connects the fastest runs at each error
over all configurations of a method; patched runs with a single pair (a cap at or above the bond dimension of the
inputs: χ_p ≥ 756 at δ = 0.1, ≥ 187 at δ = 0.3, and 869 and 215 in the patched-ACI scans) are left out. Runs: zip-up
τ = 3e-2 … 1e-3 at χ_p = 61, 142 (δ = 0.1) and 61, 81 (δ = 0.3), plus the χ_p scans of Fig. 15 at τ = 1e-2;
patched ACI at χ_p = 142, 376 (δ = 0.1) and 81 (δ = 0.3) with τ_ACI = τ/30 … τ/300, plus scans at τ = 1e-2,
τ_ACI = 1e-4; monolithic ACI τ_ACI = 1e-3 … 1e-6. All thresholds are relative to the norm (ACI: the largest
absolute value) of the exact product, computed beforehand and not timed. The δ = 0.1 front has two more runs: its monolithic points again on a quiet machine
(`scripts/front.jl "0.1:100" "" ""`), and the monolith at τ = 3e-2 with the patched point χ_p = 142, τ = 1e-3
(`scripts/front.jl "0.1:100" "142" "1e-3" "3e-2"`); both also repeat the ACI points.

`build_inputs/build_inputs.jl` builds the input files by tensor cross interpolation and a quantics Fourier transform:
`OPENBLAS_NUM_THREADS=12 julia -t 12 --project=build_inputs build_inputs/build_inputs.jl out/inputs "0.3:1000"`. TCI
draws random pivots (seeded), so rebuilt inputs can differ slightly with the number of threads; the benchmarks use the
published files.

## `plotting/`: the figures

```sh
julia --project=plotting -e 'using Pkg; Pkg.instantiate()'
julia --project=plotting plotting/fig14.jl
julia --project=plotting plotting/fig15.jl
julia --project=plotting plotting/fig16.jl bse/out/fig16_planes.h5
julia --project=plotting plotting/fig17.jl
julia --project=plotting plotting/fig22.jl
```

From the repository root; the scripts read `bse/results/`, `bubble/results/` and `matsubara_bubble/results/` (`RESULTS` selects another
directory)
and write to `figures/`.

## Checks

Before release, with this code and the published data:

- Fig. 15 and App. E: the δ = 0.3, β = 100 point of `fig15.jl`, `front.jl` and the patched-ACI scan of
  `aci_vs_patched.jl`, rerun with this code and with the code that produced the results (3 threads each, same machine):
  identical bond dimensions, patch and pair counts and errors. The input at δ = 0.3, β = 1000 rebuilt with
  `build_inputs.jl` and with its previous version (3 threads each): bit-identical, with the bond dimensions and split
  order of the published file.
- Sec. 6: five runs at τ = 1e-7, 1e-8 and 1e-10 (monolithic, ω and ω,ν patches; two of them repeated with a fresh
  build from `setup.sh`): the same patches, pairs and output bond dimensions as the published rows, and the same errors (to the
  sixth digit at τ = 1e-10, within the spread of the published repeats). The Fig. 16 planes and patches and the
  τ = 1e-10 pair scans regenerated from `vertices.h5`: identical. `scripts/run.py` gives every published row its caps,
  split order and bubble tolerance from its label.
- All five figures plotted from the results (14, 15, 16, 17, 22) are pixel-identical to the paper's (17 Nov 2026).

Times depend on the machine and its load; the published timings were taken on an otherwise idle machine, with repeats.

## License

MIT (see `LICENSE`). tensor4all-rs, which `bse/setup.sh` downloads, is MIT-licensed as well.
