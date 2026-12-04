# Matsubara bubble (Sec. 5.1, Figs. 13 and 14)

## Original scripts (Fig. 13)

By G. Grosso. `BubbleMatsubara.jl` computes the bare susceptibility of the 2D square lattice:
QTCI of G(k, iν), quantics Fourier transform to (r, τ), adaptive patching of the real-space indices, patched
element-wise product with PartitionedMPSs.jl, and the transform back to (q, iω). Parameters are set at the top of the
script. It loads `TCIAPartMPSConversion.jl` from `CODE_DIRECTORY` and activates a Julia environment in `WORK_DIR`;
both paths are those of the author's machine and need adjusting.

Three lines of the Fourier transforms are corrected here (marked in the script). The version used for Fig. 13(a–d, f)
evaluated the transform back to frequency on the fermionic grid (odd multiples of π/β) instead of the bosonic one,
flipped the frequency origin of G(−r, −τ) (an extra phase exp(−2πi j/N)) and lacked N^(−1/2) per factor. None of
this changes bond dimensions, patches or timings, so panels (a–d, f) and Fig. 14 stand. Panel (e), χ₀(q, 0), is
from the corrected back transform; its data are `results/fig13e_chi0_q0.h5` (a grid of 1024 × 1024 q points,
q_i = −π + 2π i/1024; real, in the convention χ₀ = 1/(N_k² β) Σ_k Σ_n G(k, iν_n) G(k + q, iν_n + iω)), checked against
the Lindhard function to about 1 %. `check_fourier.jl` compares the corrected transforms with the exact χ₀ at R = 3
(agreement to 1e-13, no fitted factor):

```
julia --project=bubble/build_inputs matsubara_bubble/check_fourier.jl matsubara_bubble/BubbleMatsubara.jl
```

## Fig. 14: timing of the element-wise product

`PartitionedMPSs.elemmul` passes the truncation only to its final rounding; the zip-up inside runs at the default
cutoff 1e-25, i.e. untruncated, with and without patching. Fig. 14 was therefore measured again, for the product only,
with the kernels of Fig. 15 (`../bubble/src/PatchedProduct.jl`: SVD patching with a global budget, truncating zip-up,
merge).

- `inputs.jl`: the two factors G(r, τ̄) and G(-r, -τ̄) as in `BubbleMatsubara.jl` (QTCI of G(k, iν) at tolerance τ,
  Fourier transforms with cutoff τ²), R = 13, saved with the patch split order (real-space digits first). Untimed.

  ```
  OPENBLAS_NUM_THREADS=1 julia -t 6 --project=bubble/build_inputs matsubara_bubble/inputs.jl out 13 \
    "0:10:1e-5 0:10:1e-7 0:10:1e-9 0:100:1e-5 0:100:1e-7 0:100:1e-9 0:1000:1e-5 0:1000:1e-7 0:1000:1e-9 \
     1:10:1e-5 1:10:1e-6 1:10:1e-7 1:100:1e-5 1:100:1e-6 1:100:1e-7"
  ```

  The largest point (μ = 0, β = 1000, τ = 1e-9) takes about 4.5 h and 12 GB.
- `product.jl`: times the product without patching and with patching at the given caps, one JSON line per run.
  Both truncation thresholds are relative to the norm of the product, which `product.jl` estimates first from
  monolithic products at τ = 1e-3 (`norm estimate` lines in the log). This estimate is not part of the timings
  (1 to 46 s per point, 4 to 34 % of the best patched time); both methods use the same estimate.
- Runs (AMD Ryzen 9 7900X, quiet machine): a single-threaded scan of χ_p = 64 … 1024 (32 … 1024 at β = 10) picked the
  fastest cap per point; the published pass then ran each point alone with 12 threads, without patching and at that
  cap, half of it and twice it (32 … 256):

  ```
  OPENBLAS_NUM_THREADS=12 PASS=2 julia -t 12 --project=bubble matsubara_bubble/product.jl \
    out/matsubara_R13_mu0_b100_tol1e-07.h5 "32 64 128" >> fig14_pass2.jsonl
  ```

- Extra points (same machine and settings): μ = 1 at τ = 1e-9 and 1e-10, μ = 0 at τ = 1e-10 (all β), and, for
  β ≥ 100, the caps √2 above and below the best one (91 and 181, or 45 and 91 at μ = 1, β = 100, τ = 1e-7).
  Their inputs were built with `inputs_ckpt.jl` (the same construction with checkpoints, so that a long build survives
  a restart); the QTCI of μ = 0, β = 1000, τ = 1e-10 was stopped after 7 sweeps (`MAXITER=7`), its pivot error being
  below τ from sweep 4 on.
- `results/fig14_pass2.jsonl`: all 110 rows of Fig. 14 (22 points; three caps per point at β = 10, five at
  β ≥ 100; the figure shows the fastest). Without patching, μ = 0, β = 1000, τ = 1e-9 did not fit into the 122 GB of
  the machine (the kernel stopped it at 116 GB), and μ = 0, β = 1000, τ = 1e-10 and μ = 1, β = 100, τ ≤ 1e-9, whose
  inputs have larger bond dimensions, were not run; these points have no row without patching.
- The `dist_to_mono` values in the rows use ⟨X,X⟩ + ⟨Y,Y⟩ − 2 Re⟨X,Y⟩, which cannot resolve distances below about
  1e-8 relative; they are not used. The accuracy quoted in the paper comes from separate checks (exact product on an
  R = 9 grid, ITensorMPS at R = 13) with the difference of the trains.
