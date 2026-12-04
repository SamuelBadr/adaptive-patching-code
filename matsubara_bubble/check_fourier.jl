# Check of the Fourier transforms of BubbleMatsubara.jl at R = 3 (exact G(k, iν), no TCI, no patching): its
# fourier_to_real and bubble_momentum (extracted from the release file) must give, with NO fitted factor,
#   χ0(q, iω_m) = 1/(N² β) Σ_k Σ_n G(k, iν_n) G(k+q, iν_n + iω_m)   (frequency and momentum indices cyclic, N = 2^R)
# for every output column y, with ω_m = 2π m/β, m = y - N/2.
#   julia --project=bubble/build_inputs matsubara_bubble/check_fourier.jl matsubara_bubble/BubbleMatsubara.jl   (from the repository root)
using ITensors, ITensorMPS, LinearAlgebra, Printf
using Quantics: Quantics
src = read(ARGS[1], String)
grab(name) = (i = findfirst("function $name(", src).start; j = findnext("\nend\n", src, i).stop; src[i:j])
pref = join(filter(l -> startswith(l, "ft_prefactor(") || startswith(l, "back_ft_prefactor("), split(src, '\n')), "\n")
const DIM, XI = 3, 1
eval(Meta.parseall(pref * "\n" * join(grab.(["build_momentum_sites", "build_real_sites", "fourier_to_real",
                                              "bubble_momentum"]), "\n")))
ITensorMPS.MPS(m::MPS) = m
funcEvaluations(m) = 0

const R, N, β, μ, TOL = 3, 8, 10.0, 1.0, 1e-12
bits(v) = [(v >> (R - b)) & 1 for b in 1:R]
kv(i) = -π + 2π * i / N
G(ix, iy, n) = 1 / (im * (2n + 1 - N) * π / β + μ + 2cos(kv(ix)) + 2cos(kv(iy)))
ms, rs = build_momentum_sites(R), build_real_sites(R)
Gk = zeros(ComplexF64, fill(2, 3R)...)
for ix in 0:N-1, iy in 0:N-1, n in 0:N-1
    Gk[(vcat(collect(Iterators.flatten(zip(bits(ix), bits(iy)))), bits(n)) .+ 1)...] = G(ix, iy, n)
end
mps = MPS(Gk, ms.sites_knu; cutoff = 0.0)
dense(m, s) = Array(reduce(*, [m[i] for i in 1:length(m)]), s...)
P = dense(fourier_to_real(mps, -1, R, β, TOL, rs), rs.sites_rtau) .* dense(fourier_to_real(mps, +1, R, β, TOL, rs), rs.sites_rtau)
Q = dense(bubble_momentum(MPS(P, rs.sites_rtau; cutoff = 0.0), R, β, TOL, ms)[1], ms.sites_knu)
worst = 0.0
for y in 0:N-1
    m = y - N ÷ 2
    out = [Q[(vcat(collect(Iterators.flatten(zip(bits(qx), bits(qy)))), bits(y)) .+ 1)...] for qx in 0:N-1, qy in 0:N-1]
    # q index: same grid as k (origin -π), so k + q has index ix + qx - N/2
    ref = [sum(G(ix, iy, n) * G(mod(ix + qx - N ÷ 2, N), mod(iy + qy - N ÷ 2, N), mod(n + m, N))
               for ix in 0:N-1, iy in 0:N-1, n in 0:N-1) / (N^2 * β) for qx in 0:N-1, qy in 0:N-1]
    e = norm(out - ref) / norm(ref)
    global worst = max(worst, e)
    @printf("y = %d (ω = %+d·2π/β): relative difference to the exact χ0, no fitted factor: %.1e\n", y, m, e)
end
@printf("worst: %.1e\n", worst)
