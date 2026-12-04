# A dense parquet solution of the impurity model -> the BSE inputs in data/ (Sec. 6). The dense solution (U = 1.5,
# V = 1, half bandwidth 2, β = 1000, 1024 Matsubara frequencies per axis) was computed with the non-public solver of
# S. Rohshap et al., Phys. Rev. Research 7, 023087 (2025); extract_channel.jl copies one channel out of it.
#   vertices.h5:   Gamma, F (= Gamma + Phi) and Phi of the channel as fused QTTs (R cores of local dimension 8,
#                  s = b_omega + 2 b_nu + 4 b_nup, bit 1 most significant; data_re/data_im column-major), compressed
#                  from the dense arrays by sequential SVD at relative tolerance TOL (Frobenius, spread evenly over the
#                  cuts) and bond cap MAXBOND; G_re, G_im; attributes beta, R, channel;
#   reference.csv: the exact BSE right-hand side Phi(nu, nu', omega) = sum_k Gamma(nu, k, omega) chi(k, omega)
#                  F(k, nu', omega), chi(k, omega) = G(k) G(k + omega - N/2) / beta (periodic), from the dense arrays at
#                  sampled points (16 planes; 128 uniform and 128 central points each, blocks of 64);
#   bonds.csv:     the bond dimensions of the trains rounded to each relative tolerance (for the caps of the runs);
#   check.txt:     compression errors, the bonds per tolerance, and the exact BSE against the stored Phi.
#   CHANNEL=m julia -t N --project=scripts scripts/prepare/dense_to_bse.jl DENSE.h5 OUTDIR [TOL] [MAXBOND]
using HDF5, LinearAlgebra, Printf, Random

src, out = ARGS[1], ARGS[2]
TOL = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 1e-13
MAXBOND = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 4096
mkpath(out)
lines = String[]
note(s) = (println(s); flush(stdout); push!(lines, s))

# CHANNEL=m (or d): the particle-hole channel to convert (the d and m BSEs have the same form, Φ_r = Γ_r χ0 F_r with
# χ0 = G G/β); attribute "channel"
const CH = get(ENV, "CHANNEL", "d")
CH in ("d", "m") || error("CHANNEL must be d or m (the particle-particle channels need another bubble)")
β, R, Γd, Φd, G = h5open(src, "r") do f
    a = attributes(f)
    read(a["beta"]), read(a["R"]), read(f, "Gamma_$CH"), read(f, "Phi_$CH"), read(f, "G_re") .+ 1im .* read(f, "G_im")
end
N = 2^R; H = N ÷ 2
note(@sprintf("%s: channel %s, beta %g, R %d, %d GiB per array", src, CH, β, R, round(Int, sizeof(Γd) / 2^30)))

"Dense [x, y, z] (x = ν, y = ν', z = ω indices 1..N) -> tensor with one dimension of size 8 per level, s = b_z + 2b_x + 4b_y."
function fused_tensor(A)
    A30 = reshape(A, ntuple(_ -> 2, 3R))                 # dims: x bits LSB→MSB, y bits, z bits
    perm = vcat([[2R + (R - l + 1), R - l + 1, R + (R - l + 1)] for l in 1:R]...)   # (z_l, x_l, y_l), l = 1 MSB
    return reshape(permutedims(A30, perm), ntuple(_ -> 8, R))
end

"Sequential truncated SVD (discarded squared weight ≤ (tol‖A‖)²/(R−1) per cut, at most maxbond); returns cores and the discarded weight."
function compress(T; tol, maxbond)
    M = reshape(T, 1, :)
    per = (tol * norm(M))^2 / (R - 1)
    cores = Array{Float64,3}[]; χ = 1; disc = 0.0
    for l in 1:R-1
        M = reshape(M, χ * 8, :)
        F = svd(M)
        S = F.S
        k = length(S); tail = 0.0
        while k > 1 && tail + S[k]^2 <= per
            tail += S[k]^2; k -= 1
        end
        if k > maxbond
            tail += sum(abs2, @view S[maxbond+1:k]); k = maxbond
        end
        disc += tail
        push!(cores, reshape(F.U[:, 1:k], χ, 8, k))
        M = S[1:k] .* F.Vt[1:k, :]
        χ = k
        F = nothing; GC.gc()
    end
    push!(cores, reshape(M, χ, 8, 1))
    return cores, sqrt(disc)
end

"Bond dimension per relative tolerance from the stored singular values (rounding a train in canonical form)."
function bonds_per_tol(cores, tols)
    # right-to-left orthogonalize a copy, then the left-to-right sweep gives exact singular values per cut
    c = [copy(x) for x in cores]
    for l in R:-1:2
        χl, d, χr = size(c[l])
        Q, Rm = qr(transpose(reshape(c[l], χl, d * χr)))
        k = min(χl, d * χr)
        c[l] = reshape(transpose(Matrix(Q)[:, 1:k]), k, d, χr)
        c[l-1] = reshape(reshape(c[l-1], :, χl) * transpose(Rm[1:k, :]), size(c[l-1], 1), d, k)
    end
    spectra = Vector{Vector{Float64}}()
    nrm = norm(c[1])
    for l in 1:R-1
        χl, d, χr = size(c[l])
        F = svd(reshape(c[l], χl * d, χr))
        push!(spectra, copy(F.S))
        k = length(F.S)
        c[l] = reshape(F.U, χl, d, k)
        c[l+1] = reshape((F.S .* F.Vt) * reshape(c[l+1], χr, :), k, d, size(c[l+1], 3))
    end
    return [maximum(begin
                per = (τ * nrm)^2 / (R - 1); k = length(S); tail = 0.0
                while k > 1 && tail + S[k]^2 <= per
                    tail += S[k]^2; k -= 1
                end
                k
            end for S in spectra) for τ in tols]
end

function write_train(g, cores)
    g["count"] = length(cores)
    for (j, c) in enumerate(cores)
        h = create_group(g, @sprintf("%03d", j - 1))
        h["shape"] = collect(Int64, size(c))
        h["data_re"] = vec(c)
        h["data_im"] = zeros(length(c))
    end
end

trains = Dict{String,Vector{Array{Float64,3}}}()
bonds = Dict{String,Vector{Int}}()
tols = filter(t -> t >= TOL, [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14])
Fd = Γd .+ Φd
for (name, A) in (("Gamma", Γd), ("F", Fd), ("Phi", Φd))
    t0 = time()
    cores, disc = compress(fused_tensor(A); tol = TOL, maxbond = MAXBOND)
    GC.gc()
    trains[name] = cores
    # layout check: the fused train at (omega, nu, nu') against the dense array [nu, nu', omega]
    worst = 0.0
    for _ in 1:50
        x, y, z = rand(0:N-1, 3)
        v = ones(1, 1)
        for l in 1:R
            bit(i) = (i >> (R - l)) & 1
            v = v * cores[l][:, bit(z) + 2bit(x) + 4bit(y) + 1, :]
        end
        worst = max(worst, abs(v[1] - A[x+1, y+1, z+1]) / maximum(abs, A))
    end
    note(@sprintf("%-8s layout check, 50 random points: max |train − dense| / max|dense| = %.1e", name, worst))
    bs = bonds[name] = bonds_per_tol(cores, tols)
    note(@sprintf("%-8s compressed at tol %.0e (cap %d) in %.0f s: bonds %s, discarded %.1e relative",
                  name, TOL, MAXBOND, time() - t0, string([size(c, 3) for c in cores[1:end-1]]), disc / norm(A)))
    note("         max bond at relative tolerance " * join([@sprintf("%.0e: %d", τ, b) for (τ, b) in zip(tols, bs)], ", "))
end

h5open(joinpath(out, "vertices.h5"), "w") do f
    for (name, cores) in trains
        write_train(create_group(create_group(f, name), "cores"), cores)
    end
    f["G_re"] = real.(G); f["G_im"] = imag.(G)
    attributes(f)["beta"] = Float64(β); attributes(f)["R"] = R; attributes(f)["channel"] = CH
end
note("wrote $(joinpath(out, "vertices.h5"))")
open(joinpath(out, "bonds.csv"), "w") do io
    println(io, "rtol,Gamma,F,Phi")
    for (k, τ) in enumerate(tols)
        @printf(io, "%g,%d,%d,%d\n", τ, bonds["Gamma"][k], bonds["F"][k], bonds["Phi"][k])
    end
end

# exact BSE right-hand side from the dense arrays at sampled points; check against the stored Phi
rng = MersenneTwister(7)
omegas = sort(unique(vcat([H], randperm(rng, N)[1:15] .- 1)))       # 0-based ω indices
rows = Tuple{Int,Int,Int,Int,Float64}[]; block = 0
num = den = 0.0
for w in omegas
    chi = [G[k+1] * G[mod(k + w - H, N)+1] / β for k in 0:N-1]
    phi = Γd[:, :, w+1] * (real.(chi) .* Fd[:, :, w+1])
    global num += sum(abs2, phi .- Φd[:, :, w+1]); global den += sum(abs2, phi)
    pts = vcat([(rand(rng, 0:N-1), rand(rng, 0:N-1)) for _ in 1:128], [(rand(rng, H-64:H+63), rand(rng, H-64:H+63)) for _ in 1:128])
    for (p, (x, y)) in enumerate(pts)
        push!(rows, (block + (p - 1) ÷ 64, w, x, y, phi[x+1, y+1]))
    end
    global block += length(pts) ÷ 64
end
note(@sprintf("exact BSE vs stored Phi on %d full planes: rel L2 %.2e (|Im chi| max %.1e)", length(omegas), sqrt(num / den),
              maximum(abs, imag.([G[k+1] * G[mod(k + H - H, N)+1] for k in 0:N-1]))))
open(joinpath(out, "reference.csv"), "w") do io
    println(io, "block,omega,nu,nup,re,im")
    for (b, w, x, y, v) in rows
        @printf(io, "%d,%d,%d,%d,%.17e,%.17e\n", b, w, x, y, v, 0.0)
    end
end
note("reference: $(length(rows)) points, $block blocks, omegas $omegas")
open(io -> foreach(l -> println(io, l), lines), joinpath(out, "check.txt"), "w")
