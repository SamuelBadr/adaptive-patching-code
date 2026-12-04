# Fig. 17(a): the compatible pairs of the BSE contraction against the cap, from the patching alone. Both factors, Γ
# (variables ω, ν, k) and F (ω, k, ν'), are patched as by the BSE driver with cap = FRAC × the factor's bond dimension
# at τ (the same fraction for both), split order `omega` (ω bits) or `cycle` (ω and the external frequency, ν for Γ
# and ν' for F, alternately). A Γ patch and an F patch are compatible when their ω ranges overlap; dropped patches
# take part in no pair. One row per (τ, order, FRAC).
#   julia --project=scripts scripts/pair_scan.jl data/vertices.h5 OUT.csv "τ ..." "omega cycle" "FRACS"
using Printf
include(joinpath(@__DIR__, "vertices.jl"))

src, out = ARGS[1], ARGS[2]
taus = parse.(Float64, split(ARGS[3])); orders = split(ARGS[4]); fracs = parse.(Float64, split(ARGS[5]))
trains = h5open(f -> Dict(n => read_train(f, n) for n in ("Gamma", "F")), src)
const R = length(trains["Gamma"])
other(n) = n == "F" ? :nup : :nu
"(ω range lo, hi, bond) of every patch that is kept."
omega_ranges(ps) = [(index_range(bits_of(pre, :omega), R)..., b) for (pre, b) in ps if b > 0]

open(out, "w") do io
    println(io, "rtol,order,frac,chi_gamma,chi_f,np_gamma,np_f,pairs,chip_gamma,chip_f,seconds")
    for τ in taus
        χ = Dict(n => maxbond(ttround(trains[n]; reltol = τ)) for n in keys(trains))
        for o in orders, fr in fracs
            t = @elapsed parts = Dict(n => omega_ranges(partition(trains[n], τ, round(Int, fr * χ[n]),
                                                                    split_order(o, other(n), R))) for n in keys(trains))
            G, F = parts["Gamma"], parts["F"]
            pairs = sum(count(f -> g[1] <= f[2] && f[1] <= g[2], F) for g in G)
            row = (τ, o, fr, χ["Gamma"], χ["F"], length(G), length(F), pairs, maximum(last, G), maximum(last, F), t)
            @printf(io, "%g,%s,%g,%d,%d,%d,%d,%d,%d,%d,%.1f\n", row...)
            @printf("τ %.0e %-5s f%.2f: Γ %d patches (χ_p %d of %d), F %d (%d of %d), %d pairs, %.0f s\n", τ, o, fr,
                    length(G), row[9], χ["Gamma"], length(F), row[10], χ["F"], pairs, t)
            flush(io); flush(stdout)
        end
    end
end
