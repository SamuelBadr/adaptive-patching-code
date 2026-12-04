# Fig. 16: the patches of the vertices at tolerance TAU, as the BSE driver makes them, with the ω and external-frequency
# split order of the BSE runs (Γ and Φ: ω1 ν1 ω2 ν2 …; F: ω1 ν'1 ω2 ν'2 …; Φ, the result of the contraction, with its
# own patches for comparison). Per vertex and cap fraction (cap = fraction × the vertex's bond dimension at TAU) a group
# "<name>_f<frac>" with omega_lo, omega_hi, x_lo, x_hi (0-based index ranges, inclusive; x = ν, or ν' for F), bond (0:
# dropped) and depth of every patch.
#   julia --project=scripts scripts/fig16_patches.jl data/vertices.h5 OUT.h5 TAU "FRACS"
using Printf
include(joinpath(@__DIR__, "vertices.jl"))

src, out = ARGS[1], ARGS[2]
const TAU = parse(Float64, ARGS[3]); const FRACS = parse.(Float64, split(ARGS[4]))
names = ("Gamma", "F", "Phi")
trains = h5open(f -> Dict(n => read_train(f, n) for n in names), src)
const R = length(trains["Gamma"])
other(n) = n == "F" ? :nup : :nu

h5open(out, "w") do f
    attributes(f)["tau"] = TAU; attributes(f)["R"] = R
    attributes(f)["layout"] = "0-based index ranges, inclusive; Gamma and Phi: x = nu; F: x = nu'"
    for n in names
        χ = maxbond(ttround(trains[n]; reltol = TAU))
        attributes(f)["$(n)_bond"] = χ
        for fr in FRACS
            cap = round(Int, fr * χ)
            t = @elapsed ps = partition(trains[n], TAU, cap, split_order("cycle", other(n), R))
            ωr = [index_range(bits_of(pre, :omega), R) for (pre, _) in ps]
            xr = [index_range(bits_of(pre, other(n)), R) for (pre, _) in ps]
            g = create_group(f, @sprintf("%s_f%g", n, fr))
            attributes(g)["cap"] = cap
            g["omega_lo"] = first.(ωr); g["omega_hi"] = last.(ωr); g["x_lo"] = first.(xr); g["x_hi"] = last.(xr)
            g["bond"] = [b for (_, b) in ps]; g["depth"] = [length(pre) for (pre, _) in ps]
            b = [b for (_, b) in ps if b > 0]
            @printf("%s χ %d cap %.2f (%d): %d patches (%d dropped), bonds %d–%d, depths %d–%d, %.0f s\n", n, χ, fr, cap,
                    length(b), length(ps) - length(b), minimum(b), maximum(b), minimum(length(pre) for (pre, _) in ps),
                    maximum(length(pre) for (pre, _) in ps), t)
            flush(stdout)
        end
    end
end
