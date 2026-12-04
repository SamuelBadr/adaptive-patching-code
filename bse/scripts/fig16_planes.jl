# Fig. 16: the vertices Γ, F, Φ on three planes, as signed real arrays (the vertices are real at half filling; checked):
# *_w0 [ν, ν'] at ω = 0, *_nup0 [ω, ν] at ν' = π/β, *_nu0 [ω, ν'] at ν = π/β, and the bubble chi0 [ω, ν].
# Matsubara indices: 0-based array index i ↔ n = i - N/2, ν = π(2n + 1)/β, ω = 2πn/β.
#   julia --project=scripts scripts/fig16_planes.jl data/vertices.h5 OUT.h5
include(joinpath(@__DIR__, "vertices.jl"))

src, out = ARGS
trains, G, β, R, CH = h5open(src, "r") do f
    Dict(n => read_train(f, n) for n in ("Gamma", "F", "Phi")), read(f, "G_re") .+ 1im .* read(f, "G_im"),
    read(attributes(f)["beta"]), read(attributes(f)["R"]), read(attributes(f)["channel"])
end
const N = 2^R
bit(i, l) = (i >> (R - l)) & 1

"Dense plane with `fixed` ∈ (:omega, :nu, :nup) at 0-based index i0, as a matrix over the other two (in ω, ν, ν' order)."
function plane(tt, fixed, i0)
    a, b = [v for v in (:omega, :nu, :nup) if v != fixed]
    red = TT([begin
                  c = tt[l]
                  out = zeros(ComplexF64, size(c, 1), 4, size(c, 3))
                  for ba in 0:1, bb in 0:1
                      s = bit(i0, l) << SHIFT[fixed] | ba << SHIFT[a] | bb << SHIFT[b]
                      out[:, ba+2bb+1, :] = c[:, s+1, :]
                  end
                  out
              end for l in 1:R])
    v = ttdense(red)                                       # index Σ_l d_l 4^(R-l), d_l = b_a + 2 b_b
    M = zeros(ComplexF64, N, N)
    for p in 0:4^R-1
        ia = 0; ib = 0; q = p
        for l in R:-1:1
            d = q & 3; q >>= 2
            ia |= (d & 1) << (R - l); ib |= (d >> 1) << (R - l)
        end
        M[ia+1, ib+1] = v[p+1]
    end
    M
end

function realpart(M, name)
    m = maximum(abs, imag.(M)) / maximum(abs, M)
    m < 1e-10 || error("$name: imaginary part $m of the maximum")
    real.(M)
end

h = N ÷ 2
h5open(out, "w") do f
    attributes(f)["beta"] = β; attributes(f)["R"] = R; attributes(f)["U"] = 1.5; attributes(f)["channel"] = CH
    attributes(f)["layout"] = "signed real planes; 0-based index i <-> n = i - N/2; nu = pi(2n+1)/beta, omega = 2 pi n/beta"
    for n in ("Gamma", "F", "Phi")
        f["$(n)_w0"] = realpart(plane(trains[n], :omega, h), n)
        f["$(n)_nup0"] = realpart(plane(trains[n], :nup, h), n)
        f["$(n)_nu0"] = realpart(plane(trains[n], :nu, h), n)
    end
    f["chi0"] = realpart([G[k+1] * G[mod(k + w - h, N)+1] / β for w in 0:N-1, k in 0:N-1], "chi0")
end
println("wrote $out")
