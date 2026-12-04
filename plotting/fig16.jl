# Fig. 16: the vertices of the magnetic channel and their patches at τ = 1e-10, cap 0.25 χ (bse/results/fig16_patches.h5,
# bse/scripts/fig16_patches.jl), on planes computed from the vertices (bse/scripts/fig16_planes.jl):
#   top row:    Γ_m + U, F_m + U, Φ_m at ω = 0 on the (ν, ν') plane, with the patch boundaries crossing it
#   bottom row: Γ_m + U on (ω, ν) at ν' = π/β, F_m + U on (ω, ν') at ν = π/β, Φ_m on (ω, ν) at ν' = π/β, all patches
# One colour scale for all panels, saturated at ±2 (only the corners of F at ω = 0 reach beyond it). Window
# |ν|, |ν'|, |ω| ≤ πN/(2β), the largest in which no transfer frequency leaves the box.
#   julia --project=plotting plotting/fig16.jl PLANES.h5 [OUTSTEM]        (from the repository root; default figures/fig16)
using CairoMakie, HDF5, LaTeXStrings, Printf
include(joinpath(@__DIR__, "paper_style.jl"))
const attrs = HDF5.attributes

planes = ARGS[1]
out = length(ARGS) >= 2 ? ARGS[2] : "figures/fig16"
const patches = "bse/results/fig16_patches.h5"
const FRAC = "0.25"

f = h5open(planes, "r")
β = read(attrs(f)["beta"]); R = read(attrs(f)["R"]); U = read(attrs(f)["U"])
const Λ = -U                      # the bare vertex of the magnetic channel
N = 2^R; h = N ÷ 2
νs = [π * (2(i - h) + 1) / β for i in 0:N-1]
ωs = [2π * (i - h) / β for i in 0:N-1]
const WMAX = π * N / (2β)
iν = findall(x -> abs(x) <= WMAX, νs); iω = findall(x -> abs(x) <= WMAX, ωs)
# lower and upper cell edges of 0-based index ranges
νedge(lo, hi) = (π * (2(lo - h)) / β, π * (2(hi - h) + 2) / β)
ωedge(lo, hi) = (2π * (lo - h - 0.5) / β, 2π * (hi - h + 0.5) / β)
tiles(name) = h5open(patches, "r") do g
    p = g["$(name)_f$FRAC"]
    (ωlo = read(p["omega_lo"]), ωhi = read(p["omega_hi"]), xlo = read(p["x_lo"]), xhi = read(p["x_hi"]), bond = read(p["bond"]))
end
τ = h5open(p -> read(attrs(p)["tau"]), patches)

#  (name, plane dataset, shift, title, x label, y label, kind of patch overlay)
panels = [
    ("Gamma", "Gamma_w0", Λ, "\\Gamma_\\mathrm{m} + U,\\; \\omega=0", L"\nu", L"\nu'", :xcut),     # Γ splits ν: vertical lines
    ("F", "F_w0", Λ, "F_\\mathrm{m} + U,\\; \\omega=0", L"\nu", L"\nu'", :ycut),                   # F splits ν': horizontal lines
    ("Phi", "Phi_w0", 0.0, "\\Phi_\\mathrm{m},\\; \\omega=0", L"\nu", L"\nu'", :xcut),
    ("Gamma", "Gamma_nup0", Λ, "\\Gamma_\\mathrm{m} + U,\\; \\nu'=\\pi/\\beta", L"\omega", L"\nu", :tiles),
    ("F", "F_nu0", Λ, "F_\\mathrm{m} + U,\\; \\nu=\\pi/\\beta", L"\omega", L"\nu'", :tiles),
    ("Phi", "Phi_nup0", 0.0, "\\Phi_\\mathrm{m},\\; \\nu'=\\pi/\\beta", L"\omega", L"\nu", :tiles),
]
data = [begin
            A = read(f[ds]) .- sh
            kind == :tiles ? A[iω, iν] : A[iν, iν]
        end for (_, ds, sh, _, _, _, kind) in panels]
close(f)
const SAT = 2.0
lim = min(SAT, maximum(maximum(abs, A) for A in data))
const CMAP = cgrad(:RdBu)

paper_theme!()
fig = Figure(size = (WIDTH_PT, 330), figure_padding = (3, 8, 3, 3))
local hm
for (k, ((name, _, _, t, xl, yl, kind), A)) in enumerate(zip(panels, data))
    row, col = (k - 1) ÷ 3 + 1, (k - 1) % 3 + 1
    ax = Axis(fig[row, col]; title = latexstring(t), xlabel = xl, ylabel = yl, xlabelpadding = 0, ylabelpadding = 0,
              aspect = 1, xticks = -1:1:1, yticks = -1:1:1)
    xs = kind == :tiles ? ωs[iω] : νs[iν]
    global hm = heatmap!(ax, xs, νs[iν], A; colormap = CMAP, colorrange = (-lim, lim), lowclip = CMAP[0.0],
                         highclip = CMAP[1.0], rasterize = 4)
    T = tiles(name)
    style = (color = (:black, 0.55), linewidth = 0.4)
    if kind == :tiles
        for j in eachindex(T.bond)
            x0, x1 = ωedge(T.ωlo[j], T.ωhi[j]); y0, y1 = νedge(T.xlo[j], T.xhi[j])
            lines!(ax, [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]; style...)
        end
    else
        # the patches whose ω range contains ω = 0 cut this plane along ν (Γ, Φ) or ν' (F)
        cuts = unique(vcat([collect(νedge(T.xlo[j], T.xhi[j])) for j in eachindex(T.bond) if T.ωlo[j] <= h <= T.ωhi[j]]...))
        kind == :xcut ? vlines!(ax, cuts; style...) : hlines!(ax, cuts; style...)
    end
    limits!(ax, -WMAX, WMAX, -WMAX, WMAX)
    # tag above the top-left corner, outside the axis (patch boundaries cover the whole panel)
    paneltag!(fig[row, col, TopLeft()], 'a' + k - 1)
    @printf("%s %s: %d patches, bonds %d–%d\n", name, kind, count(>(0), T.bond), minimum(filter(>(0), T.bond)), maximum(T.bond))
end
Colorbar(fig[1:2, 4], hm; width = 7, ticks = LinearTicks(5), tellheight = false, height = Relative(0.85))
colgap!(fig.layout, 8); rowgap!(fig.layout, 6)
save_paper(out, fig)
println("τ = $τ, cap fraction $FRAC, colour scale ±$(round(lim, sigdigits = 3))")
