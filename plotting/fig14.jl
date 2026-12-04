# Fig. 14: wall time of the element-wise product of the Matsubara bubble with patching (fastest χ_p per point) and
# without, against the tolerance τ, for β = 10, 100, 1000; (a) μ = 0, (b) μ = 1. Product only, 12 threads, AMD Ryzen 9
# 7900X (matsubara_bubble/results/fig14_pass2.jsonl, matsubara_bubble/product.jl). The product without patching at
# β = 1000, τ = 1e-9 did not fit into the 122 GB of the machine and has no row.
#   julia --project=plotting plotting/fig14.jl [OUTSTEM]        (from the repository root; default figures/fig14;
#   RESULTS: directory of fig14_pass2.jsonl, default matsubara_bubble/results)
using JSON
include(joinpath(@__DIR__, "paper_style.jl"))

rows = [JSON.parse(l) for l in eachline(joinpath(get(ENV, "RESULTS", "matsubara_bubble/results"), "fig14_pass2.jsonl"))]
out = length(ARGS) >= 1 ? ARGS[1] : "figures/fig14"
point(r) = (m = match(r"_mu(\d+)_b(\d+)_", r["file"]); (parse(Int, m[1]), parse(Int, m[2])))

paper_theme!()
const LW, MS = 1.2, 6
const BETAS = [10, 100, 1000]
const COLOR = Dict(10 => WONG[1], 100 => WONG[2], 1000 => WONG[3])
const YLIM = (1, 1e4)

fig = Figure(size = (425, 165), figure_padding = (2, 6, 2, 4))
axs = [Axis(fig[1, j]; xscale = log10, yscale = log10, xlabel = L"\tau", ylabel = j == 1 ? L"t\;[\mathrm{s}]" : "",
            xticks = pow_log_ticks(1e-10, 1e-5), yticks = pow_log_ticks(YLIM...), yticklabelsvisible = j == 1)
       for j in 1:2]
for (j, m) in enumerate((0, 1)), b in BETAS
    sel = [r for r in rows if point(r) == (m, b)]
    isempty(sel) && continue
    taus = sort(unique(Float64(r["tau"]) for r in sel))
    best = [minimum(r["time"] for r in sel if r["tau"] == x && r["method"] == "patched") for x in taus]
    scatterlines!(axs[j], taus, best; color = COLOR[b], marker = :circle, markersize = MS, linewidth = LW)
    mono = sort([(Float64(r["tau"]), Float64(r["time"])) for r in sel if r["method"] == "mono"])
    scatterlines!(axs[j], first.(mono), last.(mono); color = COLOR[b], marker = :rect, markersize = MS - 1,
                  linewidth = LW, linestyle = :dash, strokecolor = COLOR[b], strokewidth = 1, markercolor = :white)
end
for (j, ax) in enumerate(axs)
    limits!(ax, 10^-10.3, 10^-4.7, YLIM...)
    paneltag!(fig[1, j, TopLeft()], 'a' + j - 1)
end
linkyaxes!(axs...)
Legend(fig[1, 3],
       vcat([LineElement(color = COLOR[b], linewidth = LW) for b in BETAS],
            [[LineElement(color = :gray30, linewidth = LW), MarkerElement(marker = :circle, color = :gray30, markersize = MS)],
             [LineElement(color = :gray30, linewidth = LW, linestyle = :dash),
              MarkerElement(marker = :rect, color = :white, strokecolor = :gray30, strokewidth = 1, markersize = MS - 1)]]),
       vcat([latexstring("\\beta = $b") for b in BETAS], ["patching", "no patching"]))
colgap!(fig.layout, 1, 8)
save_paper(out, fig)
