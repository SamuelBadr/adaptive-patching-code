# Fig. 17: patched against monolithic BSE contraction (Sec. 6). Two columns:
#   left, against the degree of patching χ/χ_p at τ = 1e-10 (one shared x axis):
#     (a) number of compatible pairs from the patching alone (bse/results/pairs_1e-10_*.csv, bse/scripts/pair_scan.jl),
#         with the lines (χ/χ_p)^3 and (χ/χ_p)^4, and the measured runs beyond the scan;
#     (c) time (including the patching of the inputs) and peak memory of every patched configuration relative to the
#         fastest monolith; per degree of patching the shortest time and the least memory;
#   right, against the size of the problem:
#     (b) peak memory of the contraction against the bond dimension χ of F (τ = 1e-7 … 1e-13): fastest monolith and
#         the patched configuration with the least memory, per split order; dashed line: 64 GB (1 GB = 2^30 bytes);
#     (d) resident memory of the whole process against the elapsed time for three runs at τ = 1e-10
#         (bse/results/traces/).
# Configurations on target (error ≤ 2τ) from bse/results/{summary,configs}.csv (bse/scripts/summarize.py). χ/χ_p: bond
# dimension of a factor without patching over its largest patch bond dimension, for the factor that is reduced less.
#   julia --project=plotting plotting/fig17.jl [OUTSTEM]        (from the repository root; default figures/fig17;
#   RESULTS: data directory, default bse/results)
using CairoMakie, CSV, DataFrames, LaTeXStrings, Printf, Statistics
include(joinpath(@__DIR__, "paper_style.jl"))

const D = get(ENV, "RESULTS", "bse/results")
out = length(ARGS) >= 1 ? ARGS[1] : "figures/fig17"
profiles = ["r1e-10_ib13_mono_bt12_repprof", "r1e-10_ib9_f0.7_omega_bt12_repprof", "r1e-10_ib9_f0.45_cycle_bt12_repprof"]
const BLACK = colorant"black"; const BLUE = WONG[1]; const GREEN = WONG[3]; const RED = colorant"#D55E00"
const MEMLINE = 64.0                                      # GB (2^30 bytes), memory of a typical workstation (panel b)
methods = [("mono", BLACK, "monolith"), ("omega", BLUE, L"\omega\text{ patches}"),
           ("cycle", GREEN, L"\omega,\nu\text{ patches}")]
S = CSV.read("$D/summary.csv", DataFrame; missingstring = ["", "nan"])
C = CSV.read("$D/configs.csv", DataFrame; missingstring = ["", "nan"])
P = vcat([CSV.read("$D/pairs_1e-10_$o.csv", DataFrame) for o in ("omega", "cycle")]...)
runs = CSV.read("$D/runs.csv", DataFrame)
P.x = 1 ./ max.(P.chip_gamma ./ P.chi_gamma, P.chip_f ./ P.chi_f)
C.x = 1 ./ max.(C.bond_gamma ./ C.root_gamma, C.bond_f ./ C.root_f)
@assert all(C.err .<= 2 .* C.rtol)
@assert all(C.mem .> 0) && all(C.t .> 0)

paper_theme!()
fig = Figure(size = (WIDTH_PT, 410), figure_padding = (2, 6, 2, 2))
const MS = 7; const LW = 1.4
# legend in two halves (colours: methods; markers: quantities), one above each column
lg = fig[0, 1:2] = GridLayout()
Legend(lg[1, 1], [LineElement(color = c, linewidth = LW) for (_, c, _) in methods], [l for (_, _, l) in methods];
       orientation = :horizontal, colgap = 12)
Legend(lg[2, 1], [MarkerElement(color = :gray30, marker = m, markersize = MS) for m in (:utriangle, :circle, :rect)],
       [L"N_{\mathrm{pair}}", L"\text{time}", L"\text{peak memory}"]; orientation = :horizontal, colgap = 12)
rowgap!(lg, 0)
xr = ([1, 1.5, 2, 3, 4, 5], latexstring.(["1", "1.5", "2", "3", "4", "5"]))
const XMAX = 5.0

# Markers mean one quantity throughout: triangles N_pair, circles time, squares peak memory.
const MP = :utriangle; const MT = :circle; const MM = :rect
mlegend = [MarkerElement(color = :gray30, marker = m, markersize = MS) for m in (MP, MT, MM)]

# ---------------- top row: against χ/χ_p (τ = 1e-10) ----------------
P10 = filter(r -> r.rtol == 1e-10, P)
gl = fig[1:2, 1] = GridLayout()
ax = Axis(gl[1, 1]; xscale = log10, yscale = log10, xticklabelsvisible = false, ylabel = L"N_{\mathrm{pair}}",
          xticks = xr, yticks = pow_log_ticks(1, 10000))
xs = collect(range(1, XMAX; length = 50))
band!(ax, xs, fill(0.8, length(xs)), xs .^ 4; color = (:gray, 0.12))
band!(ax, xs, fill(0.8, length(xs)), xs .^ 3; color = (:gray, 0.15))
const XL = (0.97, XMAX * 1.08); const YL = (0.8, 1.2e4)
for α in (3, 4)
    lines!(ax, xs, xs .^ α; color = :gray45, linewidth = 0.7)
    # labelled with its formula, written along the line just above it, at x = 4.2 where the gap between the line and
    # the data is largest; the angle follows the line on screen (log axes, fixed limits)
    θ = lift(ax.scene.viewport) do vp
        w, h = vp.widths
        atan(α * h / log10(YL[2] / YL[1]), w / log10(XL[2] / XL[1]))
    end
    text!(ax, 4.2, 4.2^α; text = latexstring("(\\chi/\\chi_{\\mathrm{p}})^{$α}"), fontsize = TICK_PT,
          color = :gray25, rotation = θ, align = (:center, :bottom), offset = (0, 1))
end
for (order, col, _) in methods[2:3]
    d = filter(r -> r.order == order, P10)
    # measured runs beyond the pair scan (the scan reproduces every measured count where both exist)
    m = filter(r -> r.rtol == 1e-10 && r.order == order && r.x > 1.02 * maximum(d.x), C)
    x = vcat(1.0, d.x, m.x); y = vcat(1, d.pairs, m.pairs); o = sortperm(collect(zip(x, y)))
    scatterlines!(ax, x[o], y[o]; color = col, marker = MP, markersize = MS, linewidth = LW)
end
xlims!(ax, XL...); ylims!(ax, YL...)
inside_label!(ax, L"\tau = 10^{-10}"; corner = :topleft, fontsize = TEXT_PT)
paneltag!(gl[1, 1, TopLeft()], 'a')
axa = ax

ax = Axis(gl[2, 1]; xscale = log10, yscale = log10, xlabel = L"\chi/\chi_{\mathrm{p}}", ylabel = L"\text{patched / monolith}",
          xticks = xr, yticks = ([0.1, 0.3, 1, 3, 10], latexstring.(["0.1", "0.3", "1", "3", "10"])))
hlines!(ax, [1.0]; color = :gray50, linewidth = 0.7)
mref = first(filter(r -> r.rtol == 1e-10 && r.mono_on_target, S))
mt = minimum(filter(r -> r.rtol == 1e-10 && r.order == "mono", C).t_total)
c = filter(r -> r.rtol == 1e-10 && r.order != "mono", C)
for (order, col, _) in methods[2:3]
    d = filter(r -> r.order == order, c)
    isempty(d) && continue
    # per degree of patching the shortest time and the least memory; runs whose χ/χ_p agree within 2 % are merged
    sort!(d, :x); d.xr = copy(d.x)
    for i in 2:nrow(d)
        d.xr[i] = d.x[i] <= d.xr[i-1] * 1.02 ? d.xr[i-1] : d.x[i]
    end
    g = sort(combine(groupby(d, :xr), :t_total => minimum => :t, :mem => minimum => :mem), :xr)
    x = vcat(1.0, g.xr)
    scatterlines!(ax, x, vcat(1.0, g.t ./ mt); color = col, marker = MT, markersize = MS, linewidth = LW)
    scatterlines!(ax, x, vcat(1.0, g.mem ./ mref.mono_mem); color = col, marker = MM, markersize = MS, linewidth = LW)
end
text!(ax, 0.03, 0.80; text = L"\text{time}", space = :relative, align = (:left, :top), fontsize = TEXT_PT)
text!(ax, 0.03, 0.06; text = L"\text{peak memory}", space = :relative, align = (:left, :bottom), fontsize = TEXT_PT)
inside_label!(ax, L"\tau = 10^{-10}"; corner = :topleft, fontsize = TEXT_PT)
xlims!(ax, 0.97, XMAX * 1.08); ylims!(ax, 0.07, 30)
paneltag!(gl[2, 1, TopLeft()], 'c')
linkxaxes!(axa, ax); rowgap!(gl, 4)

# ---------------- right: peak memory against τ (bottom axis) and χ of F_m (top axis) ----------------
gr = fig[1:2, 2] = GridLayout()
ax = Axis(gr[1, 1]; xscale = log10, yscale = log10, xlabel = L"\tau",
          ylabel = L"\text{peak memory}\;[\mathrm{GB}]", xticks = pow_log_ticks(1e-13, 1e-7),
          yticks = plain_log_ticks(1, 300; steps = (1, 3)))
# memory of a typical workstation: a faint band above a thin dashed line, labelled at the right edge
band!(ax, [1e-14, 1e-6], [MEMLINE, MEMLINE], [500, 500]; color = (RED, 0.05))
hlines!(ax, [MEMLINE]; color = (RED, 0.6), linewidth = 0.7, linestyle = :dash)
text!(ax, 10^-6.85, MEMLINE; text = L"64\,\mathrm{GB}", align = (:right, :bottom), offset = (0, 2),
      fontsize = TICK_PT, color = (RED, 0.85))
for (order, col, _) in methods
    d = filter(r -> r.order == order, C)
    best = order == "mono" ? [g[argmin(g.t), :] for g in groupby(d, :rtol)] : [g[argmin(g.mem), :] for g in groupby(d, :rtol)]
    sort!(best; by = r -> r.rtol)
    scatterlines!(ax, [r.rtol for r in best], [r.mem for r in best]; color = col, marker = MM, markersize = MS,
                  linewidth = LW)
end
xlims!(ax, 10^-13.35, 10^-6.65); ylims!(ax, 1, 400)
# top axis: the bond dimension χ of F_m at each τ
chi_of = Dict(r.rtol => r.root_f for r in eachrow(C))
taus = sort(collect(keys(chi_of)))
axt = Axis(gr[1, 1]; xscale = log10, xaxisposition = :top, xlabel = L"\chi\;(F_\mathrm{m})",
           xticks = (taus[1:2:end], [latexstring(string(chi_of[t])) for t in taus[1:2:end]]))
hideydecorations!(axt); hidespines!(axt); axt.xgridvisible = false
linkxaxes!(ax, axt); xlims!(axt, 10^-13.35, 10^-6.65)
paneltag!(gr[1, 1, TopLeft()], 'b')

gd = gr[2, 1] = GridLayout()
function profile(label; bin = 0.5)
    t = Float64[]; m = Float64[]
    for line in eachline("$D/traces/$label.csv")
        (startswith(line, "#") || startswith(line, "t,")) && continue
        a, b = split(line, ','); x = parse(Float64, a); y = parse(Float64, b) / 2^20
        if !isempty(t) && floor(Int, t[end] / bin) == floor(Int, x / bin)
            m[end] = max(m[end], y)
        else
            push!(t, x); push!(m, y)
        end
    end
    @assert !isempty(t) && issorted(t) && all(m .>= 0)
    t, m
end
data = [profile(label) for label in profiles]
endtime = maximum(last(t) for (t, _) in data); maxmem = maximum(maximum(m) for (_, m) in data)
axs = Axis[]
for (i, (label, (t, mm))) in enumerate(zip(profiles, data))
    mono = occursin("_mono_", label); cyc = occursin("_cycle_", label)
    col = mono ? BLACK : cyc ? GREEN : BLUE
    pairs = only(runs.pairs[runs.label .== label])
    name = mono ? "monolith" : cyc ? "\\omega,\\nu\\text{: $pairs pairs}" : "\\omega\\text{: $pairs pairs}"
    name = mono ? L"\text{monolith}" : latexstring(name)
    a = Axis(gd[i, 1]; xticklabelsvisible = i == 3, xlabel = i == 3 ? L"\text{elapsed time}\;[\mathrm{s}]" : "",
             ylabel = i == 2 ? L"\text{memory}\;[\mathrm{GB}]" : "", yticks = ([0, 25, 50], [L"0", L"25", L"50"]),
             xticks = (0:200:600, latexstring.(0:200:600)))
    band!(a, t, zero(mm), mm; color = (col, 0.25)); lines!(a, t, mm; color = col, linewidth = 0.6)
    inside_label!(a, name; corner = :topright, fontsize = TEXT_PT)
    limits!(a, 0, endtime * 1.03, 0, maxmem * 1.15)
    push!(axs, a)
end
linkxaxes!(axs...); rowgap!(gd, 2)
paneltag!(gd[1, 1, TopLeft()], 'd')
colgap!(fig.layout, 14); rowgap!(gr, 8)
save_paper(out, fig)
