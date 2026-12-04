# Fig. 22 (App. E): error against time of the element-wise product conj(Â)·Ĝ of the real-frequency bubble at the
# Fig. 15 points δ = 0.1 and 0.3 (β = 100), every method on the same inputs, the same algorithm on both sides:
#   zip-up  monolithic and patched zip-up (bubble/results/front_selected.jsonl, fig15_selected.jsonl);
#   ACI     monolithic ACI (front_selected, fig15_selected, aci_vs_patched) and patched ACI (aci_vs_patched.jsonl).
# Patched methods also as a dotted front of products and merge alone (the patched inputs reused).
# One colour per method; the line is the method's front (fastest run at or below each error; one point per configuration,
# its shortest time over repeats), markers along it thinned to at least MIN_DEC (0.15) decades apart.
# Patched methods: only runs with at least two pairs (a cap above the inputs' bond dimension leaves a single patch,
# i.e. the monolithic product on rounded inputs).
# Axes: error horizontal, wall time vertical. One colour per algorithm (zip-up blue, ACI orange); legend rows by line
# style and marker: monolithic solid with squares (the reference every comparison is made against), patched dashed with
# filled circles, patched with the inputs reused dotted with open circles.
#   julia --project=plotting plotting/fig22.jl [OUTSTEM]        (from the repository root; default figures/fig22;
#   RESULTS: data directory, default bubble/results)
using CairoMakie, JSON, LaTeXStrings, Printf
include(joinpath(@__DIR__, "paper_style.jl"))

const OUT = length(ARGS) >= 1 ? ARGS[1] : "figures/fig22"
D = get(ENV, "RESULTS", "bubble/results")
load(f) = isfile(joinpath(D, f)) ? [JSON.parse(l) for l in eachline(joinpath(D, f))] : Any[]
front, sel, avp = load("front_selected.jsonl"), load("fig15_selected.jsonl"), load("aci_vs_patched.jsonl")
const PTS = [(0.1, 100.0), (0.3, 100.0)]
# one colour per algorithm (the legend's columns): zip-up blue, ACI orange; the rows differ by line style and marker
const METHODS = [("monolithic zip-up", WONG[1]), ("patched zip-up", WONG[1]),
                 ("monolithic ACI", WONG[2]), ("patched ACI", WONG[2])]

"(time, error) of every run of a method at point p; reuse = true: products and merge only (patched methods)."
function runs(name, p; reuse = false)
    here(rows) = [r for r in rows if (r["delta"], r["beta"]) == p && !get(r, "small", false)]
    # one point per configuration (the keys below), the shortest time over repeats and files
    key(r) = (get(r, "chi_p", 0), get(r, "tau", get(r, "tol", get(r, "tol_patch", 0.0))), get(r, "tol_aci", 0.0),
              get(r, "min_iters", 2))
    function pick(rows, f)
        best = Dict{Any,Tuple{Float64,Float64}}()
        for r in here(rows)
            f(r) || continue
            k, t = key(r), Float64(reuse ? r["product"] + r["merge"] : r["time"])
            (!haskey(best, k) || t < best[k][1]) && (best[k] = (t, Float64(r["err_frob"])))
        end
        collect(values(best))
    end
    name == "monolithic zip-up" && return vcat(pick(front, r -> r["method"] == "mono"),
                                               pick(sel, r -> get(r, "method", "") == "mono"))
    multi(r) = get(r, "npairs", 2) > 1
    name == "patched zip-up" && return vcat(pick(front, r -> r["method"] == "patched" && multi(r)),
                                            pick(sel, r -> get(r, "method", "") == "patched" && multi(r)))
    name == "monolithic ACI" && return vcat(pick(front, r -> r["method"] == "aci"), pick(sel, r -> get(r, "method", "") == "aci"),
                                            pick(avp, r -> r["method"] == "aci_mono"))
    name == "patched ACI" && return pick(avp, r -> r["method"] == "aci_patched" && multi(r))
    error("unknown method $name")
end

"""Markers along a front at least MIN_DEC decades apart (log-log distance; first and last always kept), so that densely
sampled stretches of a front do not dominate the panel; the line is drawn through every front point."""
function thin(f; mind = 0.15)
    keep = [f[1]]
    for p in f[2:end-1]
        hypot(log10(p[1] / keep[end][1]), log10(p[2] / keep[end][2])) >= mind && push!(keep, p)
    end
    length(f) > 1 && push!(keep, f[end])
    keep
end

"Front: walking to longer times, keep the runs that lower the best error so far (by at least 0.1 %, so that a slower
run with the same error up to rounding is not kept)."
function paretofront(pts)
    f = Tuple{Float64,Float64}[]
    for (t, e) in sort(pts)
        (isempty(f) || e < 0.999 * f[end][2]) && push!(f, (t, e))
    end
    f
end

paper_theme!()
fig = Figure(size = (min(WIDTH_PT, 425), 275),   # at most 425 bp: fits \textwidth unscaled
             figure_padding = (2, 6, 2, 2))
const MS = 6.5; const LW = 1.4
const PATCHED = ("patched zip-up", "patched ACI")
# line style and marker per legend row: monolithic, patched, patched with the inputs reused
const STYLE = Dict(:mono => (linestyle = :solid, marker = :rect, open = false),
                   :patched => (linestyle = :dash, marker = :circle, open = false),
                   :reused => (linestyle = :dot, marker = :circle, open = true))
"Draw the front `f` (points (time, error)) as error horizontal, time vertical, in row style `s`."
function drawfront!(ax, f, c, s)
    length(f) > 1 && lines!(ax, last.(f), first.(f); color = c, linewidth = LW, linestyle = s.linestyle)
    m = thin(f)
    scatter!(ax, last.(m), first.(m); marker = s.marker, markersize = MS, color = s.open ? :white : c,
             strokecolor = c, strokewidth = s.open ? 1 : 0)
end
# one error axis for both panels (the same quantity over a similar range); separate time axes (they differ by ~30×)
alle = [e for p in PTS for (name, _) in METHODS for (_, e) in runs(name, p)]
xlo, xhi = minimum(alle) / 1.4, maximum(alle) * 1.4
axs = Axis[]
for (i, p) in enumerate(PTS)
    allt = [t for (name, _) in METHODS for reuse in (false, true) for (t, _) in runs(name, p; reuse = reuse && name in PATCHED)]
    ax = Axis(fig[1, i]; xscale = log10, yscale = log10, xlabel = L"\text{rel. } L_2 \text{ error}",
              ylabel = i == 1 ? L"t\,[\mathrm{s}]" : "",
              title = latexstring("\\delta = $(p[1]),\\ \\beta = $(round(Int, p[2]))"),
              yticks = pow_log_ticks(minimum(allt), maximum(allt)), xticks = pow_log_ticks(xlo, xhi))
    xlims!(ax, xlo, xhi); push!(axs, ax)
    for (name, c) in METHODS
        pts = runs(name, p)
        isempty(pts) && continue
        drawfront!(ax, paretofront(pts), c, name in PATCHED ? STYLE[:patched] : STYLE[:mono])
        name in PATCHED && drawfront!(ax, paretofront(runs(name, p; reuse = true)), c, STYLE[:reused])
    end
    paneltag!(fig[1, i, TopLeft()], 'a' + i - 1)
end
linkxaxes!(axs...)
# Legend as a table: columns = algorithm (zip-up, ACI), rows = monolithic, patched, patched with the inputs reused.
# Drawn in a decoration-free axis whose data coordinates are its size in pt.
const LGW = 330; const LGH = 58
lg = Axis(fig[2, 1:2]; width = LGW, height = LGH, tellwidth = false, halign = :center, limits = (0, LGW, 0, LGH))
hidedecorations!(lg); hidespines!(lg)
colx = Dict("zip-up" => 205, "ACI" => 290); rowy = [40, 24, 8]; labx = 150
for (name, x) in colx
    text!(lg, x, LGH; text = name, align = (:center, :top), fontsize = TEXT_PT)
end
for (y, l) in zip(rowy, ["monolithic", "patched", "patched, inputs reused"])
    text!(lg, labx, y; text = l, align = (:right, :center), fontsize = TEXT_PT)
end
colour = Dict(METHODS)
function cell!(x, y, c, s)
    lines!(lg, [x - 20, x + 20], [y, y]; color = c, linewidth = LW, linestyle = s.linestyle)
    scatter!(lg, [x], [y]; marker = s.marker, color = s.open ? :white : c, strokecolor = c,
             strokewidth = s.open ? 1 : 0, markersize = MS)
end
cell!(colx["zip-up"], rowy[1], colour["monolithic zip-up"], STYLE[:mono])
cell!(colx["ACI"], rowy[1], colour["monolithic ACI"], STYLE[:mono])
cell!(colx["zip-up"], rowy[2], colour["patched zip-up"], STYLE[:patched])
cell!(colx["ACI"], rowy[2], colour["patched ACI"], STYLE[:patched])
cell!(colx["zip-up"], rowy[3], colour["patched zip-up"], STYLE[:reused])
cell!(colx["ACI"], rowy[3], colour["patched ACI"], STYLE[:reused])
rowgap!(fig.layout, 6); colgap!(fig.layout, 10)
mkpath(dirname(OUT))
save_paper(OUT, fig)
