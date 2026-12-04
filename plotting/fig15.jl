# Fig. 15: the patched element-wise product of the real-frequency bubble against the bond cap χ_p
# (bubble/results/fig15_selected.jsonl, bubble/scripts/fig15.jl), in the style of the paper's original Fig. 15:
#   (a, b) wall time of patch-multiply-merge at τ = 1e-2, the shorter of two passes, from χ_p = 10 up to the unpatched
#          limit (one patch per input); dashed: the unpatched product with the same kernels at τ = 1e-2;
#   (c, d) number of compatible pairs N_p;
#   (e, f) the parts of the time for δ = 0.1 and δ = 0.3 (β = 100): patching the inputs (dotted), products and merging
#          (dash-dotted).
#   julia --project=plotting plotting/fig15.jl [OUTSTEM]        (from the repository root; default figures/fig15;
#   RESULTS: directory of fig15_selected.jsonl, default bubble/results)
using AlgebraOfGraphics, CairoMakie, DataFrames, JSON, Colors, LaTeXStrings

rows = [JSON.parse(l) for l in eachline(joinpath(get(ENV, "RESULTS", "bubble/results"), "fig15_selected.jsonl"))]

"Shortest time per configuration (over the repeats)."
function fastest(sel, key)
    best = Dict{Any,Any}()
    for r in sel
        k = key(r)
        (!haskey(best, k) || r["time"] < best[k]["time"]) && (best[k] = r)
    end
    return collect(values(best))
end

patched = fastest([r for r in rows if r["method"] == "patched"],
                  r -> (r["delta"], r["beta"], r["chi_p"]))
df = DataFrame(delta = [r["delta"] for r in patched], beta = [r["beta"] for r in patched],
               maxbonddim_patching = [r["chi_p"] for r in patched], runtime = [r["time"] for r in patched],
               npatches_gr_ao = [r["npairs"] for r in patched], err = [r["err_frob"] for r in patched],
               t_patch = [r["patch"] for r in patched], t_prodmerge = [r["product"] + r["merge"] for r in patched])
"Time of the unpatched product at τ = 1e-2 (shorter of the passes) for (δ, β)."
function mono_time(δ, β)
    monos = [r["time"] for r in rows if r["delta"] == δ && r["beta"] == β && r["method"] == "mono" && r["tol"] == 1e-2]
    return isempty(monos) ? NaN : minimum(monos)
end

function plot_scaling_with_betas(df)
    # Filter and prepare data
    df_betas = filter(row -> row.delta == 0.3, df)
    df_deltas = filter(row -> row.beta == 100.0, df)

    for d in (df_deltas, df_betas)
        sort!(d, :maxbonddim_patching)
    end

    df_deltas = combine(groupby(df_deltas, [:delta, :maxbonddim_patching]),
        [:runtime, :npatches_gr_ao] .=> minimum; renamecols=false)
    df_betas = combine(groupby(df_betas, [:beta, :maxbonddim_patching]),
        [:runtime, :npatches_gr_ao] .=> minimum; renamecols=false)

    # Create legend labels (sorted alphabetically by string representation)
    df_deltas.delta_label = [L"\delta = %$delta" for delta in df_deltas.delta]
    df_betas.beta_label = [L"\beta = %$(Int(beta))" for beta in df_betas.beta]

    # Color palettes: delta=0.3 and beta=100 share the same key_color
    key_color = colorant"#084594"
    delta_colors = [colorant"#6baed6", colorant"#2171b5", key_color]
    beta_colors = [colorant"#fdae6b", colorant"#f16913", key_color, colorant"#8c2d04"]

    # Axis settings
    axis = (;
        xscale=log10, yscale=log10,
        xticks=([10, 100, 1000], [L"10^1", L"10^2", L"10^3"]),
        yticks=([0.1, 1, 10, 100, 1000, 10000], [L"10^{-1}", L"10^0", L"10^1", L"10^2", L"10^3", L"10^4"]),
        xminorticks=IntervalsBetween(9), yminorticks=IntervalsBetween(9),
        xminorticksvisible=true, yminorticksvisible=true,
        xgridvisible=false, ygridvisible=false)

    # Legend settings (reused for both legends)
    legend_opts = (;
        halign=1.0, valign=1.0, rowgap=-4,
        tellheight=false, tellwidth=false,
        framevisible=false, titlevisible=false)

    # Hide decorations settings
    hide_opts = (; ticks=true, ticklabels=true, grid=false, label=true)

    cm = 96 / 2.54
    pt = 4 / 3

    with_theme(theme_latexfonts()) do
        # Figure sizing (SciPost.cls: 15cm text width, 11pt font)
        fig = Figure(size=(15cm, 12.6cm); fontsize=11pt)

        # Helpers
        make_plot(df, x, y, color_col, legend_title, marker) =
            data(df) *
            mapping(x => L"$\chi_{\mathrm{p}}$", y; color=color_col => legend_title) *
            visual(ScatterLines; markersize=6, marker)
        ax(grid) = grid[1, 1].axis

        # Draw four panels
        grids = Dict{Symbol,Any}()
        grids_parts = Axis[]
        grids[:a] = draw!(fig[1, 1],
            make_plot(df_deltas, :maxbonddim_patching, :runtime => L"t[s]",
                :delta_label, L"$\delta$", :circle),
            scales(Color=(; palette=delta_colors)); axis)
        grids[:b] = draw!(fig[1, 2],
            make_plot(df_betas, :maxbonddim_patching, :runtime => L"t[s]",
                :beta_label, L"$\beta$", :diamond),
            scales(Color=(; palette=beta_colors)); axis)
        grids[:c] = draw!(fig[2, 1],
            make_plot(df_deltas, :maxbonddim_patching, :npatches_gr_ao => L"$N_{\mathrm{p}}$",
                :delta_label, "", :circle),
            scales(Color=(; palette=delta_colors)); axis)
        grids[:d] = draw!(fig[2, 2],
            make_plot(df_betas, :maxbonddim_patching, :npatches_gr_ao => L"$N_{\mathrm{p}}$",
                :beta_label, "", :diamond),
            scales(Color=(; palette=beta_colors)); axis)

        # unpatched product (dashed) for every curve, in its colour
        for (key, values, colors, fixed) in ((:a, [0.1, 0.2, 0.3], delta_colors, v -> (v, 100.0)),
                                             (:b, [1.0, 10.0, 100.0, 1000.0], beta_colors, v -> (0.3, v)))
            for (v, color) in zip(values, colors)
                mono = mono_time(fixed(v)...)
                isnan(mono) || hlines!(ax(grids[key]), [mono]; color, linestyle=:dash, linewidth=1)
            end
        end
        style = Any[[LineElement(color=:gray30), MarkerElement(color=:gray30, marker=:circle, markersize=6)],
                 LineElement(color=:gray30, linestyle=:dash, linewidth=1)]
        names = ["patched", "monolithic"]
        axislegend(ax(grids[:b]), style, names; position=(1.0, 0.97),
                   framevisible=false, rowgap=-4, padding=(0, 4, 0, 0))

        # Hide decorations on shared axes
        hidexdecorations!(ax(grids[:a]); hide_opts...)
        hidexdecorations!(ax(grids[:b]); hide_opts...)
        hideydecorations!(ax(grids[:b]); hide_opts...)
        hideydecorations!(ax(grids[:d]); hide_opts...)

        # Add legends to bottom panels
        legend!(fig[2, 1], grids[:c]; legend_opts...)
        legend!(fig[2, 2], grids[:d]; legend_opts...)

        # Reference line in panel (c)
        let ax_c = ax(grids[:c]), xx = [10.0, 35.0]
            lines!(ax_c, xx, CHI2 .* xx .^ -2; color=:gray40, linestyle=:dash, linewidth=1)
            text!(ax_c, 13, CHI2 * 4e-4; text=L"\chi_{\mathrm{p}}^{-2}", color=:gray40)
        end

        # (e, f): the parts of the total time of one curve per column (δ = 0.1 and δ = 0.3 at β = 100): cutting the inputs
        # into patches, and the patch-wise products plus merging; dashed: the monolithic product
        for (j, δ, col, lab) in ((1, 0.1, delta_colors[1], "(e)"), (2, 0.3, key_color, "(f)"))
            p = sort(df[(df.delta .== δ) .& (df.beta .== 100.0), :], :maxbonddim_patching)
            axp = Axis(fig[3, j]; axis..., xlabel=L"$\chi_{\mathrm{p}}$", ylabel=j == 1 ? L"t[s]" : "")
            scatterlines!(axp, p.maxbonddim_patching, p.runtime; color=col, markersize=6, label="total")
            lines!(axp, p.maxbonddim_patching, p.t_patch; color=col, linestyle=:dot, linewidth=j == 1 ? 2.2 : 1.8, label="patching")
            lines!(axp, p.maxbonddim_patching, p.t_prodmerge; color=col, linestyle=:dashdot, linewidth=j == 1 ? 1.8 : 1.4,
                   label="products")
            mono = mono_time(δ, 100.0)
            hlines!(axp, [mono]; color=col, linestyle=:dash, linewidth=1)
            text!(axp, 0.05, 0.05; text=lab, space=:relative, align=(:left, :bottom))
            text!(axp, j == 1 ? 0.5 : 0.3, 0.9; text=j == 1 ? latexstring("\\delta = $δ") : latexstring("\\delta = $δ,\\ \\beta = 100"),
                  space=:relative, align=(:center, :top))
            j == 2 && axislegend(axp; position=(1.0, 0.97), framevisible=false, rowgap=-4, padding=(0, 4, 0, 0))
            push!(grids_parts, axp)
        end

        # Panel labels and column headers
        for (key, label) in zip([:a, :b, :c, :d], ["(a)", "(b)", "(c)", "(d)"])
            text!(ax(grids[key]), 0.05, 0.05; text=label, space=:relative, align=(:left, :bottom))
        end
        text!(ax(grids[:a]), 0.5, 0.9; text=L"\beta = 100", space=:relative, align=(:center, :top))
        text!(ax(grids[:b]), 0.28, 0.9; text=L"\delta = 0.3", space=:relative, align=(:center, :top))

        # Link axes
        linkxaxes!(ax.(values(grids))..., grids_parts...)
        hidexdecorations!(ax(grids[:c]); hide_opts...)
        hidexdecorations!(ax(grids[:d]); hide_opts...)
        linkyaxes!(grids_parts...)
        hideydecorations!(grids_parts[2]; hide_opts...)
        linkyaxes!(ax(grids[:a]), ax(grids[:b]))
        linkyaxes!(ax(grids[:c]), ax(grids[:d]))

        out = length(ARGS) >= 1 ? ARGS[1] : "figures/fig15"
        mkpath(dirname(out))
        save("$out.pdf", fig)
        save("$out.png", fig; px_per_unit=2)
        println("wrote $out.{pdf,png}")
    end
end

# prefactor of the χ_p⁻² guide in (c): a quarter of the smallest N_p χ_p² of the β = 100 curves at χ_p ≤ 35,
# so the guide runs below all of them
const CHI2 = let s = df[(df.beta .== 100.0) .& (df.maxbonddim_patching .<= 35), :]
    isempty(s) ? 1e4 : minimum(s.npatches_gr_ao .* s.maxbonddim_patching .^ 2) / 4
end
plot_scaling_with_betas(df)
