# House style of the patching paper's data figures (CairoMakie; theme_latexfonts: New Computer Modern, as the LaTeX
# text and math). Sizes are in pt: figures are drawn at the SciPost text width (\textwidth = 426.8 pt) and saved with
# pt_per_unit = 1, so they are included at natural size and every font size below is the printed size. (Makie's own
# convention takes one unit as one CSS px = 3/4 pt and saves vector output with pt_per_unit = 0.75, see "How to match
# figure size, font sizes and dpi" in the Makie docs; pt units with pt_per_unit = 1 give the same physical result.)
# Text matches the body and caption text of the 11pt class (10.95 pt); tick labels are 10 pt. No grid, no minor ticks;
# panel tags "(a)" above the top-left corner of the axes; Wong colours. Every data-figure script of the revision
# includes this file.
using CairoMakie, LaTeXStrings

const WIDTH_PT = 427
const TEXT_PT = 10.95                   # body and caption text of the 11pt class
const TICK_PT = 10                      # tick labels
const WONG = Makie.wong_colors()           # blue, orange, green, ...

"Apply the house style (call once before building a figure)."
function paper_theme!()
    set_theme!(theme_latexfonts())
    update_theme!(fontsize = TEXT_PT,
        Axis = (xgridvisible = false, ygridvisible = false, xminorticksvisible = false, yminorticksvisible = false,
                xticklabelsize = TICK_PT, yticklabelsize = TICK_PT, xlabelsize = TEXT_PT, ylabelsize = TEXT_PT,
                xticksize = 3.5, yticksize = 3.5, xlabelpadding = 2, ylabelpadding = 2, spinewidth = 0.8,
                xtickwidth = 0.8, ytickwidth = 0.8, titlesize = TEXT_PT, titlegap = 3, titlefont = :regular),
        Legend = (framevisible = false, labelsize = TEXT_PT, patchsize = (14, 9), rowgap = 0, padding = (2, 2, 2, 2)),
        Colorbar = (ticklabelsize = TICK_PT, ticksize = 3, tickwidth = 0.7, spinewidth = 0.7))
end

"Panel tag (or other short text) inside the axis, in axis-relative coordinates."
function inside_label!(ax, s; corner = :topleft, color = :black, fontsize = TEXT_PT)
    x, y, align = corner == :topleft ? (0.04, 0.96, (:left, :top)) :
                  corner == :bottomleft ? (0.04, 0.05, (:left, :bottom)) :
                  corner == :topright ? (0.96, 0.96, (:right, :top)) : (0.96, 0.05, (:right, :bottom))
    text!(ax, x, y; text = s, space = :relative, align = align, fontsize = fontsize, color = color)
end

tag(c) = latexstring("\\text{($c)}")

"Panel tag above the top-left corner of a layout cell (pass `fig[i, j, TopLeft()]`)."
paneltag!(pos, c) = Label(pos; text = tag(c), fontsize = TEXT_PT, padding = (0, 4, 3, 0), halign = :left)

"Log-axis ticks as plain numbers (1, 2, 5, 10, …) inside [lo, hi], LaTeX-typeset as in the Sec. 6.2 figures."
function plain_log_ticks(lo, hi; steps = (1, 2, 5))
    v = Float64[]
    for e in floor(Int, log10(lo)):ceil(Int, log10(hi)), s in steps
        x = s * 10.0^e
        lo / 1.0001 <= x <= hi * 1.0001 && push!(v, x)
    end
    v, [latexstring(x >= 1 ? string(round(Int, x)) : string(x)) for x in v]
end

"Log-axis ticks as powers of ten inside [lo, hi]."
function pow_log_ticks(lo, hi)
    v = [10.0^e for e in ceil(Int, log10(lo / 1.0001)):floor(Int, log10(hi * 1.0001))]
    v, [latexstring("10^{$(round(Int, log10(x)))}") for x in v]
end

save_paper(stem, fig) = (save(stem * ".pdf", fig; pt_per_unit = 1); save(stem * ".png", fig; px_per_unit = 4);
                         println("wrote $stem.{pdf,png}"))
