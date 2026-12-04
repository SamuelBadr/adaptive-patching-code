# 2D Green's function (Sec. 3)

By G. Grosso, as used for the paper. `SimulationFunctions.jl` holds the patched QTCI, single-TT QTCI and patched
multiplication steps; `Patching2DGReen.jl` drives the patched QTCI of the 2D Green's function, as sent set up for the
patch-ordering scan of Fig. 8. Parameters are set at the top of the driver. It activates a Julia environment in
`work_dir` and loads `SimulationFunctions.jl` from `code_directory`; both paths are those of the author's machine and
need adjusting.
