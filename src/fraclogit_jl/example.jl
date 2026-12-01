# Fit the floored fractional logit to Epoch's sample with FracLogit.jl. Run from freqci/:
#   julia --project=src/fraclogit_jl src/fraclogit_jl/example.jl
#
# Input: src/fraclogit_jl/example_data.csv, the columns model, benchmark, raw, floor and ceiling of eci_data.load()
#        (Epoch's sample, written on 2026-11-28)

using CSV, DataFrames, LinearAlgebra
include(joinpath(@__DIR__, "FracLogit.jl"))
using .FracLogit

BLAS.set_num_threads(1)   # faster for the final k x k inverse at this size (1.4 ms against 4.8 ms on 10 threads)

d = CSV.read(joinpath(@__DIR__, "example_data.csv"), DataFrame)
m = FLModel(d.raw, d.model, d.benchmark, d.floor, d.ceiling)   # anchors: Claude 3.5 Sonnet = 1, GPT-5 = 2
r = fit(m)                                                     # covtype=:HC0 (default) or :nonrobust

println("converged: ", r.converged, " in ", r.iterations, " iterations; log likelihood ", r.llf)
est = DataFrame(name=m.names, est=r.params, se=sqrt.(diag(r.V)))
show(first(est, 10), allrows=true); println()
