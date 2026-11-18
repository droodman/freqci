#=
Julia equivalent of the Stata lines

    import delimited "https://epoch.ai/data/eci_benchmarks.csv", clear
    egen _model_id = group(model), label
    egen _benchmark_id = group(benchmark), label
    constraint 1 [performance]`="Claude 3.5 Sonnet":_model_id'._model_id=1
    constraint 2 [performance]`=            "GPT-5":_model_id'._model_id=2
    fracreg probit performance ibn._*_id, het(ibn._benchmark_id) constr(1 2) nocons coll

but with a logit instead of a probit link, followed by the extraction, rescaling and
comparison plots of the rest of the do-file. (A line-for-line port of "My ECI.py".)

Model (quasi-ML, Bernoulli log-likelihood on fractional y in [0, 1]):

    E[y | x, z] = Lambda( x'b / exp(z'g) )

where x = dummies for every model and every benchmark (no constant) and z = dummies for
every benchmark, exactly as Stata's ibn. and het() specify. The two constraints identify
location and scale; see build_design in "HetFracLogit.jl" for how they are imposed.
Standard errors are robust (sandwich), which is Stata's default for fracreg.

The model itself lives in "HetFracLogit.jl".

Packages:  import Pkg; Pkg.add(["CSV", "DataFrames", "Distributions", "GLM", "Optim", "Plots"])
=#

using CSV, DataFrames, Dates, LinearAlgebra, Printf, Statistics
using Distributions, Plots
include(joinpath(@__DIR__, "HetFracLogit.jl"))   # the model, its fit, the design matrices, and the data reader

# ---------------------------------------------------------------------------- main
df = read_epoch_csv("eci_benchmarks.csv")   # Epoch's processed data; the Python scripts rebuild it from raw scores (eci_data.py)
# constraints 1 and 2: fix two model coefficients, which pins down location and scale.
# The values are arbitrary because results will be rescaled; 1 and 2 mesh with the
# starting values (lnsigma = 0), easing estimation.
des = build_design(df; fixed = Dict("Claude 3.5 Sonnet" => 1, "GPT-5" => 2))
X, xnames, Z, znames, models, benchmarks = des.X, des.xnames, des.Z, des.znames, des.models, des.benchmarks

m = HetFracLogit(df.performance, X, Z, xnames, znames; offset = des.offset)
fit_seconds = @elapsed res = fit(m)
show(stdout, summary_table(res); allrows = true, allcols = true, eltypes = false)
println()
@printf "log-likelihood: %.6f\n" res.llf
@printf "fitting took %.2f seconds\n" fit_seconds
println("max |score| at optimum: ", maximum(abs, score(m, res.params)))

# ---------------------------------------------------------------------------- extract results
# Stata's e(b) and e(V) carry the constrained coefficients at their fixed values with
# 0 variance; reproduce that so every model and benchmark gets a value.
params = merge(Dict(zip(res.names, res.params)), des.fixed)
variances = Dict(zip(res.names, diag(res.V)))

coefs_by_level(prefix, levels) =
    ([params[prefix * string(l)] for l in levels], [get(variances, prefix * string(l), 0.0) for l in levels])

myeci, myeci_V = coefs_by_level("model_", models)
z = quantile(Normal(), 1 - (1 - 0.90) / 2)   # 90% confidence interval
myeci_lo = myeci .- z .* sqrt.(myeci_V)
myeci_hi = myeci .+ z .* sqrt.(myeci_V)

myedi, _ = coefs_by_level("benchmark_", benchmarks)
myedi = -myedi   # negate difficulties to follow the sign convention

# fracreg divides by the scale parameters rather than multiplying as in the standard
# IRT 2PL, and parameterizes them in logs
lnsigma, _ = coefs_by_level("lnsigma_benchmark_", benchmarks)
myslope = exp.(-lnsigma)

# ---------------------------------------------------------------------------- rescale
lower_anchor = myeci[findfirst(==("Claude 3.5 Sonnet"), models)]   # = 1 and 2 by construction
upper_anchor = myeci[findfirst(==("GPT-5"), models)]
S = (150 - 130) / (upper_anchor - lower_anchor)
rescale(x) = (x .- lower_anchor) .* S .+ 130
myeci, myeci_lo, myeci_hi, myedi = rescale.((myeci, myeci_lo, myeci_hi, myedi))
myslope = myslope ./ S

# ---------------------------------------------------------------------------- compare with Epoch's published scores
official_eci = read_epoch_csv("eci_scores.csv")
official_edi = read_epoch_csv("edi_scores.csv")

model_tbl = combine(groupby(df, :model; sort = true), :date => (d -> Date(first(d))) => :releasedate, :model_id => first => :model_id)
model_tbl.myeci, model_tbl.myeci_lo, model_tbl.myeci_hi = myeci, myeci_lo, myeci_hi
model_tbl = leftjoin(model_tbl, select(official_eci, :Model, :eci, :eci_ci_low, :eci_ci_high); on = :model => :Model)
sort!(model_tbl, :model)
model_tbl.ciwidth = model_tbl.eci_ci_high .- model_tbl.eci_ci_low
model_tbl.myciwidth = model_tbl.myeci_hi .- model_tbl.myeci_lo

bench_tbl = combine(groupby(df, :benchmark; sort = true), :benchmark_id => first => :benchmark_id)
bench_tbl.myedi, bench_tbl.myslope = myedi, myslope
bench_tbl = leftjoin(bench_tbl, select(official_edi, :benchmark_name, :edi, :estimated_slope_scaled); on = :benchmark => :benchmark_name)
sort!(bench_tbl, :benchmark)

# ---------------------------------------------------------------------------- scatter plots
BLUE, KELLY_GREEN, GRAY = "#2a78d6", "#4cbb17", "#c8c7c1"
figdir = joinpath(dirname(@__DIR__), "output", "figures")   # project root/output/figures; this file is in src/
mkpath(figdir)
nanfill(v) = coalesce.(v, NaN)           # unmatched rows (none, in fact) plot as gaps rather than erroring

"aspect(1) with matching axis ranges and ticks, plus a 45-degree reference line."
function square_axes!(p, lo, hi, step, xlabel, ylabel)
    plot!(p, [lo, hi], [lo, hi]; color = GRAY, lw = 1, label = "")
    plot!(p; aspect_ratio = :equal, xlims = (lo, hi), ylims = (lo, hi), xticks = lo:step:hi, yticks = lo:step:hi,
          xlabel = xlabel, ylabel = ylabel, size = (600, 600), gridcolor = GRAY, gridalpha = 0.5, framestyle = :semi)
end

"x and y vectors that draw one line segment per row, separated by NaN gaps."
segments(x1, x2, y1, y2) = (vec(hcat(x1, x2, fill(NaN, length(x1)))'), vec(hcat(y1, y2, fill(NaN, length(y1)))'))

dot = (markersize = 3, markerstrokecolor = :white, markerstrokewidth = 0.5)

figs = Dict{String,Any}()

figs["eci_vs_releasedate"] = scatter(model_tbl.releasedate, model_tbl.myeci; color = BLUE, dot..., label = "",
                                     xlabel = "release date", ylabel = "my ECI", size = (700, 450), gridcolor = GRAY, gridalpha = 0.5, framestyle = :semi)

p = plot()
plot!(p, segments(nanfill(model_tbl.eci_ci_low), nanfill(model_tbl.eci_ci_high), model_tbl.myeci, model_tbl.myeci)...;
      color = KELLY_GREEN, lw = 1, label = "Epoch 90% CI")
plot!(p, segments(nanfill(model_tbl.eci), nanfill(model_tbl.eci), model_tbl.myeci_lo, model_tbl.myeci_hi)...;
      color = BLUE, lw = 1, label = "Fractional logit 90% CI")
scatter!(p, nanfill(model_tbl.eci), model_tbl.myeci; color = KELLY_GREEN, markersize = 2, markerstrokewidth = 0, label = "")
square_axes!(p, 0, 180, 20, "ECI", "Fractional logit ECI")
plot!(p; legend = :topleft)
figs["eci_check"] = p

p = scatter(nanfill(model_tbl.ciwidth), model_tbl.myciwidth; color = BLUE, dot..., label = "")
figs["eci_ci_check"] = square_axes!(p, 0, 60, 10, "ECI CI width", "my ECI CI width")

p = scatter(nanfill(bench_tbl.edi), bench_tbl.myedi; color = BLUE, dot..., label = "")
figs["edi_check"] = square_axes!(p, 0, 200, 50, "EDI", "my EDI")

p = scatter(nanfill(bench_tbl.estimated_slope_scaled), bench_tbl.myslope; color = BLUE, dot..., label = "")
figs["myslope_check"] = square_axes!(p, 0, 0.3, 0.1, "estimated slope (scaled)", "my slope")

for (name, fig) in figs
    savefig(fig, joinpath(figdir, name * ".png"))
    isinteractive() && display(fig)
end
