#=
Summary of the simulations of "ECI bootstrap.jl", computed from its saved outputs (so it can be
rerun without re-simulating): the overall accuracy of the two ECI estimators, the spread across
simulations of the least-squares trend of ECI on release date (over all models, and over the
frontier-defining models with a break at the first reasoning model), and a figure of the spread of
each estimator's simulated estimates against the true ECI.

    bootstrap_eci_sd.csv               per-model summary; its `eci` column is the full-sample ML ECI,
                                       which is the truth the simulations were generated from
    bootstrap_eci_estimates.csv        ML estimates, one column per simulation (NaN where a model's
                                       simulated scores were all 0 or all 1)
    bootstrap_eci_estimates_epoch.csv  Epoch's estimates on the same simulated scores

For each model, MSE = mean over simulations of (estimate - truth)^2 = bias^2 + variance. The overall
figures weight models equally: they are the means over models of MSE, bias^2 and variance (so the
overall MSE is the sum of the other two). ML means and variances skip the NaN replications.
=#

using CSV, DataFrames, Dates, Statistics, Plots

const root = dirname(@__DIR__)                          # project root; this file is in src/
const outdir = joinpath(root, "output", "bootstrap")   # the tables ECI bootstrap.jl writes

summary_tbl = CSV.read(joinpath(outdir, "bootstrap_eci_sd.csv"), DataFrame)   # sorted by eci, unlike the estimate files
truth_of = Dict(zip(summary_tbl.model, summary_tbl.eci))
read_sims(file) = (tbl = CSV.read(joinpath(outdir, file), DataFrame); (models = tbl.model, est = Matrix{Float64}(tbl[:, 2:end])))
ml, epoch = read_sims("bootstrap_eci_estimates.csv"), read_sims("bootstrap_eci_estimates_epoch.csv")
ml.models == epoch.models || error("the two estimate files list different models")
truth = [truth_of[m] for m in ml.models]
estimates = Dict("ML" => ml.est, "Epoch" => epoch.est)

"Per-model bias, variance and MSE of the simulated estimates about the truth, skipping NaNs."
function accuracy(est, truth)
    rows = eachrow(est)
    bias = [mean(filter(!isnan, r)) - t for (r, t) in zip(rows, truth)]
    var = [std(filter(!isnan, r))^2 for r in rows]
    (bias = bias, var = var, mse = bias .^ 2 .+ var)
end

mse_tbl = DataFrame(estimator = String[], models = Int[], mean_bias2 = Float64[], mean_variance = Float64[], mean_mse = Float64[], rmse = Float64[])
for name in ("ML", "Epoch")
    a = accuracy(estimates[name], truth)
    push!(mse_tbl, (name, length(truth), mean(a.bias .^ 2), mean(a.var), mean(a.mse), sqrt(mean(a.mse))))
end
println("accuracy of the simulated ECI estimates, models weighted equally (ECI units; rmse = sqrt(mean_mse)):")
show(stdout, mse_tbl; eltypes = false)
println()

# ---------------------------------------------------------------------------- trend of ECI on release date
# Least-squares slope of ECI on release date, in ECI points per year, over the models (equally
# weighted), computed from each simulation's estimates. The full-sample slope from the ML ECI is
# the true slope in the simulation world; mse is the mean over simulations of the squared
# deviation of a simulation's slope from it (= bias^2 + variance), for either estimator.
data = CSV.read(joinpath(root, "data", "eci_benchmarks.csv"), DataFrame)
date_of = Dict(m => Date(string(d)) for (m, d) in zip(data.model, data.date))
years = [Dates.value(date_of[m] - Date(2020, 1, 1)) / 365.25 for m in ml.models]

"Least-squares slope of y on x over the pairs where y is not NaN."
function ls_slope(x, y)
    keep = .!isnan.(y)
    cov(x[keep], y[keep]) / var(x[keep])
end

full_eci = Dict("ML" => truth, "Epoch" => [Dict(zip(summary_tbl.model, summary_tbl.eci_epoch))[m] for m in ml.models])
true_slope = ls_slope(years, truth)
trend_tbl = DataFrame(estimator = String[], full_sample = Float64[], mean_sim = Float64[], mse_sim = Float64[], rmse_sim = Float64[])
for name in ("ML", "Epoch")
    slopes = [ls_slope(years, col) for col in eachcol(estimates[name])]
    mse = mean((slopes .- true_slope) .^ 2)
    push!(trend_tbl, (name, ls_slope(years, full_eci[name]), mean(slopes), mse, sqrt(mse)))
end
println("least-squares slope of ECI on release date (ECI points per year): full sample, mean over simulations, and mse about the true (ML full-sample) slope")
show(stdout, trend_tbl; eltypes = false)
println()

# ---------------------------------------------------------------------------- frontier trend with a break at the first reasoning model
# Two-piece linear least-squares fit of ECI on release date, with both a jump and a kink allowed at
# the release of o1-preview / o1-mini (2024-09-12), to the frontier-defining models only: those whose ECI
# exceeds that of every model released on or before their own release date, starting with GPT-4
# (earlier frontier-defining models are left out of the fit). The frontier is
# determined afresh from each simulation's estimates, as it would be from real data, so the mse
# includes the noise in which models count as frontier-defining. The truth is the same fit to the
# true ECI.
const BREAK_MODELS = ("o1-preview", "o1-mini")
const START_MODEL = "GPT-4 (Mar 2023)"
t_break = minimum(Dates.value(date_of[m] - Date(2020, 1, 1)) / 365.25 for m in BREAK_MODELS)
t_start = Dates.value(date_of[START_MODEL] - Date(2020, 1, 1)) / 365.25

"Indices of the frontier-defining models: ECI above every model released on or before the same date. NaNs never qualify."
function frontier(years, eci)
    keep = Int[]
    for i in eachindex(eci)
        isnan(eci[i]) && continue
        best = true
        for j in eachindex(eci)
            j == i && continue
            if !isnan(eci[j]) && years[j] <= years[i] && eci[j] >= eci[i]
                best = false
                break
            end
        end
        best && push!(keep, i)
    end
    keep
end

"""
Two-piece linear least-squares fit of eci on years (jump and kink at the break) over the
frontier-defining models released at t_start or later:
eci = b1 + b2 t + b3 (t - t_break) 1[t >= t_break] + b4 1[t >= t_break].
Returns the indices of those models and the coefficients.
"""
function spline_fit(years, eci, t_break; t_start = t_start)
    f = filter(i -> years[i] >= t_start, frontier(years, eci))
    t = years[f]
    after = t .>= t_break
    X = hcat(ones(length(t)), t, after .* (t .- t_break), after)
    (frontier = f, coef = X \ eci[f])
end
spline_predict(b, t, t_break) = b[1] + b[2] * t + (t >= t_break ? b[3] * (t - t_break) + b[4] : 0.0)
"Slopes before and after the break of the fit."
spline_slopes(years, eci, t_break) = (b = spline_fit(years, eci, t_break).coef; (b[2], b[2] + b[3]))

true_slopes = spline_slopes(years, truth, t_break)
true_frontier = spline_fit(years, truth, t_break).frontier
spline_tbl = DataFrame(estimator = String[], segment = String[], full_sample = Float64[], mean_sim = Float64[], mse_sim = Float64[], rmse_sim = Float64[])
for name in ("ML", "Epoch")
    sim_slopes = [spline_slopes(years, col, t_break) for col in eachcol(estimates[name])]
    full = spline_slopes(years, full_eci[name], t_break)
    for (k, segment) in enumerate(("before break", "after break"))
        slopes = getindex.(sim_slopes, k)
        mse = mean((slopes .- true_slopes[k]) .^ 2)
        push!(spline_tbl, (name, segment, full[k], mean(slopes), mse, sqrt(mse)))
    end
end
println("frontier-defining models from ", START_MODEL, " on (", count(years[true_frontier] .< t_break), " before and ", count(years[true_frontier] .>= t_break),
        " after the break under the true ECI), two-piece linear fit with a jump and a kink at the release of ", join(BREAK_MODELS, " / "), " (", date_of[BREAK_MODELS[1]], "):")
println("slopes in ECI points per year; mse about the true (ML full-sample) slopes ", round.(true_slopes; digits = 2))
show(stdout, spline_tbl; eltypes = false)
println()

# ---------------------------------------------------------------------------- figure
# sd of each estimator's simulated estimates against the true ECI (the full-sample ML ECI that
# generated the simulations), one panel per estimator on common axes
BLUE, KELLY_GREEN, GRAY = "#2a78d6", "#4cbb17", "#c8c7c1"
sds = Dict(name => sqrt.(accuracy(estimates[name], truth).var) for name in ("ML", "Epoch"))
ymax = 1.05 * maximum(maximum(v) for v in values(sds))
panels = map((("ML", "ML (fractional logit)", BLUE), ("Epoch", "Epoch (penalized NLS)", KELLY_GREEN))) do (name, title, color)
    p = scatter(truth, sds[name]; color = color, markersize = 3, markerstrokecolor = :white, markerstrokewidth = 0.5, label = "",
                title = title, titlefontsize = 11, xlabel = "\"true\" ECI", ylabel = "sd of simulated ECI estimates",
                ylims = (0, ymax), gridcolor = GRAY, gridalpha = 0.5, framestyle = :semi)
    vline!(p, [130, 150]; color = GRAY, lw = 1, label = "")
end
fig = plot(panels...; layout = (1, 2), size = (1100, 450), left_margin = 5Plots.mm, bottom_margin = 5Plots.mm)
mkpath(joinpath(root, "output", "figures"))
savefig(fig, joinpath(root, "output", "figures", "bootstrap_sd_vs_eci.png"))
isinteractive() && display(fig)

# ---------------------------------------------------------------------------- figure: full-sample frontier fits
# Each estimator's full-sample ECI for its SOTA-defining models from GPT-4 on against release
# date, with its fitted two-piece line (jump and kink at the break).
to_date(y) = Date(2020, 1, 1) + Day(round(Int, y * 365.25))
fig2 = plot(; xlabel = "release date", ylabel = "ECI", size = (800, 500), gridcolor = GRAY, gridalpha = 0.5, framestyle = :semi, legend = :topleft)
for (name, label, color) in (("ML", "ML (fractional logit)", BLUE), ("Epoch", "Epoch (penalized NLS)", KELLY_GREEN))
    fit = spline_fit(years, full_eci[name], t_break)
    f = fit.frontier
    scatter!(fig2, to_date.(years[f]), full_eci[name][f]; color = color, markersize = 4, markerstrokecolor = :white, markerstrokewidth = 0.5, label = label)
    for seg in ((minimum(years[f]), prevfloat(t_break)), (t_break, maximum(years[f])))   # two segments, with the jump between them
        ts = range(seg[1], seg[2]; length = 50)
        plot!(fig2, to_date.(ts), spline_predict.(Ref(fit.coef), ts, t_break); color = color, lw = 2, label = "")
    end
end
vline!(fig2, [to_date(t_break)]; color = GRAY, lw = 1, label = "o1-preview / o1-mini")
savefig(fig2, joinpath(root, "output", "figures", "frontier_fits.png"))
isinteractive() && display(fig2)
