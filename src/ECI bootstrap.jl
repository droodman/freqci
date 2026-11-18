#=
Parametric bootstrap of two ECI estimators: the heteroskedastic fractional logit fitted by
maximum likelihood ("ML", as in "My ECI.jl") and Epoch's own penalized nonlinear least squares
("Epoch", as in eci-public, reimplemented in "EpochEstimator.jl").

1. Fit the heteroskedastic fractional logit to the full sample (as in "My ECI.jl"),
   with the capabilities of the anchor models constrained to 1 (Claude 3.5 Sonnet) and
   2 (GPT-5), which identifies location and scale. The fitted parameters are the truth
   for the simulations; in particular the benchmark scale parameters sigma_k are held
   fixed at their estimates.
2. Calibrate an effective item count N_k for every benchmark from the full-sample
   residuals e_i = y_i - p_i, by matching the binomial variance p(1-p)/N_k:
       N_k = sum_{i in k} p_i (1 - p_i) / sum_{i in k} e_i^2 .
3. Simulate scores on the same (model, benchmark) pairs as the real data as binomial
   proportions: y_i = Binomial(N_k, p_i) / N_k, where p_i is the fitted expected score.
4. Re-run the ML estimator (all parameters, including the scale parameters) on the
   simulated scores under the same constraints, so every replication is anchored to its
   own estimates for the two anchor models, exactly as the full-sample fit is. The ECI
   scale then follows from the same affine map in every replication (1 -> 130, 2 -> 150).
   The uncertainty of the normalization is thus part of the simulated spread, just as it
   is part of the full-sample robust standard errors, which are also relative to the
   anchors.
   Also run Epoch's estimator on the same simulated scores: clip them into [0.001, 0.999],
   minimize the ridge-penalized sum of squared errors in probability space inside Epoch's
   box (slopes in [0.1, 10], the rest in [-10, 10]) with Winogrande's slope pinned at 1,
   and map each replication's capabilities to the ECI scale by its own anchors, as Epoch
   does for each of its bootstrap draws. (Epoch's bootstrap itself is not reproduced; only
   its point estimator is.)
5. Report, for each model, the standard deviation of the simulated ECI estimates under
   each estimator, against the full-sample ECI from each.

Run with threads:  julia -t auto "src/ECI bootstrap.jl"
=#

using CSV, DataFrames, LinearAlgebra, Printf, Random, Statistics
using Distributions, Plots
include(joinpath(@__DIR__, "HetFracLogit.jl"))
include(joinpath(@__DIR__, "EpochEstimator.jl"))

const LOWER_ANCHOR, UPPER_ANCHOR = "Claude 3.5 Sonnet", "GPT-5"
const ANCHOR_BENCHMARK = "Winogrande"   # Epoch's estimator pins this benchmark's slope at 1
const N_SIMS = 100
const SEED = 20261012

# ---------------------------------------------------------------------------- full-sample fit
df = read_epoch_csv("eci_benchmarks.csv")   # Epoch's processed data; the Python scripts rebuild it from raw scores (eci_data.py)
des = build_design(df; fixed = Dict(LOWER_ANCHOR => 1, UPPER_ANCHOR => 2))
models, benchmarks = des.models, des.benchmarks
m = HetFracLogit(df.performance, des.X, des.Z, des.xnames, des.znames; offset = des.offset)
println("full-sample fit: ", @elapsed(res = fit(m)), " seconds, log-likelihood ", res.llf)

"Model capabilities (the fixed values for the constrained anchor models) from a fit's parameters."
abilities(params, names, models) = (b = merge(Dict(zip(names, params)), des.fixed); [b["model_" * l] for l in models])

# Normalization: anchors at 130 and 150. Because the anchors are constrained to the same
# values in every fit, the same affine map applies to every replication's estimates.
ability_full = abilities(res.params, res.names, models)
lower = ability_full[findfirst(==(LOWER_ANCHOR), models)]
upper = ability_full[findfirst(==(UPPER_ANCHOR), models)]
S = (150 - 130) / (upper - lower)
to_eci(ability) = (ability .- lower) .* S .+ 130
eci_full = to_eci(ability_full)
se_full = S .* sqrt.([get(Dict(zip(res.names, diag(res.V))), "model_" * l, 0.0) for l in models])  # robust SEs, ECI units (0 for the anchors)

# ---------------------------------------------------------------------------- noise calibration
p_fit = expit.(eta_sigma(m, res.params)[1])     # fitted expected scores
resid = m.y .- p_fit
bench_idx = Dict(l => i for (i, l) in enumerate(benchmarks))
model_idx = Dict(l => i for (i, l) in enumerate(models))
kb = [bench_idx[x] for x in df.benchmark]       # benchmark of each observation
jm = [model_idx[x] for x in df.model]           # model of each observation

"Effective item count per benchmark: sum p(1-p) / sum e^2 over the observations on it, rounded to an integer >= 1."
function effective_items(p, e, kb, nbench)
    num = zeros(nbench)
    den = zeros(nbench)
    @inbounds for i in eachindex(p)
        num[kb[i]] += p[i] * (1 - p[i])
        den[kb[i]] += e[i]^2
    end
    max.(1, round.(Int, num ./ den))
end
N_items = effective_items(p_fit, resid, kb, length(benchmarks))
calib = DataFrame(benchmark = benchmarks, n_obs = [count(==(k), kb) for k in eachindex(benchmarks)], N_items = N_items)
println("effective item counts per benchmark:")
show(stdout, sort(calib, :N_items); allrows = true, eltypes = false)
println()

# ---------------------------------------------------------------------------- Epoch's estimator, full sample
anchor_bench = findfirst(==(ANCHOR_BENCHMARK), benchmarks)
ilow, ihigh = model_idx[LOWER_ANCHOR], model_idx[UPPER_ANCHOR]
epoch_model(y) = EpochModel(y, jm, kb, length(models), length(benchmarks), anchor_bench)
"Epoch's ECI estimates from a fit of its estimator: capabilities mapped by the fit's own anchors."
epoch_eci(r) = epoch_scale(r.C, r.D, r.alpha, ilow, ihigh).eci
println("full-sample Epoch fit: ", @elapsed(epoch_full = fit_epoch(epoch_model(m.y))), " seconds, objective ", epoch_full.objective)
eci_epoch_full = epoch_eci(epoch_full)

# ---------------------------------------------------------------------------- simulation
"Binomial-proportion scores around the fitted expected scores: y_i = Binomial(N_k, p_i) / N_k."
function simulate_scores!(y, rng, p, N_items, kb)
    @inbounds for i in eachindex(y)
        n = N_items[kb[i]]
        y[i] = rand(rng, Binomial(n, p[i])) / n
    end
    y
end

"""
Models whose simulated scores are all 0 or all 1. Their capability is then unidentified
(the logit index wants to go to -Inf or +Inf: separation), so their estimates are dropped.
"""
function separated_models(y, jm, nmodels)
    all0 = trues(nmodels)
    all1 = trues(nmodels)
    @inbounds for i in eachindex(y)
        y[i] == 0 || (all0[jm[i]] = false)
        y[i] == 1 || (all1[jm[i]] = false)
    end
    all0 .| all1
end

# The simulations are independent, so they run on all of Julia's threads. Each simulation
# gets its own generator seeded from its index, so the results do not depend on the number
# of threads or their scheduling.
est = Matrix{Float64}(undef, length(models), N_SIMS)        # ML ECI estimates, one column per simulation
est_epoch = similar(est)                                    # Epoch's, on the same simulated scores
bound_hit = Threads.Atomic{Int}(0)                          # replications in which Epoch's estimator ended on a bound
done = Threads.Atomic{Int}(0)
blas_threads = BLAS.get_num_threads()
Threads.nthreads() > 1 && BLAS.set_num_threads(1)           # one BLAS thread per Julia thread, no oversubscription
println("running on ", Threads.nthreads(), " thread(s)")
sim_seconds = @elapsed Threads.@threads :dynamic for s in 1:N_SIMS
    rng = Xoshiro(SEED + s)
    y = simulate_scores!(similar(m.y), rng, p_fit, N_items, kb)
    # full-sample estimates as starting values; the gradient tolerance is looser than the default because a few
    # replications stall around 1e-7, far past any precision that matters here
    r = fit(HetFracLogit(y, m.X, m.Z, m.names, m.offset); start = res.params, gtol = 1e-6)
    @inbounds est[:, s] = to_eci(abilities(r.params, r.names, models))
    @inbounds est[separated_models(y, jm, length(models)), s] .= NaN
    r_epoch = fit_epoch(epoch_model(y); start = epoch_full.params)   # Epoch warm-starts its refits the same way
    @inbounds est_epoch[:, s] = epoch_eci(r_epoch)                   # clipping makes separation a non-issue here
    length(r_epoch.active) > 1 && Threads.atomic_add!(bound_hit, 1)  # (the pinned anchor slope is always "active")
    n = Threads.atomic_add!(done, 1) + 1
    n % 10 == 0 && println("simulation ", n, " of ", N_SIMS)
end
BLAS.set_num_threads(blas_threads)
@printf "%d simulations took %.1f seconds\n" N_SIMS sim_seconds

# ---------------------------------------------------------------------------- results
results = DataFrame(
    model = models,
    eci = eci_full,
    sd_est = [std(filter(!isnan, row)) for row in eachrow(est)],      # sd of the simulated ECI estimates
    mean_est = [mean(filter(!isnan, row)) for row in eachrow(est)],   # (both over the identified replications)
    n_separated = [count(isnan, row) for row in eachrow(est)],        # replications with all-0 or all-1 scores
    se_full = se_full,                          # for reference: full-sample robust SE on the same scale
    eci_epoch = eci_epoch_full,                 # Epoch's estimator on the real data
    sd_epoch = vec(std(est_epoch; dims = 2)),   # sd and mean of its simulated ECI estimates (all replications)
    mean_epoch = vec(mean(est_epoch; dims = 2)),
    n_benchmarks = [count(==(l), df.model) for l in models],
)
sort!(results, :eci)
show(stdout, results; allrows = true, allcols = true, eltypes = false)
println()
println("separated (model, replication) pairs dropped from the ML estimates: ", count(isnan, est), " of ", length(est))
println("replications in which Epoch's estimator ended on a bound (a slope at 0.1, typically): ", bound_hit[], " of ", N_SIMS)
@printf "median sd across models: ML %.2f, Epoch %.2f\n" median(filter(!isnan, results.sd_est)) median(results.sd_epoch)

outdir = joinpath(dirname(@__DIR__), "output", "bootstrap")   # project root/output/bootstrap; this file is in src/
mkpath(outdir)
CSV.write(joinpath(outdir, "bootstrap_eci_sd.csv"), results)
CSV.write(joinpath(outdir, "bootstrap_eci_estimates.csv"), hcat(DataFrame(model = models), DataFrame(est, ["sim_$s" for s in 1:N_SIMS])))
CSV.write(joinpath(outdir, "bootstrap_eci_estimates_epoch.csv"), hcat(DataFrame(model = models), DataFrame(est_epoch, ["sim_$s" for s in 1:N_SIMS])))

include(joinpath(@__DIR__, "ECI bootstrap summary.jl"))   # accuracy table and sd-vs-true-ECI figure, from the files just written
