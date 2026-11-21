# Fit the Bernoulli ("superexponential") diffusion of Roodman (2020), "Modeling the Human Trajectory", to exp(frontier ECI).
# Julia version of frontier_feller.do, on the Julia transliteration of asdf in src/asdf/.
# Run from the project root (freqci/):  julia --project=src/asdf src/frontier_feller.jl
#
# Model: Y = X^gamma with X a Feller diffusion; equivalently dY = (s Y^(1+B) + delta Y) dt + sigma Y^(1+B/2) dW.
# With z = ln Y:  dz = [(s - sigma^2/2) e^(Bz) + delta] dt + sigma e^(Bz/2) dW
#   B = 0 (the limit gamma -> +/-infinity): dz = (alpha + beta z) dt + sigma dW; with beta = 0, Brownian motion with drift
#   B < 0: variance falls as z rises, and the drift tends to delta
#   B > 0: drift and variance rise with the level of z; z can reach infinity in finite time ("take-off")
# z = (ECI - ECI0) / ECIscale. An affine change of the ECI scale maps the model into itself (B -> B/d), so the convention does not matter.
#
# Data points: the frontier models of data/frontier_models.csv (OpenAI, Anthropic, Google) that are in Epoch's sample.
# Each one's predecessor is the same company's previous frontier model; each company's first model serves only as a starting value.
# When a company released two frontier models on one day, the higher-scoring is kept (the model needs a positive time gap).
# Two samples: all such links, and the reasoning era (links that start on or after 12 Sep 2024, the break date of o1_break.py).
# Standard errors: from ML, and with the uncertainty of the ECI estimates added (see analyze()).
#
# Input:  output/betabinom/model_tbl_betabinom.csv (eci_flf = floored fractional logit ECI, model level, Epoch's sample)
#         output/betabinom/eci_flf_cov.csv (joint covariance of those ECIs; both written by "My ECI betabinom.py")
#         data/frontier_models.csv (the frontier marker, and each model's maker)
# Output: output/feller_julia/frontier_series.csv, feller_estimates.csv;
#         output/feller_julia/feller_frontier.png, feller_paths_<company>.png, feller_paths_era_<company>.png, feller_median_next_year.png

using CSV, DataFrames, Dates, Printf, Random, LinearAlgebra, CairoMakie
using SpecialFunctions: gamma_inc, gamma_inc_inv

include(joinpath(@__DIR__, "asdf", "Asdf.jl"))
using .Asdf

const here = dirname(@__DIR__)   # project root: data/ and output/
const outdir = joinpath(here, "output", "feller_julia")
mkpath(outdir)
Random.seed!(902381476)

const ECI0 = 100.0      # z = (ECI - ECI0) / ECIscale; any choice gives the same fit
const ECIscale = 10.0
const BREAK = Date(2024, 9, 12)   # the break date of o1_break.py (o1-preview)
const COMPANIES = ["OpenAI", "Anthropic", "Google"]

# ------------------------------------------------------------------------------------------------------------- data
frontier = CSV.read(joinpath(here, "data", "frontier_models.csv"), DataFrame)
frontier.company = [occursin("Google", m) ? "Google" : m for m in frontier.maker]
tbl = CSV.read(joinpath(here, "output", "betabinom", "model_tbl_betabinom.csv"), DataFrame)
println("Frontier models not in Epoch's sample: ", join(setdiff(frontier.model, tbl.model), ", "))

models = innerjoin(select(tbl, :model, :releasedate => :t, :eci_flf => :eci, :se_flf => :se, :n_benchmarks), select(frontier, :model, :company), on=:model)
sort!(models, [:company, :t, order(:eci, rev=true)])
models = combine(groupby(models, [:company, :t]), first)   # one model per company per day: the highest-scoring
models.year = 2023 .+ Dates.value.(models.t .- Date(2023, 1, 1)) ./ 365.25
sort!(models, [:company, :year])
nm = nrow(models)

# a link is (index of its starting model, index of its final model)
links = [(i - 1, i) for i in 2:nm if models.company[i] == models.company[i-1]]
eralinks = [l for l in links if models.t[l[1]] >= BREAK]   # reasoning era: each company's first model from BREAK is a starting value only
"Transitions as estimation data, from a vector of ECIs"
makedata(eci, lk; eci0=ECI0, scale=ECIscale) =
  EstData([models.year[e] - models.year[s] for (s, e) in lk], [exp((eci[s] - eci0) / scale) for (s, e) in lk], [exp((eci[e] - eci0) / scale) for (s, e) in lk])

series = DataFrame(company=models.company, model=models.model, t=models.t, eci=models.eci, se=models.se, n_benchmarks=models.n_benchmarks,
                   predecessor=Vector{Union{Missing,String}}(missing, nm), gap_days=Vector{Union{Missing,Int}}(missing, nm), eci_gain=Vector{Union{Missing,Float64}}(missing, nm))
for (s, e) in links
  series.predecessor[e] = models.model[s]; series.gap_days[e] = Dates.value(models.t[e] - models.t[s]); series.eci_gain[e] = models.eci[e] - models.eci[s]
end
CSV.write(joinpath(outdir, "frontier_series.csv"), series)
show(select(series, Not(:n_benchmarks)), allrows=true, truncate=40); println()
for (name, lk) in (("all links", links), ("reasoning era", eralinks))
  println(name, ": ", length(lk), " links; ", join(("$c $(count(l -> models.company[l[2]] == c, lk))" for c in COMPANIES), ", "))
end

# covariance of the ECI estimates, for the models here, in their order here
covtbl = CSV.read(joinpath(here, "output", "betabinom", "eci_flf_cov.csv"), DataFrame)
@assert names(covtbl)[2:end] == covtbl.model
pos = indexin(models.model, covtbl.model)
const ECIcov = Matrix{Float64}(covtbl[pos, 2:end])[:, pos]
@assert maximum(abs.(sqrt.(diag(ECIcov)) .- models.se)) < 1e-6   # agrees with the standard errors in model_tbl_betabinom.csv

# ------------------------------------------------------------------------------------------------------------- estimation
# Starts with gamma < 0 (B > 0) and gamma > 0 (B < 0): the optimizer cannot cross between them, since B = 0 is gamma = +/-infinity.
# And both boundary types for X: absorbing (which requires nu <= 0) and reflecting (nu > -1; with nu >= 0, X never reaches 0)
const STARTS = Dict(false => [[0, 0, -1, -1], [-5, -.4, -3, -1.6], [-6, 0, -2, -1], [-4, .5, -50, 4], [-5.5, .5, -120, 6], [-8, .3, -900, 16]],
                    true  => [[-3, 0, 1, -3], [-3, 0, 5, 3], [-7.5, -.1, 80, -40]])

"Fit the Bernoulli diffusion from several starting points and both boundary types; keep the best converged fit"
function fitfeller(d::EstData)
  best = nothing
  for reflect in (false, true), start in STARTS[reflect]
    f = fitbernoudiff(d, start; reflect)
    if f.converged && (best === nothing || f.ll > best.ll)
      best = merge(f, (reflect=reflect,))
    end
  end
  best === nothing && error("the Bernoulli diffusion did not converge from any starting point")
  return best
end

expm1div(x) = x == 0 ? 1.0 : expm1(x) / x
"""
The B = 0 member of the family: as gamma -> +/-infinity with b fixed, the model tends to dz = (alpha + beta z) dt + sigma dW, with
beta = b. Brownian motion with drift is the case beta = 0. Fitted by ML from its Gaussian transition density: for each beta, alpha
and sigma have closed forms, and the resulting profile likelihood is maximized over beta. Returns the log likelihood of Y (that of
z minus the sum of z), beta, its standard error from the curvature of the profile likelihood, alpha and sigma.
"""
function fitlineardrift(z0, z, dt)
  N = length(z)
  function profile(beta)
    c = dt .* expm1div.(beta .* dt); w = dt .* expm1div.(2 .* beta .* dt)   # mean = z0 e^(beta dt) + alpha c; variance = sigma^2 w
    r = z .- z0 .* exp.(beta .* dt)
    alpha = sum(c .* r ./ w) / sum(c .* c ./ w)
    sig2 = sum((r .- alpha .* c) .^ 2 ./ w) / N
    return (ll=-N / 2 * (log(2π * sig2) + 1) - sum(log.(w)) / 2 - sum(z), alpha=alpha, sigma=sqrt(sig2))
  end
  grid = -5:.05:5
  b0 = grid[argmax([profile(b).ll for b in grid])]
  lo, hi = b0 - .05, b0 + .05; phi = (sqrt(5) - 1) / 2   # golden-section search
  while hi - lo > 1e-10
    x1 = hi - phi * (hi - lo); x2 = lo + phi * (hi - lo)
    profile(x1).ll > profile(x2).ll ? (hi = x2) : (lo = x1)
  end
  beta = (lo + hi) / 2; p = profile(beta); h = 1e-4
  d2 = (profile(beta + h).ll - 2 * p.ll + profile(beta - h).ll) / h^2
  return (ll=p.ll, beta=beta, se_beta=sqrt(-1 / d2), alpha=p.alpha, sigma=p.sigma)
end

chi2tail(df, x) = gamma_inc(df / 2, max(x, 0.0) / 2)[2]

"Delta method: values of f at theta, and their covariance given that of theta (derivatives by central differences, as nlcom does)"
function deltamethod(f, theta, V)
  v = f(theta)
  Jf = zeros(length(v), length(theta))
  for j in eachindex(theta)
    h = 1e-6 * max(1.0, abs(theta[j]))
    tp = copy(theta); tp[j] += h; tm = copy(theta); tm[j] -= h
    Jf[:, j] = (f(tp) .- f(tm)) ./ (2h)
  end
  return v, Jf * V * Jf'
end

"""
Derived quantities, in units of ECI points and years. The model in ECI units:
  drift(ECI) = delta + k exp(B (ECI - ECI0)),  SD(ECI) = sd0 exp(B (ECI - ECI0) / 2)
Also drift and SD at given ECIs; the ECI at which drift is 0, if delta and k have opposite signs; and, when B > 0 and X can reach 0
(gamma < 0, nu <= 0), the median take-off date for each company from its latest frontier model: the date by which z has reached
infinity with probability 1/2 (formula from asdfSuperNL.ado).
"""
function derivedquantities(theta, levels, latest)
  lna, b, nu, gamma = theta
  names = ["B", "delta", "k", "sd0"]
  for e in levels
    push!(names, "drift$(round(Int, e))", "sd$(round(Int, e))")
  end
  haszero = b * nu < 0
  haszero && push!(names, "zerodrift")
  takesoff = gamma < 0 && nu <= 0
  takesoff && append!(names, "takeoff_" .* first.(latest))
  function f(th)
    lna, b, nu, gamma = th
    a = exp(lna)
    v = [-1 / gamma / ECIscale, b * gamma * ECIscale, ECIscale * a * gamma * nu, ECIscale * sqrt(2a) * abs(gamma)]
    for e in levels
      z = (e - ECI0) / ECIscale
      push!(v, ECIscale * (a * gamma * nu * exp(-z / gamma) + b * gamma), ECIscale * sqrt(2a) * abs(gamma) * exp(-z / (2gamma)))
    end
    haszero && push!(v, ECI0 - ECIscale * gamma * log(-b / (a * nu)))
    if takesoff
      for (_, t, z) in latest
        T0 = exp(z / gamma) / a / gamma_inc_inv(-nu, .5, .5)
        push!(v, t + (b != 0 ? -log1p(-b * T0) / b : T0))
      end
    end
    return v
  end
  return names, f
end

results = DataFrame(sample=String[], param=String[], est=Float64[], se=Float64[], se_eci=Float64[])
todate(y) = Date(2023, 1, 1) + Day(round(Int, (y - 2023) * 365.25))
latest = [(c, maximum(models.year[models.company .== c]), (models.eci[findlast(models.company .== c)] - ECI0) / ECIscale) for c in COMPANIES]

"""
Fit and report for the links `lk`. Standard errors are reported twice: from ML, and with the uncertainty of the ECI estimates added.
  The fit takes the ECIs as data. To first order, estimation error in them with covariance V adds J V J' to the covariance of the
  estimates, where J = d(estimates)/d(ECIs) is found by central differences: each ECI is moved +/-h and the model refitted.
    covariance = ML covariance + J V J'
  This is conservative. The ML covariance is computed as if every observed change between releases were a move of the diffusion, so
  it already reflects some of the ECI error. In the two-stage fit of o1_break.py that part is exactly the diagonal of V, and only the
  off-diagonal of V is added. That does not carry over: here J (V - diag V) J' is negative (the errors of successive models are
  positively correlated and largely cancel in the changes) and can exceed the ML variances of b and gamma, which gives negative
  variances. So the whole of J V J' is added instead.
"""
function analyze(name, lk)
  println("\n", "-"^100, "\nSample: ", name, "\n", "-"^100)
  d = makedata(models.eci, lk)
  fit = fitfeller(d)
  theta = fit.theta
  bm = fitgbm(d)
  z0 = [(models.eci[s] - ECI0) / ECIscale for (s, e) in lk]; z = [(models.eci[e] - ECI0) / ECIscale for (s, e) in lk]
  b0 = fitlineardrift(z0, z, d.tDelta)

  # J: one column per model; zero for models that neither start nor end a link of the sample
  J = zeros(4, nm); h = .1  # ECI points
  for m in unique(vcat(first.(lk), last.(lk)))
    est = map((h, -h)) do dh
      e = copy(models.eci); e[m] += dh
      f = fitbernoudiff(makedata(e, lk), theta; reflect=fit.reflect, tol=1e-10, ltol=1e-12, nrtol=1e-10)
      f.converged || println("refit for the derivative with respect to the ECI of ", models.model[m], " did not converge")
      f.theta
    end
    J[:, m] = (est[1] .- est[2]) ./ (2h)
  end
  Veci = fit.V .+ J * ECIcov * J'

  levels = [125.0, 150.0, ECI0 + ECIscale * maximum(z)]
  names, f = derivedquantities(theta, levels, latest)
  v, Vd = deltamethod(f, theta, fit.V)
  _, Vd2 = deltamethod(f, theta, Veci)

  N = length(lk)
  @printf("%s: %d links; %s boundary; log likelihood: diffusion %.4f, B = 0 %.4f, Brownian motion with drift %.4f\n", name, N, fit.reflect ? "reflecting" : "absorbing", fit.ll, b0.ll, bm.ll)
  @printf("LR test of B = 0 (1 d.f.): chi2 = %.3f, p = %.4f\n", 2 * (fit.ll - b0.ll), chi2tail(1, 2 * (fit.ll - b0.ll)))
  @printf("LR test of beta = 0 within B = 0 (1 d.f.): chi2 = %.3f, p = %.4f\n", 2 * (b0.ll - bm.ll), chi2tail(1, 2 * (b0.ll - bm.ll)))
  @printf("LR test of Brownian motion with drift (2 d.f.): chi2 = %.3f, p = %.4f\n", 2 * (fit.ll - bm.ll), chi2tail(2, 2 * (fit.ll - bm.ll)))
  a_bm = exp(bm.theta[1])
  @printf("Brownian motion with drift: drift %.2f ECI points/yr, SD %.2f points/sqrt(yr).  B = 0: beta %.4f (SE %.4f), sigma %.2f\n",
          ECIscale * (bm.theta[2] - a_bm), ECIscale * sqrt(2a_bm), b0.beta, b0.se_beta, ECIscale * b0.sigma)
  println("SEs of lna, b, nu, gamma: from ML ", round.(sqrt.(diag(fit.V)), sigdigits=4), "; from ECI error alone, J V J' ", round.(sqrt.(diag(J * ECIcov * J')), sigdigits=4),
          "; if independent across models, J diag(V) J' ", round.(sqrt.(diag(J * Diagonal(diag(ECIcov)) * J')), sigdigits=4))
  println("\nStandard errors: from ML, and with the uncertainty of the ECI estimates added (ML + J V J')")
  @printf("%-20s %12s %12s %12s\n", "", "estimate", "SE, ML", "SE, + ECI")
  for (p, e, s1, s2) in zip(vcat(["lna", "b", "nu", "gamma"], names), vcat(theta, v), sqrt.(vcat(diag(fit.V), diag(Vd))), sqrt.(vcat(diag(Veci), diag(Vd2))))
    @printf("%-20s %12.4f %12.4f %12.4f\n", p, e, s1, s2)
    push!(results, (name, p, e, s1, s2))
  end
  if any(startswith("takeoff"), names)
    for (c, _, _) in latest
      println("Median take-off, ", c, ", from ", models.model[findlast(models.company .== c)], ": ", todate(v[findfirst(==("takeoff_" * c), names)]))
    end
  else
    println("No take-off: B <= 0 or X cannot reach 0")
  end
  for (p, e, s) in (("N", N, NaN), ("ll", fit.ll, NaN), ("ll_B0", b0.ll, NaN), ("ll_bm", bm.ll, NaN), ("beta_B0", b0.beta, b0.se_beta))
    push!(results, (name, p, e, s, NaN))
  end
  return fit
end

fits = Dict("main" => analyze("main", links), "era" => analyze("era", eralinks))
CSV.write(joinpath(outdir, "feller_estimates.csv"), results)

# check invariance to the ECI scale (all-links fit): same data with z' = (ECI - 130) / 20. B per ECI point should not change;
# log likelihoods should differ only by the Jacobian of Y -> Y': sum of ln(dY'/dY) = sum of (z' - z) - N ln 2
let fit = fits["main"], (lna, b, nu, gamma) = fits["main"].theta
  start = [lna - (130 - ECI0) / ECIscale / gamma, b, nu, gamma * ECIscale / 20]   # the main estimates, mapped to the new scale
  f2 = fitbernoudiff(makedata(models.eci, links; eci0=130.0, scale=20.0), start; reflect=fit.reflect)
  sumdz = sum((models.eci[e] - 130) / 20 - (models.eci[e] - ECI0) / ECIscale for (s, e) in links)
  @printf("\nAll-links fit: B per ECI point = %.8f, log likelihood = %.6f\n", -1 / gamma / ECIscale, fit.ll)
  @printf("Rescaled:      B per ECI point = %.8f, adjusted log likelihood = %.6f\n", -1 / f2.theta[4] / 20, f2.ll + sumdz - length(links) * log(20 / ECIscale))
end

# ------------------------------------------------------------------------------------------------------------- figures
toeci(Y) = ECI0 .+ ECIscale .* log.(Y)
lmroman = joinpath(get(ENV, "LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts", "lmroman10-regular.otf")
set_theme!(fonts=(; regular=isfile(lmroman) ? lmroman : "TeX Gyre Heros Makie", bold=isfile(lmroman) ? lmroman : "TeX Gyre Heros Makie Bold"), fontsize=16)
const BLUE = :dodgerblue; const RED = :crimson
yearticks(r) = (collect(r), string.(collect(r)))

# Median path over the next year from the latest frontier model, under the all-links and the reasoning-era fits
# (medians of 20,000 simulated paths at the point estimates; a median that has reached infinity is not drawn)
let ilast = argmax(models.year), t0 = models.year[ilast], Y0 = exp((models.eci[ilast] - ECI0) / ECIscale)
  fig = Figure(size=(900, 550))
  ax = Axis(fig[1, 1], title="Median path from $(models.model[ilast]) under the two fits", ylabel="ECI (floored fractional logit)",
            xticks=([2027, 2027.25, 2027.5, 2027.75], ["Jan 2027", "Apr 2027", "Jul 2027", "Oct 2027"]))
  println("\nMedian ECI after 0.25, 0.5, 0.75 and 1 year from ", models.model[ilast], ":")
  for (name, label, color) in (("main", "All links", BLUE), ("era", "Reasoning era", RED))
    sim = simbernoudiff(fits[name].theta; reflect=fits[name].reflect, Y0, T=1, Tsamp=122, Tres=10, M=20000, t0)
    med = toeci(pathquantiles(sim.Y, 2)[:, 1])
    ok = isfinite.(med)
    lines!(ax, sim.t[ok], med[ok]; color)
    text!(ax, sim.t[ok][end], med[ok][end]; text=" " * label, color, align=(:left, :center))
    println("  ", rpad(label, 14), join((@sprintf("%8.2f", med[i]) for i in (31, 62, 92, 123)), ""))
  end
  scatter!(ax, [t0], [models.eci[ilast]]; color=:gray30)
  text!(ax, t0, models.eci[ilast]; text=models.model[ilast], color=:gray30, align=(:center, :top), offset=(0, -6), fontsize=13)
  xlims!(ax, t0 - .03, t0 + 1.2)
  save(joinpath(outdir, "feller_median_next_year.png"), fig; px_per_unit=3)
end

"""
Figures, one per company, for a fit and its links: each frontier model that is in a link, and the median and 5th-95th percentile
range of paths of the fitted diffusion from it to the release date of the company's next one (quantiles of 20,000 simulated paths
at the point estimates, sampled every 3 days or less). Points: models. Line: median path. Shading: 5th-95th percentiles.
"""
function pathfigures(fit, lk; suffix="", note="")
  for company in COMPANIES
    clk = [l for l in lk if models.company[l[2]] == company]
    idx = sort(unique(vcat(first.(clk), last.(clk))))
    fig = Figure(size=(1000, 650))
    ax = Axis(fig[1, 1], title=company * note, ylabel="ECI (floored fractional logit)", xticks=yearticks(2023:2027), yticks=100:10:190)
    for (s, e) in clk
      gap = models.year[e] - models.year[s]
      n = max(2, ceil(Int, gap * 365.25 / 3))
      sim = simbernoudiff(fit.theta; reflect=fit.reflect, Y0=exp((models.eci[s] - ECI0) / ECIscale), T=gap, Tsamp=n, Tres=6, M=20000, t0=models.year[s])
      q = clamp.(toeci(pathquantiles(sim.Y, 20)[:, [1, 10, 19]]), 0, 400)   # 5th percentile, median, 95th
      band!(ax, sim.t, q[:, 1], q[:, 3]; color=(BLUE, .2))
      lines!(ax, sim.t, q[:, 2]; color=BLUE, linewidth=1.5)
    end
    scatter!(ax, models.year[idx], models.eci[idx]; color=RED, markersize=9)
    for (k, i) in enumerate(idx)  # labels run down and to the right from each point; at a local peak, the label ends at the point instead
      peak = 1 < k < length(idx) && models.eci[i] > models.eci[idx[k-1]] && models.eci[i] > models.eci[idx[k+1]]
      text!(ax, models.year[i], models.eci[i]; text=models.model[i], rotation=-40π / 180, fontsize=11, color=:gray30,
            align=peak ? (:right, :bottom) : (:left, :top), offset=peak ? (-4, 4) : (4, -4))
    end
    limits!(ax, company == "Google" ? 2024.2 : 2022.95, 2027.4, 100, 190)
    save(joinpath(outdir, "feller_paths$(suffix)_$(company).png"), fig; px_per_unit=3)
  end
end
pathfigures(fits["main"], links)
pathfigures(fits["era"], eralinks; suffix="_era", note=": reasoning-era fit")

# Frontier models by company, with quantiles of paths simulated from the first and latest models at the point estimates
let fit = fits["main"], tend = 2028.0, top = 200.0
  fig = Figure(size=(1000, 620))
  ax = Axis(fig[1, 1], ylabel="ECI (floored fractional logit)", xticks=yearticks(2023:2028), yticks=120:20:200)
  ifirst = argmin(models.year); ilast = argmax(models.year)
  for (i, color, a1, a2, label) in ((ifirst, :gray50, .25, .45, "Median, from $(models.model[ifirst])"), (ilast, BLUE, .25, .45, "Median, from $(models.model[ilast])"))
    sim = simbernoudiff(fit.theta; reflect=fit.reflect, Y0=exp((models.eci[i] - ECI0) / ECIscale), T=tend - models.year[i], Tsamp=400, Tres=25, M=10000, t0=models.year[i])
    q = clamp.(toeci(pathquantiles(sim.Y, 20)[:, [1, 5, 10, 15, 19]]), 0, top)   # 5th, 25th, 50th, 75th, 95th percentiles; values above `top` are plotted there
    band!(ax, sim.t, q[:, 1], q[:, 5]; color=(color, a1), label=i == ifirst ? "5th-95th percentiles" : nothing)
    band!(ax, sim.t, q[:, 2], q[:, 4]; color=(color, a2), label=i == ifirst ? "25th-75th percentiles" : nothing)
    lines!(ax, sim.t, q[:, 3]; color, label)
  end
  for (company, color) in zip(COMPANIES, (:rebeccapurple, RED, :seagreen))
    idx = findall(models.company .== company)
    scatterlines!(ax, models.year[idx], models.eci[idx]; color, markersize=7, linewidth=1, label=company)
  end
  limits!(ax, 2022.9, 2028.1, 115, top)
  axislegend(ax; position=:lt, framevisible=false, labelsize=13)
  save(joinpath(outdir, "feller_frontier.png"), fig; px_per_unit=3)
end
println("\nWrote ", outdir)
