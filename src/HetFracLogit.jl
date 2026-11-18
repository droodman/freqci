#=
Fractional logit with multiplicative heteroskedasticity, like Stata's

    fracreg logit y x..., het(z...)

Model (quasi-ML, Bernoulli log-likelihood on fractional y in [0, 1]):

    E[y | x, z] = Lambda( (x'b + offset) / exp(z'g) )

The offset is the known part of the mean index, used for coefficients constrained to
fixed values (Stata's constr()): such a coefficient times its column is just a known term,
so the column is moved out of x into the offset and the remaining parameters are free.

Shared by "My ECI.jl" (the Stata translation) and "ECI bootstrap.jl".
=#

using CSV, DataFrames, Downloads, LinearAlgebra, Statistics
using Distributions, GLM, Optim

# ---------------------------------------------------------------------------- data
"""
Epoch's data file from data/ (next to this file), downloaded there from epoch.ai first if it
is missing. epoch.ai sometimes drops a connection without answering, so the download is retried.
"""
function read_epoch_csv(name; attempts = 3)
    path = joinpath(dirname(@__DIR__), "data", name)   # project root/data; this file is in src/
    if !isfile(path)
        mkpath(dirname(path))
        url = "https://epoch.ai/data/" * name
        for attempt in 1:attempts
            try
                Downloads.download(url, path; timeout = 60)
                break
            catch e
                rm(path; force = true)   # leave no partial file behind
                attempt == attempts && rethrow()
                @warn "download failed; retrying" url exception = e
                sleep(2)
            end
        end
    end
    CSV.read(path, DataFrame)
end

struct HetFracLogit
    y::Vector{Float64}
    X::Matrix{Float64}        # mean equation (free coefficients only)
    Z::Matrix{Float64}        # log-scale equation (no constant)
    names::Vector{String}     # parameter names: mean equation, then lnsigma equation
    offset::Vector{Float64}   # known part of the mean index, e.g. coefficients constrained to fixed values
end

HetFracLogit(y, X, Z, xnames::AbstractVector{<:AbstractString}, znames::AbstractVector{<:AbstractString}; offset = zeros(length(y))) =
    HetFracLogit(Vector{Float64}(y), Matrix{Float64}(X), Matrix{Float64}(Z), vcat(xnames, "lnsigma_" .* znames), Vector{Float64}(offset))

k_mean(m::HetFracLogit) = size(m.X, 2)
k_scale(m::HetFracLogit) = size(m.Z, 2)

expit(x) = 1 / (1 + exp(-x))
log1pexp(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))   # log(1 + e^x), stably

"Linear index eta = (x'b + offset) / sigma and sigma = exp(z'g), one per observation."
function eta_sigma(m::HetFracLogit, θ)
    k = k_mean(m)
    xb = m.X * view(θ, 1:k)
    zg = m.Z * view(θ, k+1:length(θ))
    η = similar(xb)
    σ = similar(xb)
    @inbounds for i in eachindex(xb)
        σ[i] = exp(zg[i])
        η[i] = (xb[i] + m.offset[i]) / σ[i]
    end
    η, σ
end

"Per-observation log-likelihood  y*log(Lambda(eta)) + (1-y)*log(1-Lambda(eta)), written stably."
function loglike_from_eta(m::HetFracLogit, η)
    ll = 0.0
    @inbounds for i in eachindex(η)
        y = m.y[i]
        ll -= y * log1pexp(-η[i]) + (1 - y) * log1pexp(η[i])
    end
    ll
end
loglike(m::HetFracLogit, θ) = loglike_from_eta(m, eta_sigma(m, θ)[1])

"""
The pieces shared by the score and the Hessian at θ:
r = y - Lambda(eta),  w = Lambda(1 - Lambda),  D = d eta / d theta = [x/sigma, -eta z].
"""
function derivs(m::HetFracLogit, θ)
    η, σ = eta_sigma(m, θ)
    n, k, kz = length(η), k_mean(m), k_scale(m)
    r = similar(η)
    w = similar(η)
    D = Matrix{Float64}(undef, n, k + kz)
    @inbounds for i in 1:n
        p = expit(η[i])
        r[i] = m.y[i] - p
        w[i] = p * (1 - p)
        for j in 1:k
            D[i, j] = m.X[i, j] / σ[i]
        end
        for j in 1:kz
            D[i, k+j] = -η[i] * m.Z[i, j]
        end
    end
    (η = η, σ = σ, r = r, w = w, D = D)
end

score_obs(m::HetFracLogit, θ) = (d = derivs(m, θ); d.r .* d.D)
score(m::HetFracLogit, θ) = (d = derivs(m, θ); d.D' * d.r)

function hessian_from_derivs(m::HetFracLogit, d)
    # With eta = (x'b + offset) / exp(z'g):  d eta/db = x/sigma,  d eta/dg = -eta z,
    # d2 eta/db dg' = -(x/sigma) z',  d2 eta/dg dg' = eta z z',  d2 eta/db db' = 0.
    # H = sum_i [ -p(1-p) (d eta)(d eta)' + (y - p) d2 eta ].
    k = k_mean(m)
    Z = m.Z
    H = -(d.D .* d.w)' * d.D
    Xs = view(d.D, :, 1:k)
    Hbg = -(Xs .* d.r)' * Z
    H[1:k, k+1:end] .+= Hbg
    H[k+1:end, 1:k] .+= Hbg'
    H[k+1:end, k+1:end] .+= (Z .* (d.r .* d.η))' * Z
    H
end
hessian(m::HetFracLogit, θ) = hessian_from_derivs(m, derivs(m, θ))

"""
Fit by Newton's method with the analytic Hessian and a trust region (Optim's
NewtonTrustRegion), which safeguards the step like Stata's ml does with step halving.
The objective, gradient and Hessian share one computation of the common pieces per point.
Returns a named tuple with the estimates, robust (sandwich, HC0) covariance, and log-likelihood.
"""
function fit(m::HetFracLogit; start = nothing, gtol = 1e-8, maxiter = 1000)
    if start === nothing
        # Start the mean equation at the plain fractional logit (a Binomial GLM) and
        # the variance equation at zero.
        glm0 = glm(m.X, m.y, Binomial(), LogitLink(); offset = m.offset)
        start = vcat(coef(glm0), zeros(k_scale(m)))
    end
    last_θ = fill(NaN, length(start))
    last_d = Ref{Any}(nothing)
    function common(θ)
        if θ != last_θ
            copyto!(last_θ, θ)
            last_d[] = derivs(m, θ)
        end
        last_d[]
    end
    f(θ) = -loglike_from_eta(m, common(θ).η)
    g!(G, θ) = (d = common(θ); mul!(G, d.D', d.r); G .*= -1)
    fg!(G, θ) = (g!(G, θ); f(θ))
    h!(H, θ) = (H .= .-hessian_from_derivs(m, common(θ)))
    td = TwiceDifferentiable(f, g!, fg!, h!, start)
    opt = optimize(td, start, NewtonTrustRegion(), Optim.Options(g_tol = gtol, iterations = maxiter))
    Optim.converged(opt) || @warn "optimizer did not converge" opt
    θ = Optim.minimizer(opt)
    d = derivs(m, θ)
    Hinv = inv(hessian_from_derivs(m, d))
    S = d.r .* d.D                                   # per-observation scores
    V = Hinv * (S' * S) * Hinv                       # robust sandwich covariance (HC0)
    (params = θ, V = V, llf = -Optim.minimum(opt), names = m.names, model = m, opt = opt)
end

"Coefficient table in the style of a regression summary."
function summary_table(res)
    se = sqrt.(diag(res.V))
    z = res.params ./ se
    DataFrame(
        name = res.names, coef = res.params, se = se, z = z,
        p = 2 .* ccdf.(Normal(), abs.(z)),
        ci_low = res.params .- quantile(Normal(), 0.975) .* se,
        ci_high = res.params .+ quantile(Normal(), 0.975) .* se,
    )
end

# ---------------------------------------------------------------------------- design matrices
"Zero-one dummy columns for every level (sorted), with names prefix * level."
function dummies(v, levels, prefix)
    Float64[v[i] == l for i in eachindex(v), l in levels], prefix .* string.(levels)
end

"""
Design matrices for  fracreg performance ibn._*_id, het(ibn._benchmark_id) constr(...) nocons:
dummies for every model and every benchmark in the mean equation (no constant), dummies for
every benchmark in the log-scale equation. Without constraints the parameters are not
identified: the model dummies and the benchmark dummies both sum to one (location), and
scaling every b by c while adding log c to every g leaves the fit unchanged (scale). The
model coefficients named in `fixed` (model name => value) are constrained to those values,
which pins down both; their columns are moved out of X into the offset. The returned `fixed`
maps the full parameter names of the constrained coefficients to their values.
"""
function build_design(df; fixed)
    models = sort(unique(df.model))
    benchmarks = sort(unique(df.benchmark))
    all(l in models for l in keys(fixed)) || error("fixed coefficients must name models in the data")
    Xm, xm_names = dummies(df.model, models, "model_")
    Xb, xb_names = dummies(df.benchmark, benchmarks, "benchmark_")
    fixed_names = Dict("model_" * l => Float64(v) for (l, v) in fixed)
    isfixed = [haskey(fixed_names, n) for n in xm_names]
    offset = Xm[:, isfixed] * [fixed_names[n] for n in xm_names[isfixed]]
    X = hcat(Xm[:, .!isfixed], Xb)
    (X = X, xnames = vcat(xm_names[.!isfixed], xb_names), Z = Xb, znames = xb_names, offset = offset, fixed = fixed_names,
     models = models, benchmarks = benchmarks)
end
