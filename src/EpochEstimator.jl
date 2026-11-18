#=
Epoch's own ECI estimator, as implemented in eci-public/src/eci/fitting.py (fit_eci_model):

    performance ≈ sigmoid( alpha_b (C_m - D_b) )

fitted by penalized nonlinear least squares in probability space,

    minimize  (1/2) sum_i ( sigmoid(eta_i) - y_i )^2  +  (1/2) (lambda / n_params) sum_j theta_j^2

subject to  |C_m| <= 10,  |D_b| <= 10,  0.1 <= alpha_b <= 10,

with scores clipped into [eps, 1 - eps] (eps = 0.001), lambda = 0.1, and the slope of the anchor
benchmark (Winogrande) pinned at 1 to identify the scale; the ridge penalty resolves the remaining
translation freedom. The sum in the penalty runs over the n_params = n_models + 2 n_bench - 1
parameters, i.e. everything but the pinned slope. (Epoch's code appends one residual
sqrt(lambda * mean(theta^2)) to the observation residuals and hands them to SciPy's least_squares,
which minimizes half the sum of squares inside the box; that is the problem above.) Capabilities
are then mapped onto the ECI scale by the affine map that sends the two anchor models to 130 and
150, and difficulties by the same map; slopes are divided by its slope so predictions are preserved.

Epoch minimizes with SciPy's trust-region-reflective method. Here the same problem is solved by
Newton's method with a trust region and the analytic gradient and Hessian, inside an active-set
loop for the box: parameters that leave the box are pinned at the bound and the rest refitted, and
a pinned parameter is released again if the gradient says the objective would fall by moving it
back inside. On the real data no bound is active; in simulations the lower bound on slopes
sometimes is.
=#

using LinearAlgebra, Optim

struct EpochModel
    y::Vector{Float64}      # scores, clipped into [eps, 1 - eps]
    mi::Vector{Int}         # model of each observation, 1..n_models
    bi::Vector{Int}         # benchmark of each observation, 1..n_bench
    n_models::Int
    n_bench::Int
    anchor_bench::Int       # benchmark whose slope is pinned at 1
    lambda::Float64
    lower::Vector{Float64}  # box, per parameter
    upper::Vector{Float64}
end

"""
    EpochModel(y, mi, bi, n_models, n_bench, anchor_bench; lambda = 0.1, eps = 1e-3)

Parameter vector: [capabilities C (n_models); difficulties D (n_bench); slopes alpha (n_bench)],
the anchor benchmark's slope included (held at 1 throughout).
"""
function EpochModel(y, mi, bi, n_models, n_bench, anchor_bench; lambda = 0.1, eps = 1e-3,
                    cap_bound = 10.0, alpha_bounds = (0.1, 10.0), anchor_slope = 1.0)
    lower = vcat(fill(-cap_bound, n_models + n_bench), fill(alpha_bounds[1], n_bench))
    upper = vcat(fill(cap_bound, n_models + n_bench), fill(alpha_bounds[2], n_bench))
    lower[n_models + n_bench + anchor_bench] = upper[n_models + n_bench + anchor_bench] = anchor_slope
    EpochModel(clamp.(Float64.(y), eps, 1 - eps), Vector{Int}(mi), Vector{Int}(bi), n_models, n_bench, anchor_bench,
               lambda, lower, upper)
end

n_params(m::EpochModel) = m.n_models + 2m.n_bench - 1          # Epoch's count: the pinned slope is not a parameter
anchor_col(m::EpochModel) = m.n_models + m.n_bench + m.anchor_bench

epoch_sigmoid(x) = 1 / (1 + exp(-x))

"""
Objective at θ; fills the gradient G and Hessian H when given.
With eta = alpha (C - D):  d eta/dC = alpha,  d eta/dD = -alpha,  d eta/d alpha = C - D,
d2 eta/dC d alpha = 1,  d2 eta/dD d alpha = -1, all other second derivatives 0.
Per observation, with r = s - y and s' = s (1 - s):
  d(r^2/2)/d theta = r s' (d eta),
  d2(r^2/2)      = (s'^2 + r s' (1 - 2s)) (d eta)(d eta)' + r s' d2 eta.
"""
function epoch_objective(m::EpochModel, θ, G = nothing, H = nothing)
    nm, nb = m.n_models, m.n_bench
    ia = anchor_col(m)
    ρ = m.lambda / n_params(m)
    f = 0.5 * ρ * (sum(abs2, θ) - θ[ia]^2)
    if G !== nothing
        G .= ρ .* θ
        G[ia] = 0
    end
    if H !== nothing
        H .= 0
        for j in eachindex(θ)
            H[j, j] = ρ
        end
        H[ia, ia] = 0
    end
    @inbounds for i in eachindex(m.y)
        c = m.mi[i]
        d = nm + m.bi[i]
        a = nm + nb + m.bi[i]
        α = θ[a]
        u = θ[c] - θ[d]
        s = epoch_sigmoid(α * u)
        r = s - m.y[i]
        f += 0.5 * r^2
        (G === nothing && H === nothing) && continue
        ds = s * (1 - s)
        g = r * ds
        if G !== nothing
            G[c] += g * α
            G[d] -= g * α
            G[a] += g * u
        end
        if H !== nothing
            h = ds^2 + r * ds * (1 - 2s)
            hαα = h * α * α
            H[c, c] += hαα
            H[d, d] += hαα
            H[c, d] -= hαα
            H[d, c] -= hαα
            H[a, a] += h * u * u
            hca = h * α * u + g
            H[c, a] += hca
            H[a, c] += hca
            H[d, a] -= hca
            H[a, d] -= hca
        end
    end
    f
end

"Newton trust-region minimization over the parameters in `free`, the others held at their values in θ."
function newton_over(m::EpochModel, θ, free; gtol, maxiter)
    G = similar(θ)
    H = zeros(length(θ), length(θ))
    function full(θr)
        θ[free] = θr
        epoch_objective(m, θ, G, H)
    end
    f(θr) = (θ[free] = θr; epoch_objective(m, θ))
    g!(Gr, θr) = (full(θr); Gr .= G[free]; nothing)
    h!(Hr, θr) = (full(θr); Hr .= H[free, free]; nothing)
    td = TwiceDifferentiable(f, g!, h!, θ[free])
    opt = optimize(td, θ[free], NewtonTrustRegion(), Optim.Options(g_tol = gtol, iterations = maxiter))
    θ[free] = Optim.minimizer(opt)
    opt
end

"""
Fit from `start` (default: C = D = 0, alpha = 1, the deterministic version of Epoch's jittered
start). Returns the solution, its pieces, the objective value (comparable to SciPy's `cost`), and
the indices of the parameters that ended on a bound (`active`; the pinned anchor slope always).
"""
function fit_epoch(m::EpochModel; start = nothing, gtol = 1e-8, maxiter = 1000, max_active_set_passes = 25)
    nm, nb = m.n_models, m.n_bench
    θ = start === nothing ? vcat(zeros(nm + nb), ones(nb)) : copy(start)
    θ .= clamp.(θ, m.lower, m.upper)
    active = θ .≤ m.lower .|| θ .≥ m.upper
    active[anchor_col(m)] = true
    local opt
    settled = false
    for _ in 1:max_active_set_passes
        free = findall(.!active)
        opt = newton_over(m, θ, free; gtol = gtol, maxiter = maxiter)
        Optim.converged(opt) || @warn "Epoch estimator did not converge" opt
        changed = false
        for j in free                             # pin whatever left the box
            if θ[j] < m.lower[j]
                θ[j] = m.lower[j]; active[j] = true; changed = true
            elseif θ[j] > m.upper[j]
                θ[j] = m.upper[j]; active[j] = true; changed = true
            end
        end
        if !changed                               # nothing pinned: release what wants back inside
            G = similar(θ)
            epoch_objective(m, θ, G)
            for j in findall(active)
                j == anchor_col(m) && continue
                if (θ[j] == m.lower[j] && G[j] < 0) || (θ[j] == m.upper[j] && G[j] > 0)
                    active[j] = false; changed = true
                end
            end
        end
        if !changed
            settled = true
            break
        end
    end
    settled || @warn "Epoch estimator's active set did not settle in $max_active_set_passes passes"
    (params = θ, C = θ[1:nm], D = θ[nm+1:nm+nb], alpha = θ[nm+nb+1:end], objective = epoch_objective(m, θ),
     active = findall(active), opt = opt)
end

"""
Epoch's scale: the affine map eci = a + b C that sends the capabilities of the models at
indices `low` and `high` to 130 and 150; difficulties go through the same map and slopes
are divided by b.
"""
function epoch_scale(C, D, α, low, high; eci_low = 130.0, eci_high = 150.0)
    spread = C[high] - C[low]
    spread > 0 || error("anchor capabilities do not define a scale: low = $(C[low]), high = $(C[high])")
    b = (eci_high - eci_low) / spread
    a = eci_low - b * C[low]
    (eci = a .+ b .* C, edi = a .+ b .* D, slope = α ./ b, a = a, b = b)
end
