# Julia version of the fractional logit of ../fraclogit.py (class FracLogit), for bounded scores only: no unbounded rows
# (lnomega), and robust standard errors of type HC0 or none (no HC2, CR0, CR2, leverage).
#
# For score i of model m on benchmark k, eta_i = (theta_m + b_k) / sigma_k with sigma_k = exp(lnsigma_k), and the
# quasi-log-likelihood term is w_i [y_i log p_i + (1 - y_i) log(1 - p_i)], p_i = floor_i + (ceiling_i - floor_i) Lambda(eta_i).
# Two models' theta are fixed (anchors). Parameters in the order of fraclogit.py: theta of the free models, b (B), lnsigma (B).
#
# Differences from fraclogit.py in method, not in the model:
# - The maximizer is Newton's method with Levenberg damping (the step solves (A + lambda I) d = -g, A the Hessian of the
#   negative quasi-log-likelihood; lambda is 0 while full steps lower the objective), not SciPy's trust-krylov.
# - Each step uses the structure of A. A score involves one theta, so the theta block of A is diagonal; and each benchmark's
#   b_k and lnsigma_k form a 2 x 2 diagonal block. Eliminating theta leaves a 2B x 2B system (the Schur complement), which
#   is factored instead of the k x k one. The OLS starting values are computed the same way.
# - The per-score terms (eta, the log likelihood and its first two derivatives in eta) are computed in one pass, optionally
#   on several threads; they are then summed in a fixed order on one thread, so the results do not depend on the threads.
# Every vector and matrix used in the iterations is allocated once, in FLModel.

module FracLogit

using LinearAlgebra
using LinearAlgebra: LAPACK, BLAS

export FLModel, FLFit, startvalues, fit, negll!

struct FLModel
  # data
  y::Vector{Float64}; g::Vector{Float64}; c::Vector{Float64}; w::Vector{Float64}
  mi::Vector{Int}; bi::Vector{Int}              # each score's model and benchmark number
  models::Vector{String}; benchmarks::Vector{String}; names::Vector{String}
  M::Int; B::Int; nf::Int; k::Int
  fixed::Vector{Float64}                        # theta of the anchors; NaN for free models
  anchor::Vector{Int}                           # the anchors' model numbers, in the order given
  tcol::Vector{Int}                             # parameter number of each model's theta, 0 for anchors
  byModel::Vector{Int}; mfirst::Vector{Int}     # scores of model m: byModel[mfirst[m]:mfirst[m+1]-1]
  threaded::Bool
  # per score
  e::Vector{Float64}; ll::Vector{Float64}; l1::Vector{Float64}; l2::Vector{Float64}
  cb::Vector{Float64}; cs::Vector{Float64}      # the score's entries in A at (theta_m, b_k) and (theta_m, lnsigma_k)
  # per parameter
  theta::Vector{Float64}; sig::Vector{Float64}
  grad::Vector{Float64}                         # gradient of the negative quasi-log-likelihood
  Dt::Vector{Float64}                           # diagonal theta block of A
  Ebb::Vector{Float64}; Ebs::Vector{Float64}; Ess::Vector{Float64}   # each benchmark's 2 x 2 block of A
  # Newton step
  S::Matrix{Float64}; u::Vector{Float64}; Dl::Vector{Float64}; step::Vector{Float64}
  p::Vector{Float64}; pnew::Vector{Float64}
  # covariance: A, then its inverse, in place; the middle of the sandwich; a product
  Afull::Matrix{Float64}; Mt::Matrix{Float64}; W::Matrix{Float64}
end

function FLModel(y, model, benchmark, floor, ceiling; weights=nothing, anchors=("Claude 3.5 Sonnet" => 1.0, "GPT-5" => 2.0), threaded=false)
  n = length(y)
  models = sort(unique(String.(model))); benchmarks = sort(unique(String.(benchmark)))
  mdict = Dict(m => j for (j, m) in enumerate(models)); bdict = Dict(b => j for (j, b) in enumerate(benchmarks))
  mi = [mdict[String(m)] for m in model]; bi = [bdict[String(b)] for b in benchmark]
  M, B = length(models), length(benchmarks)
  fixed = fill(NaN, M)
  for (name, value) in anchors
    fixed[mdict[name]] = value
  end
  anchor = [mdict[name] for (name, _) in anchors]
  length(anchor) == 2 || error("two anchors are needed")
  tcol = zeros(Int, M); nf = 0
  for m in 1:M
    isnan(fixed[m]) && (tcol[m] = (nf += 1))
  end
  k = nf + 2B
  names = vcat(["model_$m" for m in models if isnan(fixed[mdict[m]])], ["benchmark_$b" for b in benchmarks], ["lnsigma_benchmark_$b" for b in benchmarks])
  byModel = sortperm(mi)
  mfirst = zeros(Int, M + 1); mfirst[1] = 1
  for i in 1:n
    mfirst[mi[i] + 1] += 1
  end
  cumsum!(mfirst, mfirst)
  w = weights === nothing ? ones(n) : Float64.(weights)
  FLModel(Float64.(y), Float64.(floor), Float64.(ceiling), w, mi, bi, models, benchmarks, names, M, B, nf, k, fixed, anchor, tcol, byModel, mfirst, threaded,
          zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), zeros(M), zeros(B), zeros(k), zeros(nf), zeros(B), zeros(B), zeros(B),
          zeros(2B, 2B), zeros(2B), zeros(nf), zeros(k), zeros(k), zeros(k), zeros(k, k), zeros(k, k), zeros(k, k))
end

@inline log1pexp(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))

# log-likelihood term and its first and second derivatives in eta, as in fraclogit.py's loglikeobs and _derivs
@inline function terms(y, g, c, w, e)
  q0 = 1 / (1 + exp(-e))
  logp = g > 0 ? log(g + (c - g) * q0) : log(c) - log1pexp(-e)
  log1mp = c < 1 ? log(1 - g - (c - g) * q0) : log(1 - g) - log1pexp(e)
  q = clamp(q0, 1e-15, 1 - 1e-15)
  mu = g + (c - g) * q
  dp = (c - g) * q * (1 - q)
  dpp = dp * (1 - 2q)
  v = mu * (1 - mu)
  ratio = dp / v
  r = y - mu
  return w * (y * logp + (1 - y) * log1mp), w * r * ratio, w * (-dp * ratio + r * (dpp / v - ratio^2 * (1 - 2mu)))
end

function _terms!(d::FLModel, range)
  @inbounds for i in range
    e = (d.theta[d.mi[i]] + d.p[d.nf + d.bi[i]]) / d.sig[d.bi[i]]
    d.e[i] = e
    d.ll[i], d.l1[i], d.l2[i] = terms(d.y[i], d.g[i], d.c[i], d.w[i], e)
  end
end

# The negative quasi-log-likelihood at d.p; with derivs, also d.grad and the pieces of A (Dt, cb, cs, Ebb, Ebs, Ess).
function negll!(d::FLModel, derivs::Bool=true)
  nf, B, n = d.nf, d.B, length(d.y)
  @inbounds for m in 1:d.M
    d.theta[m] = d.tcol[m] > 0 ? d.p[d.tcol[m]] : d.fixed[m]
  end
  @inbounds for kk in 1:B
    d.sig[kk] = exp(d.p[nf + B + kk])
  end
  if d.threaded && Threads.nthreads() > 1
    nt = Threads.nthreads(); chunk = cld(n, nt)
    Threads.@threads :static for t in 1:nt
      _terms!(d, (t - 1) * chunk + 1:min(t * chunk, n))
    end
  else
    _terms!(d, 1:n)
  end
  f = 0.0
  @inbounds for i in 1:n
    f -= d.ll[i]
  end
  derivs || return f
  fill!(d.grad, 0.0); fill!(d.Dt, 0.0); fill!(d.Ebb, 0.0); fill!(d.Ebs, 0.0); fill!(d.Ess, 0.0)
  @inbounds for i in 1:n
    kk = d.bi[i]; tc = d.tcol[d.mi[i]]
    is = 1 / d.sig[kk]; e = d.e[i]; l1 = d.l1[i]; l2 = d.l2[i]
    gb = -l1 * is                      # d(-ll)/d theta = d(-ll)/d b; d eta/d lnsigma = -eta
    gs = l1 * e
    att = -l2 * is^2                   # A = -(l2 (d eta)(d eta)' + l1 d2 eta)
    ats = (l2 * e + l1) * is
    ass = -(l2 * e + l1) * e
    d.grad[nf + kk] += gb; d.grad[nf + B + kk] += gs
    d.Ebb[kk] += att; d.Ebs[kk] += ats; d.Ess[kk] += ass
    if tc > 0
      d.grad[tc] += gb; d.Dt[tc] += att
      d.cb[i] = att; d.cs[i] = ats
    else
      d.cb[i] = 0.0; d.cs[i] = 0.0
    end
  end
  return f
end

# Solve (A + lambda I) step = -grad by eliminating theta. false if A + lambda I is not positive definite.
function newtonstep!(d::FLModel, lambda)
  nf, B = d.nf, d.B
  S, u = d.S, d.u
  @inbounds for j in 1:nf
    (d.Dl[j] = d.Dt[j] + lambda) > 0 || return false
  end
  fill!(S, 0.0)
  @inbounds for kk in 1:B
    S[kk, kk] = d.Ebb[kk] + lambda; S[kk, B + kk] = d.Ebs[kk]; S[B + kk, B + kk] = d.Ess[kk] + lambda
    u[kk] = -d.grad[nf + kk]; u[B + kk] = -d.grad[nf + B + kk]
  end
  @inbounds for m in 1:d.M          # S -= C' Dl^-1 C and u -= C' Dl^-1 r_theta, model by model (upper triangle of S)
    tc = d.tcol[m]
    tc == 0 && continue
    inv = 1 / d.Dl[tc]; rt = -d.grad[tc] * inv
    for a in d.mfirst[m]:d.mfirst[m + 1] - 1
      i = d.byModel[a]; ki = d.bi[i]; cbi = d.cb[i]; csi = d.cs[i]
      u[ki] -= cbi * rt; u[B + ki] -= csi * rt
      cbi *= inv; csi *= inv
      for b in d.mfirst[m]:d.mfirst[m + 1] - 1
        j = d.byModel[b]; kj = d.bi[j]; cbj = d.cb[j]; csj = d.cs[j]
        ki <= kj && (S[ki, kj] -= cbi * cbj)
        S[ki, B + kj] -= cbi * csj
        ki <= kj && (S[B + ki, B + kj] -= csi * csj)
      end
    end
  end
  _, info = LAPACK.potrf!('U', S)
  info == 0 || return false
  LAPACK.potrs!('U', S, u)
  @inbounds for kk in 1:2B
    d.step[nf + kk] = u[kk]
  end
  @inbounds for m in 1:d.M
    tc = d.tcol[m]
    tc == 0 && continue
    r = -d.grad[tc]
    for a in d.mfirst[m]:d.mfirst[m + 1] - 1
      i = d.byModel[a]; ki = d.bi[i]
      r -= d.cb[i] * u[ki] + d.cs[i] * u[B + ki]
    end
    d.step[tc] = r / d.Dl[tc]
  end
  return true
end

# OLS starting values as in fraclogit.py's start(): z = logit of the rescaled score, clipped to [0.005, 0.995], on model and
# benchmark terms with the first anchor's term 0, then rescaled so that the anchors hold. Writes d.p.
function startvalues(d::FLModel)
  n, M, B, nf = length(d.y), d.M, d.B, d.nf
  a1, a2 = d.anchor
  z = similar(d.y)
  for i in 1:n
    t = clamp((d.y[i] - d.g[i]) / (d.c[i] - d.g[i]), .005, .995)
    z[i] = log(t / (1 - t))
  end
  nm = zeros(M); zm = zeros(M); S = zeros(B, B); ub = zeros(B)
  for i in 1:n
    nm[d.mi[i]] += 1; zm[d.mi[i]] += z[i]; S[d.bi[i], d.bi[i]] += 1; ub[d.bi[i]] += z[i]
  end
  for m in 1:M                       # eliminate the model terms (all but a1's)
    m == a1 && continue
    for x in d.mfirst[m]:d.mfirst[m + 1] - 1
      ki = d.bi[d.byModel[x]]
      ub[ki] -= zm[m] / nm[m]
      for y in d.mfirst[m]:d.mfirst[m + 1] - 1
        S[ki, d.bi[d.byModel[y]]] -= 1 / nm[m]
      end
    end
  end
  bh = cholesky(Symmetric(S)) \ ub
  th = zeros(M)
  for m in 1:M
    m == a1 && continue
    s = zm[m]
    for x in d.mfirst[m]:d.mfirst[m + 1] - 1
      s -= bh[d.bi[d.byModel[x]]]
    end
    th[m] = s / nm[m]
  end
  v1, v2 = d.fixed[a1], d.fixed[a2]
  s = (th[a2] - th[a1]) / (v2 - v1)
  for m in 1:M
    d.tcol[m] > 0 && (d.p[d.tcol[m]] = (th[m] - th[a1]) / s + v1)
  end
  for kk in 1:B
    d.p[nf + kk] = (bh[kk] + th[a1]) / s - v1
    d.p[nf + B + kk] = -log(s)
  end
  return copy(d.p)
end

struct FLFit
  params::Vector{Float64}; V::Matrix{Float64}; Hinv::Matrix{Float64}
  llf::Float64; iterations::Int; maxgrad::Float64; converged::Bool
end

function fit(d::FLModel; start=nothing, maxiter=1000, gtol=1e-8, covtype=:HC0)
  start === nothing ? startvalues(d) : copyto!(d.p, start)
  f = negll!(d)
  # Damping by Nielsen's rule (Madsen, Nielsen and Tingleff 2004, Methods for Non-Linear Least Squares Problems, 3.2):
  # rho = actual / predicted fall of the objective; on success lambda *= max(1/3, 1 - (2 rho - 1)^3), on failure
  # lambda *= nu, nu *= 2. lambda starts at 0 (Newton) and is set to 1e-3 times the largest diagonal element of A the
  # first time a step fails. With (A + lambda I) step = -grad, the predicted fall is (-grad'step + lambda step'step) / 2.
  lambda = 0.0; nu = 2.0; it = 0
  while it < maxiter && maximum(abs, d.grad) >= gtol
    it += 1
    accepted = false
    while true
      if newtonstep!(d, lambda)
        gs = 0.0; ss = 0.0
        @inbounds for j in 1:d.k
          gs += d.grad[j] * d.step[j]; ss += d.step[j]^2
        end
        pred = (lambda * ss - gs) / 2
        copyto!(d.pnew, d.p)
        @. d.p += d.step
        fnew = negll!(d)
        if fnew <= f + 1e-14 * abs(f)        # the tolerance admits steps that change f only by rounding error, near the optimum
          rho = (f - fnew) / pred
          f = fnew; accepted = true
          lambda > 0 && (lambda *= max(1 / 3, 1 - (2rho - 1)^3)); nu = 2.0
          break
        end
        copyto!(d.p, d.pnew); negll!(d)
      end
      if lambda == 0
        lambda = 1e-3 * max(maximum(d.Dt), maximum(d.Ebb), maximum(d.Ess))
      else
        lambda *= nu; nu *= 2
      end
      lambda < 1e12 || break
    end
    accepted || (negll!(d); break)
  end
  maxg = maximum(abs, d.grad)
  Hinv, V = covariance(d, covtype)
  FLFit(copy(d.p), V, Hinv, -f, it, maxg, maxg < max(gtol, 1e-6))   # 1e-6: fraclogit.py's GTOL_ACCEPT
end

# Inverse of A (the model-based covariance) and, for :HC0, the sandwich A^-1 (sum_i s_i s_i') A^-1, at d.p (negll! must
# have been evaluated there). Only the returned matrices are allocated: one for :nonrobust (returned twice), two for :HC0.
function covariance(d::FLModel, covtype)
  covtype in (:HC0, :nonrobust) || error("covtype must be :HC0 or :nonrobust")
  nf, B, k = d.nf, d.B, d.k
  A, Mt = d.Afull, d.Mt
  fill!(A, 0.0); covtype == :HC0 && fill!(Mt, 0.0)
  @inbounds for i in eachindex(d.y)
    kk = d.bi[i]; tc = d.tcol[d.mi[i]]; is = 1 / d.sig[kk]; e = d.e[i]; l1 = d.l1[i]; l2 = d.l2[i]
    cols = (tc, nf + kk, nf + B + kk)
    A[nf + kk, nf + kk] += -l2 * is^2; A[nf + kk, nf + B + kk] += (l2 * e + l1) * is; A[nf + B + kk, nf + B + kk] += -(l2 * e + l1) * e
    if tc > 0
      A[tc, tc] += -l2 * is^2; A[tc, nf + kk] += -l2 * is^2; A[tc, nf + B + kk] += (l2 * e + l1) * is
    end
    if covtype == :HC0
      s = (l1 * is, l1 * is, -l1 * e)
      for x in 1:3, y in 1:3
        (cols[x] > 0 && cols[y] > 0) && (Mt[cols[x], cols[y]] += s[x] * s[y])
      end
    end
  end
  _, info = LAPACK.potrf!('U', A)
  info == 0 || error("Hessian not positive definite at the optimum (potrf info $info)")
  LAPACK.potri!('U', A)
  Hinv = similar(A)
  @inbounds for j in 1:k, i in 1:k
    Hinv[i, j] = i <= j ? A[i, j] : A[j, i]
  end
  covtype == :nonrobust && return Hinv, Hinv
  mul!(d.W, Mt, Hinv)
  V = similar(A)
  mul!(V, Hinv, d.W)
  return Hinv, V
end

end
