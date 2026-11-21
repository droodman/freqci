# Transliteration of the estimation classes of asdf.mata: asdfEst (data), asdfEstbernoudiff (Bernoulli diffusion with parameters
# lna, b, nu, gamma) and asdfEstgbm (geometric Brownian motion with parameters lna, b). Included in module Asdf.
#
# Differences in form from the Mata:
#   Parameters are scalars: there are no covariates in the parameter equations.
#   Each observation is a transition and carries its own starting value, final value and time gap; nothing is taken from the row before.
#   Stata's ml maximizes the likelihood there; here mlfit() does, by Newton's method with the analytic gradient and Hessian.

using LinearAlgebra: Symmetric, cholesky, isposdef, eigen, Diagonal, dot

export EstData, lnPDFbernoudiff, lnPDFgbm, loglik, mlfit, fitbernoudiff, fitgbm

"asdfEst::setData(): transitions from Y0 to Y over time gaps tDelta. Y = 0 is allowed (a mass point in the absorbing model)."
struct EstData
  tDelta::Vector{Float64}
  tDelta2::Vector{Float64}
  lnY0::Vector{Float64}
  lnY::Vector{Float64}
  zeroind::Vector{Int}
end
function EstData(tDelta::AbstractVector, Y0::AbstractVector, Y::AbstractVector)
  length(tDelta) == length(Y0) == length(Y) || throw(DimensionMismatch())
  return EstData(Float64.(tDelta), Float64.(tDelta) .^ 2, mln.(Float64.(Y0)), mln.(Float64.(Y)), findall(iszero, Y))
end
Base.length(d::EstData) = length(d.tDelta)

const LN_MAXDOUBLE = 0x1.628b76e3a78f2p9   # ln(maxdouble())

"asdfEstbernoudiff::processParams(), for scalar parameters"
function processparams(d::EstData, lna, b, gamma)
  bt = b .* d.tDelta
  if b == 0
    lnC = -mln.(d.tDelta)
    bdivexpm1bt = zeros(length(d))
  else
    bdivexpm1bt = editmissing0.(mfix.(b ./ expm1.(bt)))
    lnC = mln.(bdivexpm1bt)
    for i in findall(>(LN_MAXDOUBLE), bt)  # for large bt, expm1(bt) overflows
      lnC[i] = mln(b) - bt[i]
    end
  end
  lnC = lnC .- lna
  lnX0 = d.lnY0 ./ gamma; lnX = d.lnY ./ gamma
  lnlambda = lnX0 .+ lnC .+ bt
  lnx      = lnX  .+ lnC
  return (; bt, lnC, bdivexpm1bt, lnX0, lnX, lnlambda, lnx)
end

const H_INDEX = ((1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 4))

"""
    lnPDFbernoudiff(d, lna, b, nu, gamma; reflect, todo=0)

asdfEstbernoudiff::lnPDF(): log likelihood of each transition under the Bernoulli diffusion Y = X^gamma, X a Feller diffusion, and
optionally its first and second derivatives with respect to lna, b, nu, gamma.
Returns (lnf, g, h): lnf is N-vector; g is N x 4 (todo >= 1); h is a 4 x 4 matrix of N-vectors, upper triangle filled (todo = 2).
"""
function lnPDFbernoudiff(d::EstData, lna::Real, b::Real, nu::Real, gamma::Real; reflect::Bool, todo::Integer=0)
  N = length(d)
  p = processparams(d, lna, b, gamma)
  (; bt, lnC, bdivexpm1bt, lnX0, lnX, lnlambda, lnx) = p
  tDelta = d.tDelta; tDelta2 = d.tDelta2; zeroind = d.zeroind

  if (reflect && nu < -1) || (!reflect && nu > 0)
    return (lnf=fill(NaN, N), g=fill(NaN, N, 4), h=nothing)
  end

  r = lnPDFFeller(nu, lnlambda, lnx; reflect, todo)
  lnJacobian = (lnC .- log(abs(gamma))) .- (1 - 1 / gamma) .* d.lnY  # adjust density for var transforms
  lnJacobian[zeroind] .= 0.0  # when x = 0, the probability, if non-missing, is a point mass; don't adjust with Jacobian
  lnf = r.lnf .+ lnJacobian
  todo == 0 && return (lnf=lnf, g=nothing, h=nothing)

  dlnfdnu = r.dnu; dlnfdlnlambda = r.dlnlambda; dlnfdlnx = r.dlnx
  if b == 0
    dlnCdb = tDelta .* (-.5)
    btdivexpm1bt = zeros(N)
  else
    btdivexpm1bt = editmissing0.(mfix.(bt ./ expm1.(-bt)))  # here, precision is excellent as b->0
    dlnCdb = (1 .+ btdivexpm1bt) ./ b   # here, not so much
    for i in findall(v -> abs(v) < 1e-14, bt)
      dlnCdb[i] = -.5 * tDelta[i]
    end
  end

  dlngdlna = dlnfdlnx .+ 1; dlngdlna[zeroind] .= 0.0
  dlngdlna = dlngdlna .+ dlnfdlnlambda
  dlnfdb = dlnfdlnlambda .* tDelta .+ dlnCdb .* dlngdlna
  dlnlambdadgamma = lnX0 ./ -gamma
  dlnxdgamma      = lnX  ./ -gamma
  dlngdgamma = dlnfdlnlambda .* dlnlambdadgamma .+ dlnfdlnx .* dlnxdgamma
  tmp1 = (1 .+ lnX) ./ -gamma  # derivative of log Jacobian of transform
  tmp1[zeroind] .= 0.0
  dlngdgamma = dlngdgamma .+ tmp1
  g = hcat(-dlngdlna, dlnfdb, dlnfdnu, dlngdgamma)
  todo == 1 && return (lnf=lnf, g=g, h=nothing)

  d2lnCdb2 = (tDelta .* btdivexpm1bt .* bdivexpm1bt .+ 1) ./ (-b * b)
  for i in findall(v -> abs(v) < .45e-3, bt)
    d2lnCdb2[i] = tDelta2[i] * -0x1.5555555555555p-4  # -t^2/12
  end
  gamma2 = gamma * gamma
  d2lnxdgamma2 = (lnX .+ lnX) ./ gamma2
  (; d2nu2, d2nulnlambda, d2nulnx, d2lnlambda2, d2lnlambdalnx, d2lnx2) = r

  h = Matrix{Vector{Float64}}(undef, 4, 4)
  tmp1 = d2lnlambda2 .+ d2lnlambdalnx; tmp2 = d2lnlambdalnx .+ d2lnx2
  h[1, 1] = tmp1 .+ tmp2
  h[1, 2] = -dlnCdb .* h[1, 1] .- tDelta .* tmp1
  h[1, 3] = -d2nulnlambda .- d2nulnx
  h[1, 4] = -dlnlambdadgamma .* tmp1 .- dlnxdgamma .* tmp2
  h[2, 2] = tDelta2 .* d2lnlambda2 .+ ((tDelta .+ tDelta) .* tmp1 .+ dlnCdb .* h[1, 1]) .* dlnCdb .+ d2lnCdb2 .* dlngdlna
  h[2, 3] = (dlnCdb .+ tDelta) .* d2nulnlambda .+ dlnCdb .* d2nulnx
  h[2, 4] = tDelta .* (dlnlambdadgamma .* d2lnlambda2 .+ dlnxdgamma .* d2lnlambdalnx) .- h[1, 4] .* dlnCdb
  h[3, 3] = d2nu2
  h[3, 4] = dlnlambdadgamma .* d2nulnlambda .+ dlnxdgamma .* d2nulnx
  tmp1 = 1 / gamma2 .+ d2lnxdgamma2; tmp1[zeroind] .= 0.0
  h[4, 4] = dlnlambdadgamma .* dlnlambdadgamma .* d2lnlambda2 .+
            (dlnlambdadgamma .+ dlnlambdadgamma) .* dlnxdgamma .* d2lnlambdalnx .+
            dlnxdgamma .* dlnxdgamma .* d2lnx2 .+
            dlnfdlnlambda .* (lnX0 .+ lnX0) ./ gamma2 .+ dlnfdlnx .* d2lnxdgamma2 .+ tmp1
  return (lnf=lnf, g=g, h=h)
end

"asdfEstgbm::lnPDF(): geometric Brownian motion, parameters lna and b. ln Y moves with drift b - a and variance 2a per unit of time."
function lnPDFgbm(d::EstData, lna::Real, b::Real; todo::Integer=0)
  a = exp(lna)
  tDelta = d.tDelta
  z = d.lnY .- (d.lnY0 .+ (b - a) .* tDelta)
  at = a .* tDelta
  sd = sqrt.(at .+ at)
  lnf = -.5 .* (z ./ sd) .^ 2 .- log.(sd) .- LN_SQRT_TAU .- d.lnY   # lnnormalden(z, sd) - lnY
  todo == 0 && return (lnf=lnf, g=nothing, h=nothing)
  g = hcat(.25 .* z .* z ./ at .- .5 .* (z .+ 1), z ./ (a + a))
  todo == 1 && return (lnf=lnf, g=g, h=nothing)
  h = Matrix{Vector{Float64}}(undef, 2, 2)
  h[1, 1] = -.5 .* (at .- z .+ .5 .* z .* z ./ at)
  h[1, 2] =  .5 .* (tDelta .+ z ./ a)
  h[2, 2] = -.5 .* tDelta ./ a
  return (lnf=lnf, g=g, h=h)
end

"Sum observation-level results into the log likelihood, its gradient and its Hessian (what ml does with an lf2 evaluator). Missing anywhere -> NaN."
function loglik(r)
  ll = any(isnan, r.lnf) ? NaN : qsum(r.lnf)
  r.g === nothing && return (ll=ll, g=nothing, H=nothing)
  k = size(r.g, 2)
  g = [sum(@view r.g[:, j]) for j in 1:k]
  r.h === nothing && return (ll=ll, g=g, H=nothing)
  H = zeros(k, k)
  for i in 1:k, j in i:k
    H[i, j] = H[j, i] = sum(r.h[i, j])
  end
  return (ll=ll, g=g, H=H)
end

"""
    mlfit(f, theta0; maxiter=300, tol=1e-6, ltol=1e-7, nrtol=1e-5)

Maximize a log likelihood by Newton's method. `f(theta, todo)` returns (ll, g, H) as loglik() does. Where the Hessian is not negative
definite, its eigenvalues are made negative; a step that lowers the log likelihood or makes it missing is halved. Convergence, as in
Stata's ml: the relative change in the parameters is below `tol` or in the log likelihood below `ltol`, and g'(-H)^-1 g is below `nrtol`
with the Hessian negative definite. Returns theta, ll, V = (-H)^-1, converged, iterations, and the gradient.
"""
function mlfit(f, theta0::AbstractVector; maxiter::Integer=300, tol=1e-6, ltol=1e-7, nrtol=1e-5)
  theta = Float64.(theta0)
  r = f(theta, 2)
  isnan(r.ll) && return (theta=theta, ll=NaN, V=fill(NaN, length(theta), length(theta)), converged=false, iterations=0, g=fill(NaN, length(theta)))
  ll, g, H = r.ll, r.g, r.H
  converged = false; it = 0
  for outer it in 1:maxiter
    negH = Symmetric(-H)
    concave = isposdef(negH)
    if concave
      dir = negH \ g
    else  # not concave: step along the eigenvectors, as if every curvature were negative
      E = eigen(negH)
      lam = max.(abs.(E.values), 1e-8 * maximum(abs, E.values))
      dir = E.vectors * (Diagonal(1 ./ lam) * (E.vectors' * g))
    end
    step = 1.0; thetan = theta; rn = (ll=NaN,)
    while step > 1e-12
      thetan = theta .+ step .* dir
      rn = f(thetan, 0)
      (!isnan(rn.ll) && rn.ll >= ll) && break
      step /= 2
    end
    (isnan(rn.ll) || rn.ll < ll) && break   # no step raises the log likelihood
    r = f(thetan, 2)
    dtheta = maximum(abs.(thetan .- theta) ./ (abs.(theta) .+ 1e-7))
    dll = abs(r.ll - ll) / (abs(ll) + 1e-7)
    theta, ll, g, H = thetan, r.ll, r.g, r.H
    negH = Symmetric(-H)
    if (dtheta <= tol || dll <= ltol) && isposdef(negH) && dot(g, negH \ g) <= nrtol
      converged = true
      break
    end
  end
  negH = Symmetric(-H)
  V = isposdef(negH) ? inv(negH) : fill(NaN, size(H))
  return (theta=theta, ll=ll, V=Matrix(V), converged=converged, iterations=it, g=g)
end

"Fit the Bernoulli diffusion to transitions `d` from starting values (lna, b, nu, gamma)"
fitbernoudiff(d::EstData, start; reflect::Bool, kwargs...) =
  mlfit((th, todo) -> loglik(lnPDFbernoudiff(d, th...; reflect, todo)), start; kwargs...)

"Fit geometric Brownian motion to transitions `d` from starting values (lna, b)"
fitgbm(d::EstData, start=[0.0, 0.0]; kwargs...) = mlfit((th, todo) -> loglik(lnPDFgbm(d, th...; todo)), start; kwargs...)
