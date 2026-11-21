# Transliteration to Julia of parts of asdf.mata (asdf: Analytical Stochastic Dynamic Framework, David Roodman, 2020-22).
# So far: lnPDFFeller() and its helpers, from asdf.mata as of 20 Nov 2026 (which has that day's fixes to the lambda = 0 case, the
# large-argument series and mass points). The aim is the same arithmetic, branch for branch; simplifications come later.
#
# Mata conventions reproduced here
#   Missing. Mata returns missing (.) for ln of a non-positive real, for overflow and for division by zero; treats missing as larger
#   than any number in comparisons; and treats missing as contributing 0 to sums. Here missing is NaN, and the helpers below
#   (mln, mexp, mfix, mgt, mlt, qsum, ...) reproduce those rules. "ln 0" on input (lnx or lnlambda for x = 0 or lambda = 0) may be
#   passed as NaN or -Inf.
#   Quad-precision accumulation (quadcolsum, quadrunningsum) is approximated by compensated (Neumaier) summation.
#   a::b ranges are mrange(a, b).

module Asdf

using SpecialFunctions: loggamma, logabsgamma, gamma_inc, erfcinv
import SpecialFunctions
using LinearAlgebra: SymTridiagonal, eigen

export lnPDFFeller

const LN_SMALLESTDOUBLE_P1 = -0x1.61b2bdd7abcd2p9   # ln(smallestdouble()) + 1
const LN_MAXDOUBLE_M1      =  0x1.620b76e3a7b61p9   # ln(maxdouble()) - 1
const HALF_LN_4PI          =  0x1.43f89a3f0edd6p0   # ln(4 pi) / 2
const LN_SQRT_TAU          =  0x1.d67f1c864beb4p-1  # ln(sqrt(2 pi))
const LN_TAU               =  0x1.d67f1c864beb4p0   # ln(2 pi)
const LN_8                 =  0x1.0a2b23f3bab73p1   # ln 8
const PI_I                 =  complex(0.0, 0x1.921fb54442d18p1)  # pi i
const EXP_OVERFLOW         =  708.98956571282406

# ---------------------------------------------------------------------------------------------------- Mata semantics
ismiss(x::Real) = isnan(x)
ismiss(z::Complex) = isnan(real(z)) || isnan(imag(z))
mfix(x::Real) = isfinite(x) ? x : NaN                                # overflow, division by zero -> missing
mfix(z::Complex) = (isfinite(real(z)) && isfinite(imag(z))) ? z : complex(NaN, NaN)
mln(x::Real) = x > 0 ? log(x) : NaN                                  # real ln: missing for x <= 0
mlnC(x::Real) = x > 0 ? complex(log(x)) : x < 0 ? complex(log(-x), π) : complex(NaN, NaN)   # ln(C(x)); missing at 0
mlnC(z::Complex) = (ismiss(z) || iszero(z)) ? complex(NaN, NaN) : log(z)
mexp(x) = mfix(exp(x))
editmissing0(x::Real) = isnan(x) ? 0.0 : x                           # editmissing(x, 0)
mgt(a::Real, b::Real) = isnan(a) ? !isnan(b) : (!isnan(b) && a > b)  # a > b, missing largest
mlt(a::Real, b::Real) = mgt(b, a)
mlngamma(x::Real) = mfix(first(logabsgamma(x)))
mepsilon(x::Real) = abs(x) * eps(1.0)                                # Mata's epsilon(x)
digamma(x::Real) = mfix(SpecialFunctions.digamma(x))                 # missing at the poles, as in Mata
trigamma(x::Real) = mfix(SpecialFunctions.trigamma(x))

"a::b: from a toward b in steps of 1 (up or down), as a Float64 vector"
function mrange(a::Real, b::Real)
  n = floor(Int, abs(b - a)) + 1
  s = b >= a ? 1.0 : -1.0
  return [a + s * (k - 1) for k in 1:n]
end

"sum with missing contributing 0; compensated, in place of Mata's quad-precision accumulation"
function qsum(x::AbstractVector{<:Real})
  s = 0.0; c = 0.0
  @inbounds for v in x
    isnan(v) && continue
    t = s + v
    c += abs(s) >= abs(v) ? (s - t) + v : (v - t) + s
    s = t
  end
  return s + c
end
qsum(x::AbstractVector{<:Complex}) = complex(qsum([isnan(imag(v)) ? NaN : real(v) for v in x]), qsum([isnan(real(v)) ? NaN : imag(v) for v in x]))

"running sum; missing contributes 0 unless propagate, in which case every later element is missing"
function qrunningsum(x::AbstractVector{<:Real}, propagate::Bool=false)
  out = similar(x, Float64)
  s = 0.0; c = 0.0; dead = false
  @inbounds for (i, v) in enumerate(x)
    if isnan(v)
      propagate && (dead = true)
    else
      t = s + v
      c += abs(s) >= abs(v) ? (s - t) + v : (v - t) + s
      s = t
    end
    out[i] = dead ? NaN : s + c
  end
  return out
end

"asdfLogSumExp() for one column: log of the sum of exponentials, missing entries contributing 0. Empty -> 0 and one row -> itself, as in Mata."
function logsumexp(x::AbstractVector{T}) where {T<:Number}
  n = length(x)
  n == 0 && return zero(T)
  n == 1 && return x[1]
  lo = Inf; hi = -Inf
  @inbounds for v in x
    ismiss(v) && continue
    r = real(v)
    r < lo && (lo = r); r > hi && (hi = r)
  end
  lo == Inf && return T <: Complex ? complex(NaN, NaN) : NaN        # all missing
  minn = LN_SMALLESTDOUBLE_P1 - lo
  maxx = LN_MAXDOUBLE_M1 - log(n) - hi
  t = minn * (minn > 0) - maxx
  shift = t * (t < 0) + maxx  # shift just enough to prevent underflow in exp(), but if necessary even less to avoid overflow
  s = qsum([mexp(v + shift) for v in x])
  return (T <: Complex ? mlnC(s) : mln(s)) - shift
end

# ---------------------------------------------------------------------------------------------------- incomplete gamma
# Stand-ins for Mata's built-ins gammaptail(), dgammapdx(), dgammapdxdx(), dgammapda(), dgammapdada(), dgammapdadx(); P(a,x) is the
# regularized lower incomplete gamma function. The derivatives with respect to a come from differentiating the series
# P(a,x) = x^a e^-x sum_k x^k / Gamma(a+k+1) term by term.
gammaptail(a, x) = gamma_inc(a, x)[2]
dgammapdx(a, x) = exp((a - 1) * log(x) - x - loggamma(a))
dgammapdxdx(a, x) = dgammapdx(a, x) * ((a - 1) / x - 1)
dgammapdadx(a, x) = dgammapdx(a, x) * (log(x) - digamma(a))
# For x < a + 1 that series is summed directly. For larger x, where P is near 1 and the series cancels, the derivatives of
# Q = 1 - P are computed from Gamma(a,x) = e^-x int_0^inf (x+u)^(a-1) e^-u du and its derivatives with respect to a, by
# Gauss-Laguerre quadrature.
const _GL = Ref{Tuple{Vector{Float64},Vector{Float64}}}()
function _gausslaguerre(n=200)
  isassigned(_GL) && return _GL[]
  E = eigen(SymTridiagonal([2.0k - 1 for k in 1:n], [Float64(k) for k in 1:n-1]))  # Golub-Welsch
  _GL[] = (E.values, E.vectors[1, :] .^ 2)
  return _GL[]
end
function _dgammapda(a, x)
  lnx = log(x)
  if x < a + 1
    d1 = 0.0; d2 = 0.0; k = 0
    while true
      lt = a * lnx - x + k * lnx - loggamma(a + k + 1)
      w = lnx - SpecialFunctions.digamma(a + k + 1)
      term = exp(lt)
      d1 += term * w
      d2 += term * (w * w - SpecialFunctions.trigamma(a + k + 1))
      (k > x && lt < log(eps()) - 5 + log(max(abs(d1), abs(d2), floatmin()))) && break
      k += 1
    end
    return d1, d2
  end
  u, w = _gausslaguerre()
  g0 = 0.0; g1 = 0.0; g2 = 0.0   # e^x times Gamma(a,x) and its first and second derivatives with respect to a
  for (ui, wi) in zip(u, w)
    l = log(x + ui); f = wi * exp((a - 1) * l)
    g0 += f; g1 += f * l; g2 += f * l * l
  end
  psi = SpecialFunctions.digamma(a); psi1 = SpecialFunctions.trigamma(a)
  scale = exp(-x - loggamma(a))
  q1 = scale * (g1 - psi * g0)                                    # dQ/da
  q2 = scale * (g2 - 2 * psi * g1 + (psi * psi - psi1) * g0)      # d2Q/da2
  return -q1, -q2
end
dgammapda(a, x) = _dgammapda(a, x)[1]
dgammapdada(a, x) = _dgammapda(a, x)[2]

# ---------------------------------------------------------------------------------------------------- lnPDFFeller
_tovec(v::Real, N) = fill(Float64(v), N)
_tovec(v::AbstractVector, N) = length(v) == N ? Float64.(v) : length(v) == 1 ? fill(Float64(v[1]), N) : throw(DimensionMismatch())
_ln0(v) = v == -Inf ? NaN : v   # accept -Inf as ln 0

"""
    lnPDFFeller(nu, lnlambda, lnx; reflect=true, todo=0)

Log of f*(x; lambda, nu), the transition density of the Feller diffusion in standardized form, and with `todo` >= 1 its first and
with `todo` = 2 its second derivatives with respect to nu, ln lambda and ln x. lambda and x are passed in logs; NaN or -Inf means
ln 0. When x = 0 and there is a mass point there, returns the log of the mass. `reflect=false` for the absorbing diffusion.

Uses the ascending power series and the large-argument and large-order asymptotic series for the modified Bessel function of the
first kind (dlmf.nist.gov, eqs 10.25.2, 10.40.1, 10.41.1).

Returns a named tuple: lnf, and (as requested) dnu, dlnlambda, dlnx, d2nu2, d2nulnlambda, d2nulnx, d2lnlambda2, d2lnlambdalnx, d2lnx2.
Arguments may be scalars or vectors of a common length.
"""
function lnPDFFeller(_nu, lnlambda, lnx; reflect::Bool=true, todo::Integer=0)
  N = maximum(length, (_nu, lnlambda, lnx))
  _nuv = _tovec(_nu, N); lnlambdav = _ln0.(_tovec(lnlambda, N)); lnxv = _ln0.(_tovec(lnx, N))
  pnuv = reflect ? _nuv : -_nuv

  lnepsilon = log(mepsilon(1.0)); LaplaceEpsilon = abs(-sqrt(2) * erfcinv(2 * mepsilon(.1)))   # abs(invnormal(epsilon(.1)))

  expneginfty(v) = isnan(v) ? 0.0 : v >= EXP_OVERFLOW ? NaN : exp(v)   # asdfExpNegInfty(): missing is ln 0; overflow is missing
  lambdav = expneginfty.(lnlambdav)
  xv      = expneginfty.(lnxv)
  lnxlv = lnxv .+ lnlambdav; xl = xv .* lambdav

  c = ceil.(1.5 .- pnuv)  # index of first power series term with positive digamma(m+nu+1)^2-trigamma(m+nu+1) (and digamma(m+nu+1) and gamma(m+nu+1))
  mstar = -.5 .* pnuv .+ sqrt.(0.25 .* pnuv .* pnuv .+ xl)  # index of max power series term, anchor for expansion in both directions.
  t = floor.(mstar); mstarfrac = mstar .- t; mstar = t  # track fractional part of otherwise discrete mstar variable, for smoothing
  blockSize = ceil.(LaplaceEpsilon .* sqrt.(mstar .* .5))  # discretized too--but no smoothing for that yet!

  bigarg = mgt.(blockSize, 1e6)  # use large-argument asymptotic or ascending power series expansion?
  big = copy(bigarg)
  power = .!big  # use asymptotic or ascending power series expansion?
  bigord = bigarg .& mgt.(pnuv ./ xl, 1e6); anybigord = any(bigord)  # use large-order approximation?
  bigarg = bigarg .& .!bigord; anybigarg = any(bigarg)  # use large-argument asymptotic or ascending power series expansion?
  diffuse = power .& mgt.(mstar, 1e5)  # many small power series terms vs few large ones: in latter case, for precision, sequence outer multipliers lnJ, lnK into computing individual terms before summing
  # 0/1 versions for arithmetic: in Julia false * NaN is 0, whereas in Mata 0 * missing is missing
  bigargf = Float64.(bigarg); bigf = Float64.(big); powerf = Float64.(power); bigordf = Float64.(bigord); diffusef = Float64.(diffuse)

  # factors outside sum; for precision break into two components with different scales: J should have scale of sum
  lnJv = xv .+ lambdav; anybigarg && (lnJv = lnJv .- bigargf .* 2 .* sqrt.(xl))  # store lnJ negated to drop an operation from this line
  lnKv = (anybigarg | anybigord) ? bigf .* pnuv .* .5 .* (lnxv .- lnlambdav) .- bigargf .* (.25 .* lnxlv .+ HALF_LN_4PI) .+
                                   powerf .* pnuv .* (reflect ? lnxv : lnlambdav) :
                                   pnuv .* (reflect ? lnxv : lnlambdav)

  dnu = zeros(N); dlnx = zeros(N); dlnlambda = zeros(N)
  d2nu2 = zeros(N); d2lnx2 = zeros(N); d2nulnx = anybigord ? .5 .* bigordf : zeros(N)
  d2nulnlambda = zeros(N); d2lnlambda2 = zeros(N); d2lnlambdalnx = zeros(N)
  local dlnJlnlambda, dlnJlnx, d2lnJlnlambda2, d2lnJlnlambdalnx, d2lnJlnx2, pdlnKnu, pdlnKlnlambda, pdlnKlnx, d2lnKnulnlambda, d2lnKnulnx
  if todo > 0
    # dlnJdnu = 0
    tv = bigargf .* sqrt.(lambdav .* xv)
    dlnJlnlambda = anybigarg ? tv .- lambdav : -lambdav
    dlnJlnx      = anybigarg ? tv .-      xv : -     xv
    if todo > 1
      # d2lnJnu2 = d2lnJnulnlambda = d2lnJnulnx = 0
      tv = tv .* .5
      d2lnJlnlambda2   = anybigarg ? tv .- lambdav : -lambdav
      d2lnJlnlambdalnx = anybigarg ? tv            : zeros(N)
      d2lnJlnx2        = anybigarg ? tv .-      xv : -     xv
    end

    if anybigarg | anybigord
      pdlnKnu       = editmissing0.(bigargf .* (lnxv .- lnlambdav)) .* .5 .+ powerf .* (reflect ? lnxv : lnlambdav)  # editmissing(): 0 * missing = missing, and lnx or lnlambda is missing when x or lambda is 0
      tv = -pnuv .* .5 .- .25 .* bigargf
      pdlnKlnlambda = bigf .* tv; reflect || (pdlnKlnlambda = pdlnKlnlambda .+ powerf .* pnuv)
      pdlnKlnx      = bigf .* (tv .+ pnuv); reflect && (pdlnKlnx = pdlnKlnx .+ powerf .* pnuv)
      if todo > 1
        # d2lnKnu2 = 0
        tv = bigf .* .5
        d2lnKnulnlambda = powerf .* (1 - reflect) .- tv
        d2lnKnulnx      = powerf .*      reflect  .+ tv
        # d2lnKlnlambda2 = d2lnKlnlambdalnx = d2lnKlnx2 = 0
      end
    else
      pdlnKnu       = reflect ? lnxv     : lnlambdav
      pdlnKlnlambda = reflect ? zeros(N) : pnuv
      pdlnKlnx      = reflect ? pnuv     : zeros(N)
      if todo > 1
        # d2lnKnu2 = 0
        d2lnKnulnlambda = fill(1.0 - reflect, N)
        d2lnKnulnx      = fill(Float64(reflect), N)
        # d2lnKlnlambda2 = d2lnKlnlambdalnx = d2lnKlnx2 = 0
      end
    end
  end

  lnpowersum = zeros(N)

  for i in N:-1:1  # main loop over observations
    lnx = lnxv[i]; x = xv[i]; lnlambda = lnlambdav[i]; lambda = lambdav[i]; lnxl = lnxlv[i]; lnJ = lnJv[i]; lnK = lnKv[i]
    nu = pnuv[i]; _c = max(0.0, c[i])

    isnan(lnx) && continue  # (deal with x = 0/lnx = . after loop)

    xlambda = x * lambda
    if isnan(xlambda) || isnan(nu) || (!reflect && nu < 0)
      lnpowersum[i] = NaN
      continue
    end

    if isnan(lnlambda) && (reflect || nu == 0 || nu == -1)  # special case: central chi2, absorptive=reflective model for nu=0,-1
      lnpowersum[i] = nu * lnx - x - mlngamma(nu + 1)  # sole survivor from log sum, in lambda->0 limit, times K/J = x^nu e^-x
      lnKv[i] = 0.0  # K is now in lnpowersum; as stored it can be missing, because it can contain ln lambda
      if todo > 0
        dnu[i] = -digamma(nu + 1)  # and by default dlnx[i] = 0--because of lnlambda parameterization, can't really capture derivative wrt x, lambda when lnlambda=-infty
        todo > 1 && (d2nu2[i] = -trigamma(nu + 1))
      end
      continue
    end

    if bigord[i]  # large-order approximation, https://dlmf.nist.gov/10.41#i
      lnnu = mln(nu)
      tt = .5 * lnxl - lnnu
      lnpowersum[i] = nu + nu * tt - .5 * lnnu - LN_SQRT_TAU
      if todo > 0
        dnu[i]  = tt - .5 / nu
        dlnx[i] = nu * .5
        todo > 1 && (d2nu2[i] = .5 / (nu * nu) - 1 / nu)
        # d2nulnx[i] = .5; d2lnx2[i] = 0
      end
      continue
    end

    termSums = ComplexF64[]            # log terms of the sum; rows are prepended in Mata, appended here (the order does not matter)
    dTermSums = NTuple{2,ComplexF64}[]
    ddTermSums = NTuple{3,ComplexF64}[]
    termsComplex = false               # in Mata termSums is real unless the first terms or the large-argument series make it complex

    if bigarg[i]  # if we'd need to sum more than ~2 million terms, use large-argument asymptotic expansion dlmf.nist.gov/10.40#E1
      termsComplex = true
      lnBaseTermc = complex(lnK - lnJ)  # first summand is 1 (0 in logs)
      push!(termSums, lnBaseTermc)
      fournu2 = nu + nu; fournu2 = fournu2 * fournu2
      twomm1 = 1.0; tm = 1.0  # 2*m-1; first summand
      dtdnu = 0.0; dt2dnu2 = 0.0
      neghalfinvsqrtxl = -.5 / sqrt(xlambda)
      # since first summand (leaving aside J, K) is constant, logs of its derivatives are -infty
      Slnxl_s = lnxl * .5 + LN_8
      mm = 1.0
      while true
        tt = twomm1 * twomm1 - fournu2
        updatec = mlnC(tt / (mm + mm)) - Slnxl_s
        if tt != 0 && mgt(real(updatec), 0.0)  # asymptotic series diverged before converging--no good; give up! (tt = 0: the series terminates, as for half-integer nu)
          lnKv[i] = NaN  # force return of missing value
          break
        end
        lnBaseTermc = lnBaseTermc + updatec
        push!(termSums, lnBaseTermc)

        if todo > 0
          r = tt / (-8 * mm)
          todo > 1 && (dt2dnu2 = neghalfinvsqrtxl * (r * dt2dnu2 + ((nu + nu) * dtdnu + tm) / mm))
          dtdnu = neghalfinvsqrtxl * (r * dtdnu + nu / mm * tm)
          tm = tm * r * neghalfinvsqrtxl
          push!(dTermSums, (mlnC(dtdnu), lnBaseTermc + mlnC(mm * -.5)))
          if todo > 1
            t2 = mlnC(mm * -.5)
            push!(ddTermSums, (mlnC(dt2dnu2), mlnC(tm) + t2, lnBaseTermc + t2 + t2))
          end
        end
        (ismiss(lnBaseTermc) || real(lnBaseTermc) < lnepsilon) && break  # break if last update was small
        mm += 1; twomm1 += 2
      end

    else  # otherwise use ascending power series
      if _c > 0  # first few terms may pass negative arguments to gamma(m+nu+1); handle separately with code that is slower to allow for complex numbers in logs
        termsComplex = true
        lnBaseTermc = complex((_c - 1) * lnxl - mlngamma(_c + nu) - mlngamma(_c)); diffuse[i] || (lnBaseTermc = lnBaseTermc - lnJ + lnK)  # term c-1; control order of operations in hope of improving precision
        push!(termSums, lnBaseTermc)
        if todo > 0
          tt = -digamma(_c + nu)
          _dnu  = lnBaseTermc + mlnC(tt)  # logs of derivatives of base term, not log base term
          lnm_s = mln(_c - 1)
          _dlnx = lnBaseTermc + lnm_s
          push!(dTermSums, (_dnu, _dlnx))
          todo > 1 && push!(ddTermSums, (lnBaseTermc + mlnC(tt * tt - trigamma(_c + nu)), _dnu + lnm_s, _dlnx + lnm_s))
        end

        if _c > 1  # compute additional negative terms if more than 1. Same logic as below, but slower because done in complex instead of real, to accomodate logs of negative ratios
          m = mrange(_c - 1, 1); mnu = mrange(_c - 1 + nu, 1 + nu - .5)
          lnm = mln.(m)
          logRatios = lnm .+ mln.(mnu)
          cumLogRatios = qrunningsum(logRatios, true) .- mrange(1, _c - 1) .* lnxl
          push!(termSums, lnBaseTermc + logsumexp(cumLogRatios))
          if todo > 0
            tv = digamma.(mnu)
            _dnuv  = cumLogRatios .+ mlnC.(tv)
            lnm = _c == 2 ? [NaN] : vcat(lnm[2:end], NaN)
            _dlnxv = cumLogRatios .+ lnm
            push!(dTermSums, (lnBaseTermc + (PI_I + logsumexp(_dnuv)),   # logs of nu derivatives
                              lnBaseTermc + logsumexp(_dlnxv)))          # logs of x/lambda derivatives
            todo > 1 && push!(ddTermSums, (lnBaseTermc + logsumexp(cumLogRatios .+ mlnC.(tv .* tv .- trigamma.(mnu))),
                                           lnBaseTermc + (PI_I + logsumexp(_dnuv .+ lnm)),
                                           lnBaseTermc + logsumexp(_dlnxv .+ lnm)))
          end
        end
      end

      _mstar = max(_c, mstar[i])
      lnPeakTerm = _mstar < 1e5 ? _mstar * lnxl - (mlngamma(_mstar + nu + 1) + mlngamma(_mstar + 1)) :  # use Stirling's approx for large m* because terms mostly cancel out
                                  _mstar * (lnxl - (mln(_mstar + nu) + mln(_mstar))) - LN_TAU + nu - .5 * mln(_mstar) + (-(nu + .5) * mln(_mstar + nu)) + (_mstar + _mstar)
      diffuse[i] || (lnPeakTerm = lnPeakTerm - lnJ + lnK)
      push!(termSums, lnPeakTerm)

      if todo > 0
        tt = -digamma(_mstar + nu + 1)
        _dnu  = lnPeakTerm + mlnC(tt)  # logs of derivatives of peak term, not log peak term
        lnm_s = mln(_mstar)
        _dlnx = complex(lnPeakTerm + lnm_s)
        push!(dTermSums, (_dnu, mfix(_dlnx)))
        todo > 1 && push!(ddTermSums, (lnPeakTerm + mlnC(tt * tt - trigamma(_mstar + nu + 1)), _dnu + lnm_s, mfix(_dlnx + lnm_s)))
      end

      _blockSize = max(100.0, blockSize[i]); nB = Int(_blockSize)
      Slnxl = mrange(1, _blockSize) .* lnxl
      maxRe() = maximum(v -> ismiss(v) ? -Inf : real(v), termSums)   # colmax(Re(termSums)), which ignores missing

      if _mstar > _c
        m = mrange(_mstar, 1 + max(_c, _mstar - _blockSize))  # block of indexes for positive terms preceding peak
        lnBaseTerm = lnPeakTerm
        while true
          M = length(m)
          if m[M] < mepsilon(nu)
            mnu = fill(nu, M)
          else
            mnu = mrange(m[1] + nu, m[M] + nu - .5)  # faster than m:+nu
            length(mnu) > M && (mnu = mnu[1:M])
          end
          pSlnxl = M == nB ? Slnxl : @view Slnxl[1:M]
          lnm = mln.(m)
          logRatios = lnm .+ mln.(mnu)  # log of ratio of successive denominators in power series
          cumLogRatios = qrunningsum(logRatios) .- pSlnxl
          update = lnBaseTerm + logsumexp(cumLogRatios)
          push!(termSums, update)

          if todo > 0
            tv = digamma.(mnu)
            _dnuv  = cumLogRatios .+ mln.(tv)
            lnm = M == 1 ? [mln(m[1] - 1)] : vcat(lnm[2:end], mln(m[M] - 1))
            _dlnxv = cumLogRatios .+ lnm
            push!(dTermSums, (lnBaseTerm + PI_I + logsumexp(_dnuv),   # logs of nu derivatives of sum of terms
                              complex(lnBaseTerm + logsumexp(_dlnxv))))  # logs of x/lambda derivatives
            todo > 1 && push!(ddTermSums, (complex(lnBaseTerm + logsumexp(cumLogRatios .+ mln.(tv .* tv .- trigamma.(mnu)))),
                                           lnBaseTerm + PI_I + logsumexp(_dnuv .+ lnm),
                                           complex(lnBaseTerm + logsumexp(_dlnxv .+ lnm))))
          end

          (m[M] == _c + 1 || isnan(update) || M == 1) && break  # reached early, negative terms, or hit stopping condition and did last fractional term for smoothing

          m = mgt(lnepsilon, cumLogRatios[1] + (lnBaseTerm - maxRe()) + log(_blockSize)) ? [m[M] - 1] : mrange(m[M] - 1, max(m[M] - _blockSize, _c + 1))  # if hit stopping condition, do one last, fractionally weighted term

          lnBaseTerm = m[1] < 1e5 ? m[1] * lnxl - mlngamma(m[1] + nu + 1) - mlngamma(m[1] + 1) :  # use Stirling's approx for large m because terms mostly cancel out
                                    m[1] * (lnxl - (mln(m[1] + nu) + mln(m[1]))) - LN_TAU + nu - .5 * mln(m[1]) + (-(nu + .5) * mln(m[1] + nu)) + (m[1] + m[1])
          diffuse[i] || (lnBaseTerm = lnBaseTerm - lnJ + lnK)
          length(m) == 1 && (lnBaseTerm = lnBaseTerm + mln(1 - mstarfrac[i]))  # fractionally weighted, last singleton term block
        end
      end

      m = mrange(_mstar + 1, _mstar + _blockSize)  # block of indexes for terms following peak
      lnBaseTerm = lnPeakTerm
      while true
        M = length(m)
        if m[1] < mepsilon(nu)
          mnu = fill(nu, M)
        else
          mnu = mrange(m[1] + nu, m[M] + nu + .5)  # faster than m:+nu
          length(mnu) > M && (mnu = mnu[1:M])
        end
        pSlnxl = M == nB ? Slnxl : @view Slnxl[1:M]
        lnm = mln.(m)
        logRatios = lnm .+ mln.(mnu)  # log of ratio of successive denominators in power series
        cumLogRatios = pSlnxl .- qrunningsum(logRatios)
        update = lnBaseTerm + logsumexp(cumLogRatios)
        push!(termSums, update)

        if todo > 0
          if m[M] >= mepsilon(nu)
            mnu = mrange(m[1] + nu + 1, m[M] + nu + 1.5)
            length(mnu) > M && (mnu = mnu[1:M])
          end
          tv = digamma.(mnu)
          _dnuv  = cumLogRatios .+ mln.(tv)
          _dlnxv = cumLogRatios .+ lnm
          push!(dTermSums, (lnBaseTerm + PI_I + logsumexp(_dnuv),      # logs of nu derivatives
                            complex(lnBaseTerm + logsumexp(_dlnxv))))  # logs of x/lambda derivatives
          todo > 1 && push!(ddTermSums, (complex(lnBaseTerm + logsumexp(cumLogRatios .+ mln.(tv .* tv .- trigamma.(mnu)))),
                                         lnBaseTerm + PI_I + logsumexp(_dnuv .+ lnm),
                                         complex(lnBaseTerm + logsumexp(_dlnxv .+ lnm))))
        end

        (isnan(update) || M == 1) && break  # hit stopping condition and did last fractional term for smoothing

        m = mgt(lnepsilon, cumLogRatios[nB] + (lnBaseTerm - maxRe()) + log(_blockSize)) ? [m[1] + _blockSize] : mrange(m[1] + _blockSize, m[M] + _blockSize)  # if hit stopping condition, do one last, fractionally weighted term

        lnBaseTerm = m[1] < 1e5 ? (m[1] - 1) * lnxl - mlngamma(m[1] + nu) - mlngamma(m[1]) :  # use Stirling's approx for large m* because terms mostly cancel out
                                  (m[1] - 1) * (lnxl - (mln(m[1] - 1 + nu) + mln(m[1] - 1))) - LN_TAU + nu - .5 * mln(m[1] - 1) + (-(nu + .5) * mln(m[1] - 1 + nu)) + (m[1] + m[1] - 2)
        diffuse[i] || (lnBaseTerm = lnBaseTerm - lnJ + lnK)
        length(m) == 1 && (lnBaseTerm = lnBaseTerm + mln(mstarfrac[i]))  # fractionally weighted, last singleton term block
      end
    end  # end ascending power series

    lnpowersum[i] = termsComplex ? real(logsumexp(termSums)) : logsumexp(real.(termSums))
    tt = bigarg[i] ? 0.0 : lnpowersum[i]
    if todo > 0
      fixbig = bigarg[i] ? editmissing0 : identity  # in the large-argument series a missing log is the log of 0: the derivative of a term that is 0
      tc1 = fixbig(real(mexp(logsumexp(first.(dTermSums)) - tt)))  # log(deriv of log sum) = log(deriv of sum) - log sum
      tc2 = fixbig(real(mexp(logsumexp(last.(dTermSums)) - tt)))
      dnu[i] = tc1; dlnx[i] = tc2
      if todo > 1
        d2nu2[i]   = fixbig(real(mexp(logsumexp(getindex.(ddTermSums, 1)) - tt))) - tc1 * tc1
        d2nulnx[i] = fixbig(real(mexp(logsumexp(getindex.(ddTermSums, 2)) - tt))) - tc1 * tc2
        d2lnx2[i]  = fixbig(real(mexp(logsumexp(getindex.(ddTermSums, 3)) - tt))) - tc2 * tc2
      end
    end
  end

  if todo > 0
    dnu       = pdlnKnu       .+ dnu; reflect || (dnu = -dnu)  # adjust for initial negating of nu
    dlnlambda = pdlnKlnlambda .+ (dlnJlnlambda .+ dlnx)  # add dlnJ first for precision (hoping)
    dlnx      = pdlnKlnx      .+ (dlnJlnx      .+ dlnx)  # derivatives of sum are same w.r.t lnlambda and lnx
    if todo > 1
      d2nulnlambda  = d2lnKnulnlambda  .+ d2nulnx
      d2nulnx       = d2lnKnulnx       .+ d2nulnx
      d2lnlambda2   = d2lnJlnlambda2   .+ d2lnx2
      d2lnlambdalnx = d2lnJlnlambdalnx .+ d2lnx2
      d2lnx2        = d2lnJlnx2        .+ d2lnx2
      if !reflect
        d2nulnlambda = -d2nulnlambda; d2nulnx = -d2nulnx
      end
    end
  end

  lnJv = lnJv .* diffusef; lnKv = lnKv .* diffusef
  zeros_ = isnan.(lnxv)
  masspoints = zeros_ .& (_nuv .< 0) .& (!reflect .| (round.(_nuv) .== _nuv))
  stuck = masspoints .& isnan.(lnlambdav)  # special mass point: start and end at absorbing 0, p = 1, derivatives = 0
  zeros_ = zeros_ .& .!masspoints
  masspoints = masspoints .& .!stuck

  for i in findall(zeros_)  # x=0, but no mass point there
    lnKv[i] = NaN
    if todo > 0
      dnu[i] = dlnlambda[i] = NaN
      todo > 1 && (d2nulnx[i] = d2lnlambdalnx[i] = d2lnx2[i] = d2nu2[i] = d2nulnlambda[i] = d2lnlambda2[i] = NaN)
    end
  end

  for i in findall(masspoints)
    a = -_nuv[i]; lam = lambdav[i]
    p = gammaptail(a, lam)
    lnKv[i] = mln(p)  # p<.5? ln(p) : ln1m(gammap(-_nuv, lambdav))  would maximize precision...
    lnJv[i] = 0.0
    if todo > 0
      dpda = reflect ? NaN : dgammapda(a, lam); dpdx = dgammapdx(a, lam)
      _dnui  = reflect ? NaN : dpda / p   # in reflective (noncentral chi2) case, nu=-1 and p is discontinuous w.r.t. nu at x=0
      _dlnxi = -lam * dpdx / p
      dnu[i] = _dnui; dlnlambda[i] = _dlnxi
      if todo > 1
        d2nulnx[i] = d2lnlambdalnx[i] = d2lnx2[i] = 0.0  # derivatives w.r.t x not really defined at x=0 since it means leaving a mass point; but 0 will translate into 0 derivatives for parameters affecting x
        d2nu2[i]        = reflect ? NaN : _dnui * (     -dgammapdada(a, lam) / dpda - _dnui)
        d2nulnlambda[i] = reflect ? NaN : _dnui * (lam * dgammapdadx(a, lam) / dpda - _dlnxi)
        d2lnlambda2[i]  = _dlnxi * (1 + lam * dgammapdxdx(a, lam) / dpdx - _dlnxi)
      end
    end
  end

  for i in findall(stuck)
    lnKv[i] = lnJv[i] = lnpowersum[i] = 0.0  # p = 1, derivatives = 0
    if todo > 0
      dnu[i] = dlnlambda[i] = dlnx[i] = 0.0
      todo > 1 && (d2nulnx[i] = d2lnlambdalnx[i] = d2lnx2[i] = d2nu2[i] = d2nulnlambda[i] = d2lnlambda2[i] = 0.0)
    end
  end

  lnf = lnKv .+ (lnpowersum .- lnJv)
  todo == 0 && return (; lnf)
  todo == 1 && return (; lnf, dnu, dlnlambda, dlnx)
  return (; lnf, dnu, dlnlambda, dlnx, d2nu2, d2nulnlambda, d2nulnx, d2lnlambda2, d2lnlambdalnx, d2lnx2)
end

include("estimators.jl")
include("simulate.jl")

end # module
