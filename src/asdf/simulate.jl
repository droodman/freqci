# Transliteration of the path simulator of asdf.mata: asdfSim::sim(), asdfSimbernoudiff and asdfSim::Yq(). Included in module Asdf.
# Only what the frontier-ECI application uses: paths from one starting value at fixed parameters (no parameter draws).

using Random: AbstractRNG, default_rng

export simbernoudiff, pathquantiles

"""
    simbernoudiff(theta; reflect, Y0, T, Tsamp, Tres, M, t0=0, rng)

Simulate M paths of the Bernoulli diffusion Y = X^gamma from Y0 over a time span T, by Euler steps on the Feller diffusion
dX = (bX + a(1 + nu)) dt + sqrt(2aX) dW. `theta` = (lna, b, nu, gamma). There are Tsamp * Tres steps and the paths are kept at
Tsamp + 1 evenly spaced times (only at the end if Tsamp = 1). A path that goes negative is reflected (reflect) or absorbed at 0.
Returns (t, Y); Y is (Tsamp + 1) x M. A path absorbed at X = 0 has Y = Inf if gamma < 0: it has taken off.

As in asdfSim::sim(), when Tres > 1 each kept value is taken one step before its nominal time.
"""
function simbernoudiff(theta; reflect::Bool, Y0::Real, T::Real, Tsamp::Integer, Tres::Integer, M::Integer, t0::Real=0.0, rng::AbstractRNG=default_rng())
  lna, b, nu, gamma = theta
  n = Tres * Tsamp
  dt = T / n
  a = exp(lna)
  _c = dt * (1 + nu) * a  # c = (1+nu)*a
  _a = sqrt(dt * (a + a))
  _b = 1 + dt * b
  Xi = fill(Float64(Y0)^(1 / gamma), M)

  nrows = Tsamp + (Tsamp > 1)
  X = repeat(Xi', nrows)  # start each path at starting point, unless only final values requested
  j = 1 + (Tsamp > 1)
  s = Tres - 1
  for _ in 1:n
    @inbounds for m in 1:M
      x = Xi[m]
      x = _b * x + ((reflect || x != 0) ? _c : 0.0) + sqrt(x) * _a * randn(rng)
      x < 0 && (x = reflect ? -x : 0.0)  # reflect (sort of) or absorb boundary crossers
      Xi[m] = x
    end
    s -= 1
    if s <= 0
      X[j, :] .= Xi; j += 1
      s += Tres
    end
  end
  t = Tsamp > 1 ? collect(range(t0, t0 + T, length=Tsamp + 1)) : [t0 + T]
  return (t=t, Y=X .^ gamma)
end

"asdfSim::Yq(): evenly spaced quantiles of the paths at each kept time, e.g. Nq = 20 gives the 5th, 10th, ..., 95th percentiles (columns). Inf sorts last."
function pathquantiles(Y::AbstractMatrix, Nq::Integer)
  M = size(Y, 2)
  idx = [round(Int, k / Nq * M) for k in 1:Nq-1]
  Q = Matrix{Float64}(undef, size(Y, 1), Nq - 1)
  for i in axes(Y, 1)
    Q[i, :] .= sort(@view Y[i, :])[idx]
  end
  return Q
end
