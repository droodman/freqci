# Compare the Julia transliteration of asdf's estimators with reference values from the live asdf.mata and asdf.ado
# (written by test_estimators_reference.do). Run from this folder: julia --project=. test_estimators.jl
include(joinpath(@__DIR__, "Asdf.jl"))
using .Asdf
using Printf

num(s) = (s = strip(s); (s == "" || s == ".") ? NaN : parse(Float64, s))
readnum(fn) = permutedims(reduce(hcat, [num.(split(l, ",")) for l in readlines(fn)[2:end]]))
function reldif(a, b)
  (isnan(a) && isnan(b)) && return 0.0
  (isnan(a) || isnan(b)) && return Inf
  return abs(a - b) / max(1.0, abs(a), abs(b))
end

dir = joinpath(@__DIR__, "testdata")
lines = readlines(joinpath(dir, "links_43.csv"))[2:end]
L = [split(l, ",") for l in lines]
year0 = parse.(Float64, getindex.(L, 4)); year = parse.(Float64, getindex.(L, 5))
eci0 = parse.(Float64, getindex.(L, 6)); eci = parse.(Float64, getindex.(L, 7)); era = getindex.(L, 8) .== "1"
Y0 = exp.((eci0 .- 100) ./ 10); Y = exp.((eci .- 100) ./ 10)
d = EstData(year .- year0, Y0, Y)
dera = EstData((year .- year0)[era], Y0[era], Y[era])

# --------------------------------------------------------------------------------- observation-level values at given parameters
P = [(false, -4.9048, -.5449, -2.4478, -2.1316), (false, -5, -.4, -3, -1.6), (false, -6, 0, -2, -1), (false, -4, .5, -50, 4),
     (false, -7.43, .067, -209.4, -15.74), (false, -3, .2, 0, -3),
     (true, -5.2253, -1.6688, 2.5875, -1.5622), (true, -3, 0, 1, -3), (true, -3, 0, 5, 3), (true, -7.5, -.1, 80, -40),
     (true, -8.32, -.217, 513.6, -27.67), (true, -4, -.3, -.6, -2)]
Pg = [(-2.3, 1.57), (-1, .5)]
R = readnum(joinpath(dir, "estimators_reference_points.csv"))
N = length(d)

println("Observation-level log likelihood, scores and Hessian terms: largest relative difference from asdf.mata over the ", N, " transitions")
@printf("%-52s %9s %9s %9s   %s\n", "parameters", "lnf", "scores", "Hessian", "sum of lnf: Julia, Mata")
for (k, p) in enumerate(P)
  r = lnPDFbernoudiff(d, p[2:5]...; reflect=p[1], todo=2)
  ref = R[R[:, 1] .== k, 3:17]
  dl = maximum(reldif.(r.lnf, ref[:, 1]))
  dg = maximum(reldif.(r.g, ref[:, 2:5]))
  dh = maximum(maximum(reldif.(r.h[i, j], ref[:, 5+m])) for (m, (i, j)) in enumerate(Asdf.H_INDEX))
  @printf("%-52s %9.1e %9.1e %9.1e   %.10f %.10f\n", (p[1] ? "reflecting " : "absorbing  ") * string(p[2:5]), dl, dg, dh, sum(r.lnf), sum(ref[:, 1]))
end
for (k, p) in enumerate(Pg)
  r = lnPDFgbm(d, p...; todo=2)
  ref = R[R[:, 1] .== length(P)+k, 3:8]
  dh = maximum(maximum(reldif.(r.h[i, j], ref[:, 3+m])) for (m, (i, j)) in enumerate(((1, 1), (1, 2), (2, 2))))
  @printf("%-52s %9.1e %9.1e %9.1e   %.10f %.10f\n", "Brownian   " * string(p), maximum(reldif.(r.lnf, ref[:, 1])), maximum(reldif.(r.g, ref[:, 2:3])), dh, sum(r.lnf), sum(ref[:, 1]))
end
r = lnPDFbernoudiff(d, -5, -.4, 3, -1.6; reflect=false); println("absorbing with nu > 0: all missing = ", all(isnan, r.lnf))
r = lnPDFbernoudiff(d, -5, -.4, -3, -1.6; reflect=true); println("reflecting with nu < -1: all missing = ", all(isnan, r.lnf))

# --------------------------------------------------------------------------------- fits
F = readnum(joinpath(dir, "estimators_reference_fits.csv"))
vech(V) = [V[i, j] for j in axes(V, 2) for i in j:size(V, 1)]
fits = [("all links, absorbing", fitbernoudiff(d, [-5, -.4, -3, -1.6]; reflect=false)),
        ("reasoning era, reflecting", fitbernoudiff(dera, [-3, 0, 1, -3]; reflect=true)),
        ("all links, Brownian motion", fitgbm(d))]
println("\nFits: Julia (Newton, analytic derivatives) against Stata's ml with the live asdf")
for (k, (name, f)) in enumerate(fits)
  np = length(f.theta)
  bref = F[k, 5:4+np]; Vref = filter(!isnan, F[k, 9:18]); seref = sqrt.([Vref[1], Vref[np == 4 ? 5 : 3], (np == 4 ? [Vref[8], Vref[10]] : [])...])
  @printf("%s: converged %s in %d iterations\n", name, f.converged, f.iterations)
  @printf("  log likelihood  Julia %.8f  Stata %.8f  difference %.1e\n", f.ll, F[k, 3], f.ll - F[k, 3])
  @printf("  estimates       Julia %s\n                  Stata %s\n", join((@sprintf("%.7f", v) for v in f.theta), "  "), join((@sprintf("%.7f", v) for v in bref), "  "))
  se = sqrt.([f.V[i, i] for i in 1:np])
  @printf("  standard errors Julia %s\n                  Stata %s\n", join((@sprintf("%.7f", v) for v in se), "  "), join((@sprintf("%.7f", v) for v in seref), "  "))
  @printf("  largest relative difference: estimates %.1e, covariance matrix %.1e;  largest |gradient|: Julia %.1e, Stata %.1e\n",
          maximum(reldif.(f.theta, bref)), maximum(reldif.(vech(f.V), Vref)), maximum(abs, f.g), np == 4 ? maximum(abs, F[k, 19:22]) : NaN)
end
