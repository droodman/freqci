# Compare the Julia transliteration of lnPDFFeller() with reference values from asdf.mata (written by test_lnpdffeller_reference.do).
# Run from this folder: julia --project=. test_lnpdffeller.jl
include(joinpath(@__DIR__, "Asdf.jl"))
using .Asdf
using Printf

num(s) = (s = strip(s); (s == "" || s == ".") ? NaN : parse(Float64, s))
function readcsv(fn)
  lines = readlines(fn)
  names = Symbol.(split(lines[1], ","))
  rows = [num.(split(l, ",")) for l in lines[2:end]]
  return names, permutedims(reduce(hcat, rows))
end

# agreement: both missing, or relative difference (absolute near 0)
function reldif(a, b)
  (isnan(a) && isnan(b)) && return 0.0
  (isnan(a) || isnan(b)) && return Inf
  return abs(a - b) / max(1.0, abs(a), abs(b))
end

dir = joinpath(@__DIR__, "testdata")
_, G = readcsv(joinpath(dir, "lnpdffeller_grid.csv"))
names, R = readcsv(joinpath(dir, "lnpdffeller_reference.csv"))
fields = (:lnf, :dnu, :dlnlambda, :dlnx, :d2nu2, :d2nulnlambda, :d2nulnx, :d2lnlambda2, :d2lnlambdalnx, :d2lnx2)

D = fill(NaN, size(G, 1), 11)   # relative differences
J = fill(NaN, size(G, 1), 11)   # Julia values
for i in axes(G, 1)
  reflect = G[i, 2] == 1; nu = G[i, 3]; lnl = G[i, 4]; lnx = G[i, 5]
  r2 = lnPDFFeller(nu, [lnl, lnl], [lnx, lnx]; reflect, todo=2)
  r0 = lnPDFFeller(nu, [lnl, lnl], [lnx, lnx]; reflect, todo=0)
  for (j, f) in enumerate(fields)
    J[i, j] = getfield(r2, f)[1]
  end
  J[i, 11] = r0.lnf[1]
  D[i, :] = reldif.(J[i, :], R[i, 2:12])
end

kind(i) = isnan(G[i, 5]) ? (isnan(G[i, 4]) ? "x=0, lambda=0" : "x=0") : isnan(G[i, 4]) ? "lambda=0" :
          G[i, 4] >= 26 ? "large argument" : G[i, 4] >= 14 ? "diffuse" : "power series"
kinds = [kind(i) for i in axes(G, 1)]
cols = ["lnf", "dnu", "dlnlambda", "dlnx", "d2nu2", "d2nulnl", "d2nulnx", "d2lnl2", "d2lnllnx", "d2lnx2", "lnf(todo=0)"]

println("Largest relative difference from asdf.mata, by branch and output (Inf: one is missing and the other is not)")
@printf("%-16s %5s", "", "N"); foreach(c -> @printf(" %11s", c), cols); println()
for refl in (1, 0), k in ("power series", "diffuse", "large argument", "lambda=0", "x=0", "x=0, lambda=0")
  idx = findall(i -> G[i, 2] == refl && kinds[i] == k, axes(G, 1))
  isempty(idx) && continue
  @printf("%-16s %5d", (refl == 1 ? "refl " : "abs  ") * k, length(idx))
  foreach(j -> @printf(" %11.1e", maximum(D[idx, j])), 1:11); println()
end

println("\nWorst points (relative difference > 1e-8 in any output):")
bad = findall(i -> maximum(D[i, :]) > 1e-8, axes(G, 1))
for i in bad[1:min(end, 40)]
  j = argmax(D[i, :])
  @printf("id %4d reflect %d nu %8.2f lnlambda %7.2f lnx %7.2f [%s]: %s Julia %.10g Mata %.10g\n", i, G[i, 2], G[i, 3], G[i, 4], G[i, 5], kinds[i], cols[j], J[i, j], R[i, j+1])
end
println(length(bad), " of ", size(G, 1), " points differ by more than 1e-8")

# one call on a vector mixing branches, per boundary type
_, V = readcsv(joinpath(dir, "lnpdffeller_reference_vector.csv"))
println("\nVector calls mixing branches: largest relative difference by observation")
calls = [(true, 2.59, [26, 3.5, 14, 0, 7, 3.5], [26.25, 4, 14, -.75, 7.5, NaN]), (false, -2.31, [26, 3.5, 14, 0, 7, 3.5], [26.25, 4, 14, -.75, 7.5, NaN]),
         (true, .5, [NaN, 26, 3.5], [.5, 26.25, 4]), (false, 0., [NaN, 26, 3.5], [.5, 26.25, 4])]   # the last two: lambda = 0 next to a large argument
let row = 0
  for (reflect, nu, lnl, lnx) in calls
    r2 = lnPDFFeller(nu, lnl, lnx; reflect, todo=2); r0 = lnPDFFeller(nu, lnl, lnx; reflect, todo=0)
    for o in eachindex(lnl)
      row += 1
      jl = [[getfield(r2, f)[o] for f in fields]; r0.lnf[o]]
      d = reldif.(jl, V[row, 2:12])
      @printf("reflect %d nu %5.2f obs %d (lnlambda %5.1f, lnx %5.2f): max %.1e (%s)\n", reflect, nu, o, lnl[o], lnx[o], maximum(d), cols[argmax(d)])
    end
  end
end
