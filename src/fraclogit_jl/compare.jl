# Check FracLogit.jl against fraclogit.py on Epoch's sample and time it.
# Run from freqci/, after export_testdata.py:
#   julia --project=src/fraclogit_jl src/fraclogit_jl/compare.jl
#   julia --threads=6 --project=src/fraclogit_jl src/fraclogit_jl/compare.jl
#
# Input: src/fraclogit_jl/testdata/data.csv (Epoch's sample: model, benchmark, raw, floor, ceiling), py_start.csv and py_est.csv
#        (fraclogit.py's starting values, estimates, HC0 and model-based standard errors)

using CSV, DataFrames, LinearAlgebra, Printf, Random
include(joinpath(@__DIR__, "FracLogit.jl"))
using .FracLogit

const TD = joinpath(@__DIR__, "testdata")
d = CSV.read(joinpath(TD, "data.csv"), DataFrame)
pystart = CSV.read(joinpath(TD, "py_start.csv"), DataFrame)
pyest = CSV.read(joinpath(TD, "py_est.csv"), DataFrame)
BLAS.set_num_threads(1)   # the k x k inverse in covariance() took 4.8 ms on 10 BLAS threads (the default here), 1.4 ms on one
println("Julia threads: ", Threads.nthreads(), "; BLAS threads: ", BLAS.get_num_threads())

mk(threaded) = FLModel(d.raw, d.model, d.benchmark, d.floor, d.ceiling; threaded)
m = mk(false)
@assert m.names == pystart.name == pyest.name
@printf("n %d, k %d\n", length(m.y), m.k)

reldiff(a, b) = maximum(abs.(a .- b) ./ max.(abs.(b), 1.0))
p0 = startvalues(m)
@printf("starting values: largest difference from Python %.1e\n", reldiff(p0, pystart.start))

# the Newton step from the Schur complement against a dense solve, near the optimum
r = fit(m)
copyto!(m.p, r.params .+ 1e-3 .* randn(MersenneTwister(1), m.k))
negll!(m); FracLogit.newtonstep!(m, 0.0)
Hinv, _ = FracLogit.covariance(m, :nonrobust)
@printf("Newton step: largest difference from the dense solve %.1e (largest step %.1e)\n", maximum(abs.(m.step .+ Hinv * m.grad)), maximum(abs, m.step))

@printf("fit: %d iterations, log likelihood %.10f, max |gradient| %.1e, converged %s\n", r.iterations, r.llf, r.maxgrad, r.converged)
@printf("estimates: largest difference from Python %.1e (relative to max(|estimate|, 1))\n", reldiff(r.params, pyest.est))
@printf("HC0 standard errors: largest relative difference %.1e\n", maximum(abs.(sqrt.(diag(r.V)) ./ pyest.se .- 1)))
@printf("model-based standard errors: largest relative difference %.1e\n", maximum(abs.(sqrt.(diag(r.Hinv)) ./ pyest.se_nonrobust .- 1)))
let ll = -negll!(begin copyto!(m.p, pyest.est); m end, false)
  @printf("log likelihood at Python's estimates %.10f, at Julia's %.10f\n", ll, r.llf)
end

# timings: best of many runs, after compilation
best(f, reps) = minimum(@elapsed(f()) for _ in 1:reps)
for threaded in (false, true)
  threaded && Threads.nthreads() == 1 && continue
  mm = mk(threaded)
  fit(mm); fit(mm; covtype=:nonrobust)
  copyto!(mm.p, r.params); negll!(mm); FracLogit.newtonstep!(mm, 0.0)
  label = threaded ? "threaded ($(Threads.nthreads()))" : "one thread"
  @printf("\n%s\n", label)
  @printf("  construct + start + fit + HC0 covariance: %.1f ms\n", 1e3 * best(() -> fit(mk(threaded)), 50))
  @printf("  start + fit, model-based covariance:     %.1f ms\n", 1e3 * best(() -> fit(mm; covtype=:nonrobust), 50))
  @printf("  of which covariance (k x k inverse):     %.2f ms\n", 1e3 * best(() -> FracLogit.covariance(mm, :nonrobust), 50))
  @printf("  one negll + gradient + Hessian pieces:   %.1f us, %d bytes allocated\n", 1e6 * best(() -> negll!(mm), 2000), @allocated negll!(mm))
  @printf("  one value only:                          %.1f us\n", 1e6 * best(() -> negll!(mm, false), 2000))
  @printf("  one Newton step (Schur complement):      %.1f us, %d bytes allocated\n", 1e6 * best(() -> FracLogit.newtonstep!(mm, 0.0), 2000), @allocated FracLogit.newtonstep!(mm, 0.0))
end
