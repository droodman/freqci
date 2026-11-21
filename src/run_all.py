"""Run every analysis in this project, in order: python src/run_all.py

Inputs are in data/ (Epoch's benchmark_data.zip unzipped in data/benchmark_data/, eci_benchmarks.csv,
benchmark_counts.csv and the Arena files); outputs go to output/<analysis>/ and figures to output/figures/.
"""
import subprocess
import sys
import time
from pathlib import Path

src = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "src"   # pasted: run from the project root

SCRIPTS = [
    # data
    "eci_data.py",               # rebuild Epoch's ECI data from the raw scores; check against eci_benchmarks.csv (prints only)
    "below_chance.py",           # test each score against pure guessing at its chance floor -> output/below_chance/
    # model-level estimates on Epoch's sample
    "My ECI.py",                 # fractional logit on chance-corrected scores, vs Epoch's published ECI -> output/fraclogit/, figures
    "My ECI betabinom.py",       # floored fractional logit and beta-binomial on raw scores -> output/betabinom/, figures
    "slope_vs_difficulty.py",    # benchmark slope against difficulty, unfloored and floored -> output/betabinom/, figure
    # version-level estimates on all available data
    "all_versions_fit.py",       # floored fractional logit, model versions as units, CR2 SEs -> output/all_versions/
    "frontier_compare.py",       # model- vs version-level frontier by month, difference SEs from the joint sandwich
    "o1_break.py",               # jump and slope change in the frontier at o1-preview (12 Sep 2024): one-stage fit with robust score tests; two-stage OLS for comparison
    "floor_violators_check.py",  # multi-start check that dropping floor violators leaves one optimum (prints only; ~15 min)
    # two-dimensional models
    "mirt2.py",                  # 2-D compensatory floored model -> output/mirt2/
    "mirt2_re.py",               # 2-D model, second dimension a random effect -> output/mirt2/
    "mirt2_cv.py",               # cross-validation of 2-D against 1-D (prints only)
    # Arena ratings as extra benchmarks
    "arena_text.py",             # match the Arena text leaderboard to ECI models (downloads) -> data/arena_text.csv
    "arena_fit.py",              # floored fit with Arena ratings as unbounded benchmarks -> output/arena/, figures
    # stability and simulations
    "backtest_normalizations.py",               # ECI at monthly cutoffs under different scale conventions -> output/backtest/, figures
    "elo_sim.py",                # Monte Carlo: ELO-type scores added to the floored fit -> output/elo/
                                 #   Question: with one shared error SD for all ELO-type benchmarks, even when the true
                                 #   SDs differ, does the fit recover their parameters without biasing the ECIs of the
                                 #   models they cover? And how much do ELO-type scores sharpen and move those ECIs?
    "elo_compare.py",            # Monte Carlo: estimators compared, with and without ELO-type scores -> output/elo/
                                 #   Question: which estimator of the floored model is most accurate: unweighted
                                 #   fractional logit, two-stage (residual-weighted) fractional logit, binomial-weighted
                                 #   fractional logit, or beta-binomial? Tested when scores are beta-binomial, when
                                 #   they have the same mean and variance but are not, and when models have
                                 #   benchmark-family effects (i.e. does the beta-binomial's efficiency survive
                                 #   misspecification, and is the two-stage weighting worth it?)
]

for script in SCRIPTS:
    print(f"\n=== {script}", flush=True)
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(src / script)], cwd=src.parent, check=True)
    print(f"=== {script}: {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
