"""Do scores improbably far below their chance floor cause the multiple optima of the floored fit?

Version-level data as in all_versions_fit.py (estimable sample). A score is an improbable floor violator
if eci_data.floor_violation() flags it: a pure guesser would score that low with probability below alpha
(binomial tail at the floor, N = the benchmark's question count, runs treated as fully correlated).
Violating scores are dropped (not their versions), then estimable() is reapplied.

For each sample the floored fractional logit is refitted (trust-exact) from the default start and from
N_STARTS starts perturbed by N(0, SD) on every theta and difficulty. Reported: the spread of the
log-likelihoods reached, how many distinct optima, and the largest parameter gap between the best fit
and each other one, with the parameters behind it. Prints only; writes no files.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Where this code is. Run as a script: __file__. Run interactively (e.g. Shift+Enter in VS Code): the Interactive
# Window sets __vsc_ipynb_file__; the Python terminal sets neither, so src/ is looked for in the working directory,
# in its src/, or in src/ one folder down (e.g. freqci/src from the folder above the project).
_this = globals().get("__file__") or globals().get("__vsc_ipynb_file__")
_cwd = Path.cwd()
src = Path(_this).resolve().parent if _this else next(
    (p for p in [_cwd, _cwd / "src", *sorted(_cwd.glob("*/src"))] if (p / "eci_data.py").exists()), None)
if src is None:
    raise FileNotFoundError(f"cannot find this project's src/ from {_cwd}; change to the project folder first")
here = src.parent   # project root: data/ and output/
if str(src) not in sys.path:
    sys.path.insert(0, str(src))   # so the local modules (eci_data, fraclogit, ...) import however this is run

import all_versions_fit as F
import eci_data
from fraclogit import FracLogit, estimable

N_STARTS, SD, SEED = 12, 0.5, 20261117
ANCHORS = {"claude-3-5-sonnet-20240620": 1.0, "gpt-5-2025-08-07_high": 2.0}


def multistart(v, label):
    m = FracLogit(v["raw"], v["model_version"], v["benchmark"], v["floor"], v["ceiling"], anchors=ANCHORS)
    p0 = pd.Series(m.start(), index=m.names)
    rng = np.random.default_rng(SEED)
    fits = [m.fit(cov_type="nonrobust")]
    for _ in range(N_STARTS):
        p = p0.copy()
        mask = ~p.index.str.startswith("lnsigma")
        p[mask] += rng.normal(0, SD, mask.sum())
        try:
            fits.append(m.fit(start=p, cov_type="nonrobust"))
        except np.linalg.LinAlgError as e:
            print(f"   a start ended where the Hessian is singular: {str(e)[:90]}")
    llf = np.array([f.llf for f in fits])
    best = fits[int(llf.argmax())]
    gaps = [(f.params - best.params).abs() for f in fits]
    distinct = len(np.unique(np.round(llf, 3)))
    print(f"{label}: {len(v)} scores, {v['model_version'].nunique()} versions; {len(fits)} fits, "
          f"all converged: {all(f.converged for f in fits)}")
    print(f"   log-likelihoods reached: {distinct} distinct, best {llf.max():.3f}, worst {llf.min():.3f}; "
          f"default start {'reached' if np.isclose(llf[0], llf.max(), atol=1e-3) else 'missed'} the best")
    worst_gap = max(gaps, key=lambda g: g.max())
    print(f"   largest parameter gap from the best fit: {worst_gap.max():.2e}; parameters behind it: "
          f"{', '.join(worst_gap.nlargest(4).index)}")
    return best


if __name__ == "__main__":
    v = F.version_data()
    v = v[estimable(v["raw"], v["model_version"], v["benchmark"], v["floor"], v["ceiling"])].reset_index(drop=True)
    multistart(v, "(a) all scores")
    for alpha in (0.01, 0.05):
        bad = eci_data.floor_violation(v["raw"], v["benchmark"], v["floor"], alpha)
        w = v[~bad].reset_index(drop=True)
        w = w[estimable(w["raw"], w["model_version"], w["benchmark"], w["floor"], w["ceiling"])].reset_index(drop=True)
        print(f"\nviolators at p < {alpha}: {bad.sum()} scores: "
              + "; ".join(f"{r.model_version} on {r.benchmark} ({r.raw:.3f} vs {r.floor:.3f})" for r in v[bad].itertuples()))
        multistart(w, f"({'b' if alpha == 0.01 else 'c'}) without them")
