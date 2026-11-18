"""Proof of concept: the two-stage floored fractional logit with Arena scores added as unbounded
benchmarks, compared with the same estimator on the bounded benchmarks alone.

Arena benchmarks: the text leaderboard (style-controlled, overall; data/arena_text.csv from
arena_text.py) and WebDev Arena (Epoch's data/webdev_arena_external.csv, already keyed to Epoch
model versions). Ratings are Bradley-Terry, so they enter in logits, ln(10)/400 per point, under
the normal linear model E[y] = eta that HetFracLogit applies to unbounded rows.

Two stages. The first is the unweighted fit to all scores, with omega, the SD of the unbounded
scores, fixed at 1. The second refits with each benchmark weighted by the ratio of the variance its
quasi-likelihood assumes to the variance of its first-stage residuals, sum v (1-h) / sum e^2, where
v is p(1-p) for bounded scores and 1 for Arena scores, and the leverages h correct for the share of
the variance the fit absorbs. Second-stage SEs are robust HC2 (each score's contribution to the
middle of the sandwich divided by 1 - h): the weights match the assumed variance to the residuals
benchmark by benchmark, not score by score, so the inverse Hessian is not safe, and most
Arena-covered models have one or two Arena scores with high leverage, which HC0 would understate.
Fits use fraclogit.FracLogit.

omega is fixed rather than estimated: most models have only one or two Arena scores, so their free
abilities absorb the Arena residuals, and an estimate of omega collapses toward zero (10 Arena points
here). The leverage correction makes the same adjustment benchmark by benchmark.
"""

import time
import warnings
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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

import eci_data
from scipy.stats import norm

from arena_text import effort, model_metadata
from fraclogit import FracLogit

outdir = here / "output" / "arena"   # tables and arrays this script writes
outdir.mkdir(parents=True, exist_ok=True)

LOGIT = np.log(10) / 400                      # logits per Arena point
FIXED = {"Claude 3.5 Sonnet": 1.0, "GPT-5": 2.0}
TO_ECI = 20.0                                 # ECI points per unit of theta, given the two fixed models


def webdev_scores(eci_models):
    """One WebDev Arena score per ECI model: the highest-effort version, ties to more votes."""
    w = pd.read_csv(here / "data" / "webdev_arena_external.csv")
    w["model"] = w["Model version"].map(model_metadata().set_index("model_version")["model_group"])
    w = w[w["model"].isin(eci_models)].copy()
    suffix = w["Model version"].str.rsplit("_", n=1).str[1].fillna("")
    w["effort"] = np.where(suffix.str.fullmatch(r"\d+K"), 3, suffix.map(effort))   # _32K: explicit thinking budget
    w = w.sort_values(["effort", "Votes"], ascending=False).drop_duplicates("model")
    return w[["model", "Arena Score"]].rename(columns={"Arena Score": "rating"})


def fit(d, start=None, weights=None, cov_type="HC0"):
    model = FracLogit(d["y"], d["model"], d["benchmark"], floor=d["floor"], ceiling=d["ceiling"],
                      unbounded=d["unbounded"].values, weights=weights, omega=1.0,   # omega fixed: the weights carry the Arena variance
                      anchors=FIXED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(start=start, cov_type=cov_type)
    print(f"  {res.nit} iterations, {res.seconds:.2f} s, max |score| {res.max_grad:.1e}")
    return res


def benchmark_weights(d, res):
    """Assumed over actual first-stage residual variance, by benchmark, sum v(1-h) / sum e^2, with
    v = p(1-p) for bounded scores and 1 for unbounded: the leverages h correct for the share of the
    variance the fit absorbs."""
    m, p = res.model, res.params.values
    g = pd.DataFrame({"benchmark": d["benchmark"].values, "e2": (d["y"].values - m.mean(p)) ** 2,
                      "v": m.variance(p) * (1 - m.leverage(p))}).groupby("benchmark")
    return g["v"].sum() / g["e2"].sum()


def eci_table(res):
    theta = res.theta()
    se = res.bse.rename(lambda s: s.removeprefix("model_")).reindex(theta.index).fillna(0.0)   # anchors: 0
    return 130 + TO_ECI * (theta - 1), TO_ECI * se


if __name__ == "__main__":
    df = eci_data.load()   # raw scores from benchmark_data.zip, cells as in eci_benchmarks.csv
    df["y"] = df["raw"]
    bounded = df[["model", "benchmark", "y", "floor", "ceiling"]].assign(unbounded=False)
    eci_models = set(df["model"])

    arena = pd.concat([pd.read_csv(here / "data" / "arena_text.csv")[["model", "rating"]].assign(benchmark="Arena text"),
                       webdev_scores(eci_models).assign(benchmark="Arena WebDev")], ignore_index=True)
    # centred on each benchmark's mean rating: the same model (the shift goes into benchmark_b), but
    # with eta near 0 the gradients in benchmark_b and lnsigma_b, 1/sigma and -eta, are not near-collinear
    centred = arena["rating"] - arena.groupby("benchmark")["rating"].transform("mean")
    arena = arena.assign(y=centred * LOGIT, floor=0.0, ceiling=1.0, unbounded=True).drop(columns="rating")
    both = pd.concat([bounded, arena], ignore_index=True)
    print(arena.groupby("benchmark").size().rename("models").to_string())

    # ------------------------------------------------------------------ bounded benchmarks only
    t0 = time.perf_counter()
    print("bounded only, stage 1")
    b1 = fit(bounded)
    w = benchmark_weights(bounded, b1)
    print("bounded only, stage 2")
    b2 = fit(bounded, b1.params, bounded["benchmark"].map(w).values, cov_type="HC2")

    # ------------------------------------------------------------------ with Arena
    # starting values for the Arena parameters from regressions of their scores on the bounded-only
    # abilities: y = (theta + d)/sigma  =>  slope 1/sigma, intercept d/sigma
    theta1 = b1.theta()
    start = b1.params.copy()
    for b, g in arena.groupby("benchmark"):
        slope, intercept = np.polyfit(g["model"].map(theta1), g["y"], 1)
        start[f"benchmark_{b}"], start[f"lnsigma_benchmark_{b}"] = intercept / slope, -np.log(slope)
    print("with Arena, stage 1")
    a1 = fit(both, start)
    wa = benchmark_weights(both, a1)
    print("with Arena, stage 2")
    a2 = fit(both, a1.params, both["benchmark"].map(wa).values, cov_type="HC2")
    print(f"fits took {time.perf_counter() - t0:.0f} s")

    # ------------------------------------------------------------------ results
    eci_b, se_b = eci_table(b2)
    eci_a, se_a = eci_table(a2)
    p2 = a2.params
    eta2 = a2.model.eta(p2.values)[0]
    print()
    for b in arena["benchmark"].unique():
        rows = (both["benchmark"] == b).values
        sd, slope2 = 1 / np.sqrt(wa[b]), np.exp(-p2[f"lnsigma_benchmark_{b}"])
        print(f"{b}: {rows.sum()} models; residual SD from the weight {sd / LOGIT:.0f} Arena points = {sd / slope2 * TO_ECI:.1f} ECI points; "
              f"slope {slope2 / LOGIT / TO_ECI:.1f} Arena points per ECI point; stage-2 residual SD {np.sqrt(((both['y'].values - eta2)[rows] ** 2).mean()) / LOGIT:.0f} points")
    bw = wa.drop(arena["benchmark"].unique())
    print(f"bounded weights: median {bw.median():.0f}, range {bw.min():.0f}-{bw.max():.0f} "
          f"(bounded-only fit: median {w.median():.0f}, range {w.min():.0f}-{w.max():.0f})")
    covered = pd.Series(eci_a.index.isin(arena["model"]), index=eci_a.index)
    d = (eci_a - eci_b).reindex(eci_a.index)
    r = (se_a / se_b).replace([np.inf, -np.inf], np.nan)
    for label, mask in (("covered by an Arena benchmark", covered), ("not covered", ~covered)):
        print(f"ECI with Arena minus without, models {label} ({mask.sum()}): mean {d[mask].mean():+.2f}, sd {d[mask].std():.2f}, "
              f"max |diff| {d[mask].abs().max():.2f}; SE ratio median {r[mask].median():.2f}")
    print("largest changes:", ", ".join(f"{m} {v:+.1f}" for m, v in d.reindex(d.abs().sort_values().index[-8:]).items()))

    tbl = pd.DataFrame({"eci_bounded": eci_b, "se_bounded": se_b, "eci_arena": eci_a, "se_arena": se_a, "covered": covered})
    tbl.index.name = "model"
    tbl.to_csv(outdir / "model_tbl_arena.csv")

    # ------------------------------------------------------------------ figures, as in "My ECI betabinom.py"
    BLUE, KELLY_GREEN, GRAY = "#2a78d6", "#4cbb17", "#c8c7c1"
    plt.rcParams["font.family"] = "LM Roman 10"
    z = norm.ppf(0.95)

    def square_scatter(x, y, xerr, yerr, xlabel, ylabel, fname):
        """90% intervals as in "My ECI.py": the x estimate's in green, the y estimate's in blue."""
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        ax.plot([0, 180], [0, 180], color=GRAY, lw=1, zorder=0)
        ax.errorbar(x, y, xerr=xerr, fmt="none", ecolor=KELLY_GREEN, elinewidth=1, label=f"{xlabel} 90% CI")
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=BLUE, elinewidth=1, label=f"{ylabel} 90% CI")
        ax.scatter(x, y, s=8, color=KELLY_GREEN, zorder=3)
        ax.set_xlabel(f"ECI, {xlabel}"); ax.set_ylabel(f"ECI, {ylabel}"); ax.set_aspect("equal")
        ax.set_xlim(0, 180); ax.set_ylim(0, 180)
        ax.grid(color=GRAY, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
        (here / "output" / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(here / "output" / "figures" / f"{fname}.png", dpi=150, bbox_inches="tight")

    square_scatter(tbl["eci_bounded"], tbl["eci_arena"], z * tbl["se_bounded"], z * tbl["se_arena"],
                   "two-stage floored fractional logit", "same, with Arena text and WebDev", "floored2s_arena_vs_bounded")
    public = pd.read_csv(here / "data" / "eci_scores.csv").set_index("Model")[["eci", "eci_ci_low", "eci_ci_high"]].reindex(tbl.index)
    square_scatter(public["eci"], tbl["eci_arena"], np.vstack([public["eci"] - public["eci_ci_low"], public["eci_ci_high"] - public["eci"]]),
                   z * tbl["se_arena"], "public", "two-stage floored fractional logit with Arena", "floored2s_arena_vs_public")
    plt.show()
