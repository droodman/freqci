"""
Historical simulation of how stable ECI scores are under different scale conventions.

The IRT-style model in "My ECI.py" identifies capabilities and difficulties only up to an
affine transform. A convention pins location and scale. This script refits the model on the
data as it stood at each of a series of monthly cutoffs (cells whose model AND benchmark had
been released by the cutoff) and applies several conventions to each fit, post hoc:

    current     theta(Claude 3.5 Sonnet) = 130, theta(GPT-5) = 150
    ref-models  mean and SD of theta over a frozen reference set of models (released through
                GPT-5, with at least MIN_COVER benchmarks in the full data) fixed at constants
    ref-benchs  the same, with the difficulties of a frozen reference set of benchmarks

The constants for the reference-set conventions are chosen so that they agree with the current
convention on the final (full-data) fit, so all three scales are in the same units and movement
is comparable in ECI points. Because the fit's own normalization is arbitrary, one fit per
cutoff serves every convention, and the delta method gives each convention's standard errors
from the same V.

Outputs (under the project root):
    output/backtest/eci_backtest.csv  ECI of every model at every cutoff under every convention
    output/figures/backtest_paths.png  each model's ECI against refit date, one panel per convention
    output/figures/backtest_drift.png  distribution across settled models of movement per refit
    output/figures/backtest_anchors.png  what one convention's fixed points do under the others
"""

import importlib.util
import time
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

outdir = here / "output" / "backtest"   # tables and arrays this script writes
outdir.mkdir(parents=True, exist_ok=True)

# reuse the estimator from "My ECI.py" without running its __main__ block
_spec = importlib.util.spec_from_file_location("myeci", src / "My ECI.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
HetFracLogit = _mod.HetFracLogit

LOWER, UPPER = "Claude 3.5 Sonnet", "GPT-5"
FIXED = {f"model_{LOWER}": 1.0, f"model_{UPPER}": 2.0}  # the fit's normalization, as in My ECI.py
REF_DATE = "2025-08-07"  # GPT-5's release: the reference sets are frozen at this date
MIN_COVER = 10           # membership rule: at least this many cells in the full data. Fewer, well-measured
                         # members make a sharper reference than more that include noisy ones: 10 cut the
                         # median SE by about 15% relative to 5 or none, with no change in drift
CUTOFFS = pd.date_range("2025-09-01", "2026-10-01", freq="MS")  # first cutoff at which both anchors exist
MIN_BENCH_MODELS = 2     # drop a benchmark from a cutoff's data if fewer models than this ran it
FLOORED = True           # fit the raw score with each benchmark's chance floor and ceiling in the mean
                         # (the fixed-guessing 3PL of "My ECI betabinom.py"), not the plain fractional
                         # logit on chance-corrected scores of "My ECI.py"


# ------------------------------------------------------------------ data and fitting
def load():
    df = eci_data.load()   # raw scores from benchmark_data.zip, cells as in eci_benchmarks.csv
    df["date"] = pd.to_datetime(df["date"])
    df["benchmark_release_date"] = pd.to_datetime(df["benchmark_release_date"])
    return df


def as_of(df, T):
    """The cells available at cutoff T, trimmed so every parameter is estimable: a benchmark
    needs several models and some variation in scores; a model needs a score off the floor
    and the ceiling somewhere (all 0s or all 1s sends its capability to +-infinity).
    Dropping one can orphan the other, so iterate."""
    sub = df[(df["date"] <= T) & (df["benchmark_release_date"] <= T)]
    while True:
        n = len(sub)
        by_b = sub.groupby("benchmark")["performance"]
        ok_b = (by_b.size() >= MIN_BENCH_MODELS) & (by_b.std() > 1e-6)
        sub = sub[sub["benchmark"].map(ok_b)]
        by_m = sub.groupby("model")["performance"]
        ok_m = (by_m.max() > 0) & (by_m.min() < 1)
        sub = sub[sub["model"].map(ok_m)]
        if len(sub) == n:
            return sub


def fit(sub, fixed=FIXED):
    """One fit, as in My ECI.py. Returns all coefficients (fixed ones included, at their fixed
    values with zero variance) and the robust covariance matrix on the same index."""
    X = pd.get_dummies(sub[["model", "benchmark"]], columns=["model", "benchmark"], dtype=float)
    Z = pd.get_dummies(sub["benchmark"], prefix="benchmark", dtype=float)
    offset = sum(value * X.pop(name) for name, value in fixed.items())
    res = HetFracLogit(sub["performance"], X, Z, offset=offset).fit(disp=False)
    if FLOORED:  # the plain fit supplies starting values, as in My ECI betabinom.py
        res = HetFracLogit(sub["raw"], X, Z, offset=offset, floor=sub["floor"], ceiling=sub["ceiling"]
                           ).fit(start_params=res.params, disp=False)
    names = res.model.exog_names
    params = pd.concat([pd.Series(res.params, index=names), pd.Series(fixed)])
    V = pd.DataFrame(np.asarray(res.cov_params()), index=names, columns=names)
    V = V.reindex(index=params.index, columns=params.index, fill_value=0.0)
    gmax = np.abs(res.model.score(res.params)).max()
    return params, V, gmax


# ------------------------------------------------------------------ conventions
# Each convention maps the coefficient vector to ECI for every model, ECI_m = c1 + c2 * (theta_m - a) / b,
# and supplies the gradient of that map for the delta method. `theta` holds model coefficients
# indexed by model name; `diff` holds benchmark difficulties (minus the benchmark coefficients).

class Convention:
    def __init__(self, name, c1, c2):
        self.name, self.c1, self.c2 = name, c1, c2

    def location_scale(self, theta, diff):
        raise NotImplementedError

    def eci(self, theta, diff):
        a, b = self.location_scale(theta, diff)
        return self.c1 + self.c2 * (theta - a) / b

    def gradient(self, theta, diff):
        """d ECI_m / d coef_j as a DataFrame (models x coefficients), analytic."""
        raise NotImplementedError

    def se(self, theta, diff, V):
        G = self.gradient(theta, diff).reindex(columns=V.index, fill_value=0.0)
        return pd.Series(np.sqrt(np.einsum("ij,jk,ik->i", G.values, V.values, G.values)), index=G.index)


class TwoPoints(Convention):
    """theta(lower) = c1, theta(upper) = c1 + c2: the current rule."""

    def __init__(self, name, lower, upper, c1=130.0, c2=20.0):
        super().__init__(name, c1, c2)
        self.lower, self.upper = lower, upper

    def location_scale(self, theta, diff):
        return theta[self.lower], theta[self.upper] - theta[self.lower]

    def gradient(self, theta, diff):
        a, b = self.location_scale(theta, diff)
        t = (theta - a) / b
        G = pd.DataFrame(0.0, index=theta.index, columns="model_" + theta.index)
        np.fill_diagonal(G.values, self.c2 / b)
        G[f"model_{self.lower}"] += self.c2 * (t - 1) / b
        G[f"model_{self.upper}"] += -self.c2 * t / b
        return G


class ReferenceSet(Convention):
    """mean over a frozen set = c1, population SD over it = c2. `kind` is "model" (set of
    models, statistics of theta) or "benchmark" (set of benchmarks, statistics of difficulty)."""

    def __init__(self, name, kind, members, c1=None, c2=None):
        super().__init__(name, c1, c2)
        self.kind, self.members = kind, list(members)

    def _values(self, theta, diff):
        v = theta if self.kind == "model" else diff
        return v[v.index.intersection(self.members)]

    def location_scale(self, theta, diff):
        r = self._values(theta, diff)
        return r.mean(), r.std(ddof=0)

    def calibrate(self, theta, diff, other):
        """Choose c1, c2 so this convention coincides with convention `other` on this fit: the
        reference set's mean and SD, put on the other's scale, become the constants."""
        r = self._values(theta, diff)
        a, b = other.location_scale(theta, diff)
        on_other_scale = other.c1 + other.c2 * (r - a) / b
        self.c1, self.c2 = on_other_scale.mean(), on_other_scale.std(ddof=0)
        return self

    def gradient(self, theta, diff):
        r = self._values(theta, diff)
        a, b, K = r.mean(), r.std(ddof=0), len(r)
        t = (theta - a) / b
        G = pd.DataFrame(0.0, index=theta.index, columns="model_" + theta.index)
        np.fill_diagonal(G.values, self.c2 / b)
        # d a / d r_j = 1/K,  d b / d r_j = (r_j - a) / (K b)
        da = np.full(K, 1.0 / K)
        db = (r.values - a) / (K * b)
        # d ECI_m / d r_j = -c2/b * da_j - c2 * t_m / b * db_j
        dref = -self.c2 / b * da[None, :] - (self.c2 * t.values / b)[:, None] * db[None, :]
        if self.kind == "model":
            cols = "model_" + r.index
            G[cols] = G[cols].values + dref
        else:  # difficulty = -coefficient
            G = pd.concat([G, pd.DataFrame(-dref, index=theta.index, columns="benchmark_" + r.index)], axis=1)
        return G


class TwoMeans(Convention):
    """mean over set A = c1, mean over set B = c1 + c2: location and scale from two averages,
    no SD. Each set is ("model", members) or ("benchmark", members), averaging theta or
    difficulty respectively."""

    def __init__(self, name, set_a, set_b, c1=None, c2=None):
        super().__init__(name, c1, c2)
        self.sets = (set_a, set_b)

    def _values(self, theta, diff, which):
        kind, members = self.sets[which]
        v = theta if kind == "model" else diff
        return v[v.index.intersection(list(members))]

    def location_scale(self, theta, diff):
        a = self._values(theta, diff, 0).mean()
        return a, self._values(theta, diff, 1).mean() - a

    def calibrate(self, theta, diff, other):
        a, b = other.location_scale(theta, diff)
        on_other = lambda r: (other.c1 + other.c2 * (r - a) / b).mean()
        self.c1 = on_other(self._values(theta, diff, 0))
        self.c2 = on_other(self._values(theta, diff, 1)) - self.c1
        return self

    def gradient(self, theta, diff):
        a, b = self.location_scale(theta, diff)
        t = (theta - a) / b
        G = pd.DataFrame(0.0, index=theta.index, columns="model_" + theta.index)
        np.fill_diagonal(G.values, self.c2 / b)
        for which, (kind, _) in enumerate(self.sets):
            r = self._values(theta, diff, which)
            K = len(r)
            # d a / d r_j = 1/K on set A, 0 on set B;  d b / d r_j = -1/K on A, 1/K on B
            da, db = (1.0 / K, -1.0 / K) if which == 0 else (0.0, 1.0 / K)
            dref = np.repeat((-self.c2 / b * da - self.c2 * t.values / b * db)[:, None], K, axis=1)
            sign, prefix = (1.0, "model_") if kind == "model" else (-1.0, "benchmark_")  # difficulty = -coefficient
            G = G.add(pd.DataFrame(sign * dref, index=theta.index, columns=prefix + r.index), fill_value=0.0)
        return G


def split(params):
    theta = params[params.index.str.startswith("model_")]
    theta.index = theta.index.str.replace("model_", "", regex=False)
    diff = -params[params.index.str.startswith("benchmark_")]
    diff.index = diff.index.str.replace("benchmark_", "", regex=False)
    return theta, diff


# ------------------------------------------------------------------ run
if __name__ == "__main__":
    df = load()
    first_m = df.groupby("model")["date"].first()
    first_b = df.groupby("benchmark")["benchmark_release_date"].first()
    # membership is decided from the data available at the reference date, so the backtest uses
    # no information from after it (coverage is counted by benchmark release date, as in as_of)
    at_ref = as_of(df, pd.Timestamp(REF_DATE))
    cover_m = at_ref.groupby("model").size()
    cover_b = at_ref.groupby("benchmark").size()
    ref_models = cover_m[(cover_m >= MIN_COVER) & (first_m.reindex(cover_m.index) <= REF_DATE)].index
    ref_benchs = cover_b[(cover_b >= MIN_COVER) & (first_b.reindex(cover_b.index) <= REF_DATE)].index
    print(f"reference sets frozen at {REF_DATE}: {len(ref_models)} models, {len(ref_benchs)} benchmarks")

    fits = {}
    cells = {}
    for T in CUTOFFS:
        sub = as_of(df, T)
        t0 = time.perf_counter()
        params, V, gmax = fit(sub)
        fits[T] = (params, V)
        cells[T] = sub.groupby("model")["benchmark"].agg(frozenset)  # each model's benchmarks at this cutoff
        print(f"{T.date()}: {len(sub):5d} cells {sub['model'].nunique():4d} models {sub['benchmark'].nunique():3d} benchmarks"
              f"  fit {time.perf_counter() - t0:5.1f}s  max|score| {gmax:.1e}")

    # the reference models split into an earlier- and a later-released half, for a scale set by two means
    median_date = first_m[ref_models].median()
    early_models = [m for m in ref_models if first_m[m] <= median_date]
    late_models = [m for m in ref_models if first_m[m] > median_date]
    conventions = [TwoPoints("current: Sonnet 3.5 = 130, GPT-5 = 150", LOWER, UPPER),
                   ReferenceSet("reference models: mean and SD", "model", ref_models),
                   ReferenceSet("reference benchmarks: mean and SD", "benchmark", ref_benchs),
                   TwoMeans("means of reference models and benchmarks", ("model", ref_models), ("benchmark", ref_benchs)),
                   TwoMeans("means of early and late reference models", ("model", early_models), ("model", late_models))]
    print(f"early/late split of reference models at {median_date.date()}: {len(early_models)}/{len(late_models)}")
    # put the reference-set conventions in the current convention's units, on the final fit
    theta_f, diff_f = split(fits[CUTOFFS[-1]][0])
    for c in conventions[1:]:
        c.calibrate(theta_f, diff_f, conventions[0])
        print(f"{c.name}: c1 = {c.c1:.2f}, c2 = {c.c2:.2f}")

    rows = []
    for T, (params, V) in fits.items():
        theta, diff = split(params)
        for c in conventions:
            e = c.eci(theta, diff)
            rows.append(pd.DataFrame({"cutoff": T, "convention": c.name, "model": e.index, "eci": e.values}))
    long = pd.concat(rows, ignore_index=True)
    long["release"] = long["model"].map(first_m)
    long.to_csv(outdir / "eci_backtest.csv", index=False)
    wide = long.pivot_table(index="model", columns=["convention", "cutoff"], values="eci")

    # ------------------------------------------------------------------ movement between refits
    # A model is "settled" over a step if its own cells did not change: its movement then comes
    # from other models' data and from the convention, not from new results of its own.
    steps = list(zip(CUTOFFS[:-1], CUTOFFS[1:]))
    settled = pd.DataFrame({T1: (cells[T0].reindex(wide.index) == cells[T1].reindex(wide.index)) & cells[T0].reindex(wide.index).notna()
                            for T0, T1 in steps})

    summary = []
    for c in conventions:
        w = wide[c.name]
        d = w.diff(axis=1).iloc[:, 1:]
        d_settled = d.where(settled[d.columns].values)
        per_model = d_settled.abs().mean(axis=1)  # mean |change| per refit, settled steps only
        summary.append({
            "convention": c.name,
            "settled model-steps": int(settled.values.sum()),
            "median |change|": per_model.median(),
            "mean |change|": per_model.mean(),
            "90th pct |change|": per_model.quantile(0.9),
            "RMS change": np.sqrt(np.nanmean(d_settled.values ** 2)),
            "max |change|": np.nanmax(np.abs(d_settled.values)),
        })
    summary = pd.DataFrame(summary).set_index("convention")
    pd.set_option("display.width", 200)
    print("\nMovement of a settled model's ECI between successive monthly refits (ECI points):")
    print(summary.round(2))

    # delta-method standard errors on the final fit, so the conventions' CI widths can be compared
    params_f, V_f = fits[CUTOFFS[-1]]
    se = pd.DataFrame({c.name: c.se(theta_f, diff_f, V_f) for c in conventions})
    print("\nStandard error of ECI on the final fit, across models:")
    print(se.describe().loc[["mean", "25%", "50%", "75%", "max"]].round(2))

    # the fixed points of one convention, as seen by the others
    anchors = {}
    for T, (params, V) in fits.items():
        theta, diff = split(params)
        row = {}
        for c in conventions[1:]:
            e = c.eci(theta, diff)
            row[(c.name, LOWER)], row[(c.name, UPPER)] = e[LOWER], e[UPPER]
        e = conventions[0].eci(theta, diff)
        r = e[e.index.intersection(ref_models)]
        row[("current", "ref-models mean")], row[("current", "ref-models SD")] = r.mean(), r.std(ddof=0)
        anchors[T] = row
    anchors = pd.DataFrame(anchors).T
    print("\nOne convention's fixed points under the others, by cutoff:")
    print(anchors.round(2))

    # ------------------------------------------------------------------ figures
    BLUE, KELLY_GREEN, GRAY, INK = "#2a78d6", "#4cbb17", "#c8c7c1", "#333333"
    figdir = here / "output" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRAY, "grid.linewidth": 0.5, "legend.frameon": False,
                         "font.family": "LM Roman 10"})

    # each model's path across refits, one panel per convention: the current rule, the early/late
    # two-means convention, and the reference-models mean/SD convention on the top row; the
    # models-and-benchmarks two-means and reference-benchmarks mean/SD conventions on the bottom row,
    # with the bottom-left cell left blank. Reference-set models in blue, other models in green.
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharey=True, constrained_layout=True)
    panels = [axes[0, 0], axes[0, 2], axes[1, 2], axes[1, 1], axes[0, 1]]   # in the order of conventions
    axes[1, 0].axis("off")
    axes[1, 1].tick_params(labelleft=True)  # sharey hides these because the panel to the left is blank
    for ax, c in zip(panels, conventions):
        w = wide[c.name]
        for m, row in w.iterrows():
            ax.plot(row.index, row.values, color=BLUE if m in ref_models else KELLY_GREEN, lw=0.8, alpha=0.5)
        ax.set_title(c.name, color=INK, fontsize=11)
        ax.tick_params(axis="x", rotation=45)
    axes[0, 0].set_ylabel("ECI")
    axes[1, 1].set_ylabel("ECI")
    axes[0, 0].plot([], [], color=BLUE, label="reference-set models")
    axes[0, 0].plot([], [], color=KELLY_GREEN, label="other models")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("ECI of every model as the data set grows, by convention", color=INK)
    fig.savefig(figdir / "backtest_paths.png", dpi=150, bbox_inches="tight")

    # movement per refit for settled models: one strip per convention
    fig, ax = plt.subplots(figsize=(7, 3.5))
    rng = np.random.default_rng(0)
    for i, c in enumerate(conventions):
        w = wide[c.name]
        d = w.diff(axis=1).iloc[:, 1:].where(settled[w.columns[1:]].values)
        per_model = d.abs().mean(axis=1).dropna()
        ax.scatter(per_model, i + rng.uniform(-0.2, 0.2, len(per_model)), s=10, color=BLUE, alpha=0.4, lw=0)
        ax.plot([per_model.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
    ax.set_yticks(range(len(conventions)))
    ax.set_yticklabels([c.name for c in conventions])
    ax.set_xlabel("mean |change in ECI| per monthly refit, settled models (bar = median)")
    ax.grid(axis="y", visible=False)
    fig.savefig(figdir / "backtest_drift.png", dpi=150, bbox_inches="tight")

    # the current anchors under the reference-set conventions, and vice versa
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for c, color in zip(conventions[1:], (BLUE, KELLY_GREEN)):
        for anchor, ls in ((LOWER, "-"), (UPPER, "--")):
            axes[0].plot(anchors.index, anchors[(c.name, anchor)], color=color, ls=ls, lw=2, label=f"{anchor} under {c.name}")
    axes[0].set_title("Current anchors, scored by the reference-set conventions", color=INK, fontsize=10)
    axes[0].set_ylabel("ECI")
    axes[0].legend(fontsize=8)
    axes[1].plot(anchors.index, anchors[("current", "ref-models mean")], color=BLUE, lw=2)
    axes[1].set_title("Mean ECI of reference models, current convention", color=INK, fontsize=10)
    axes[2].plot(anchors.index, anchors[("current", "ref-models SD")], color=BLUE, lw=2)
    axes[2].set_title("SD of ECI of reference models, current convention", color=INK, fontsize=10)
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
    fig.savefig(figdir / "backtest_anchors.png", dpi=150, bbox_inches="tight")
    plt.show()
