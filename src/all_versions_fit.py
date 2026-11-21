"""Floored fractional logit on every available raw score, with model versions as the units.

Data: eci_data.load_all() (every version, every date, on Epoch's 58 ECI benchmarks), with duplicate
reports of the same version on the same benchmark averaged. No sample restriction is applied; the
markers from load_all() are carried along only to describe the results.

Model: fraclogit.FracLogit on the raw score with each benchmark's chance floor and ceiling in the mean
(fixed-guessing 3PL), one ability per version, a difficulty and a log-scale per benchmark. Scale fixed
by two anchor versions at 1 and 2 (ECI 130 and 150), the version of each anchor model with the most scores.

Sample: scores improbably far below their chance floor are dropped first (eci_data.floor_violation, p < 0.01
against pure guessing; DROP_FLOOR_VIOLATORS): they reflect processes the floored model does not contain, and
with them the quasi-likelihood has more than one local maximum (floor_violators_check.py). Then
fraclogit.estimable() drops versions with one score (fitted exactly, no information about anything
else) or no finite ability (every score at or below floor, or at or above ceiling), then benchmarks left
with fewer than three versions. On the current data that is 180 versions, all with one score, and
SuperGLUE. Those versions get no estimate.

Standard errors are cluster-robust by model x benchmark (COV_TYPE, CR2 by default): sibling versions of a
model share errors on the same benchmark (Pearson residual correlation about 0.4, against about 0 for
different models or different benchmarks). Not by model: each version's ability lies within its model's
cluster, and clustering at that level drops its own sampling noise. In the Epoch-sample fit every cluster
is one score, so CR2 there is HC2.

Reports convergence diagnostics and agreement with the model-level fit on Epoch's sample. Writes
output/all_versions/all_versions_eci.csv (ECI, SE, release date and score count of every version) and
output/figures/all_versions_eci_vs_releasedate.png and model_level_eci_vs_releasedate.png (the model-level fit on Epoch's
sample; frontier models orange, at version level the highest-effort version of each, see top_effort).
Also all_versions_frontier_eci_ci.png and model_level_frontier_eci_ci.png: the frontier models alone, with 90% CIs.
"""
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
from fraclogit import FracLogit, estimable

outdir = here / "output" / "all_versions"   # tables and arrays this script writes
outdir.mkdir(parents=True, exist_ok=True)
TO_ECI = 20.0
COV_TYPE = "CR2"                  # or "CR0"; clusters are model x benchmark
DROP_FLOOR_VIOLATORS = True       # drop scores with eci_data.floor_violation (p < eci_data.FLOOR_ALPHA)
ANCHOR_MODELS = {"Claude 3.5 Sonnet": 1.0, "GPT-5": 2.0}


def version_data():
    a = eci_data.load_all()
    g = a.groupby(["model_version", "benchmark"], sort=True)
    v = g.agg(model=("model", "first"), raw=("raw", "mean"), reports=("raw", "size"), floor=("floor", "first"),
              ceiling=("ceiling", "first"), date=("date", "first"), pre2023=("pre2023", "first"),
              superseded=("superseded", "first"), fails_inclusion=("fails_inclusion", "first"),
              in_eci=("in_eci", "any"), frontier=("frontier", "first")).reset_index()
    return v


def version_anchors(v):
    """The version of each anchor model with the most scores."""
    n_scores = v.groupby("model_version").size()
    return {n_scores[v.loc[v["model"] == m, "model_version"].unique()].idxmax(): val for m, val in ANCHOR_MODELS.items()}


# _unknown: taken to be the maximum effort, run by the provider and reported without naming the setting
LEVELS = {"none": 0, "minimal": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 5, "promax": 6, "unknown": 7}


def effort_rank(version):
    """Reasoning effort read from the suffix of a version name: a named level (none ... promax) ranks above any
    thinking-token budget (_1K ... _128K, ranked by size); _unknown ranks highest; no suffix gives NaN."""
    suffix = version.rsplit("_", 1)[-1].lower() if "_" in version else ""
    if suffix in LEVELS:
        return 10 + LEVELS[suffix]
    if suffix.endswith("k") and suffix[:-1].isdigit():
        return int(suffix[:-1]) / 1000
    return np.nan


def top_effort(versions, model, scores):
    """The highest-effort version of each model. Ties, and models with no effort labels, go to a release over a
    pre-release, then to the version with the most scores."""
    d = pd.DataFrame({"version": versions, "model": model, "scores": scores})
    d["rank"] = d["version"].map(effort_rank).fillna(-1)
    d["release"] = ~d["version"].str.contains("pre-release")
    return set(d.sort_values(["rank", "release", "scores"], ascending=False).drop_duplicates("model")["version"])


def estimation_sample(df, unit):
    """df without floor violators (if DROP_FLOOR_VIOLATORS) and without what estimable() drops; also returns
    the floor violators."""
    bad = eci_data.floor_violation(df["raw"], df["benchmark"], df["floor"]) if DROP_FLOOR_VIOLATORS \
        else np.zeros(len(df), dtype=bool)
    viol, df = df[bad], df[~bad].reset_index(drop=True)
    keep = estimable(df["raw"], df[unit], df["benchmark"], df["floor"], df["ceiling"])
    return df[keep].reset_index(drop=True), viol


def fit(df, unit, anchors, cov_type=COV_TYPE, start=None):
    """Floored fractional logit with `unit` (model or model_version) as the units; returns the result and
    every unit's ECI and SE (anchors at 130 and 150, with SE 0)."""
    m = FracLogit(df["raw"], df[unit], df["benchmark"], df["floor"], df["ceiling"], anchors=anchors)
    res = m.fit(start=start, cov_type=cov_type, clusters=(df["model"] + "|" + df["benchmark"]).values)
    theta = res.theta()
    se = (res.bse[res.bse.index.str.startswith("model_")].rename(lambda s: s.removeprefix("model_"))
          .reindex(theta.index).fillna(0.0))
    return res, 130 + TO_ECI * (theta - 1), TO_ECI * se


if __name__ == "__main__":
    v = version_data()
    print(f"version-level data: {len(v)} scores, {v['model_version'].nunique()} versions of {v['model'].nunique()} models, "
          f"{v['benchmark'].nunique()} benchmarks; {(v['reports'] > 1).sum()} cells averaged over duplicate reports")

    anchors = version_anchors(v)
    print("anchor versions:", anchors)
    n_before = v["model_version"].nunique()
    v, viol = estimation_sample(v, "model_version")
    print(f"floor violators dropped (p < {eci_data.FLOOR_ALPHA}): {len(viol)} scores: "
          + "; ".join(f"{r.model_version} on {r.benchmark}" for r in viol.itertuples()))
    print(f"estimable sample: {len(v)} scores, {v['model_version'].nunique()} versions, "
          f"{v['benchmark'].nunique()} benchmarks; {n_before - v['model_version'].nunique()} versions dropped")
    n_scores = v.groupby("model_version").size()

    res, eci, eci_se = fit(v, "model_version", anchors)
    print(f"\nfull fit ({COV_TYPE} by model x benchmark): converged {res.converged}, iterations {res.nit}, "
          f"{res.seconds:.0f} s, log-likelihood {res.llf:.2f}, max |gradient| {res.max_grad:.1e}, "
          f"parameters {len(res.params)}")
    print(f"ECI range {eci.min():.1f} to {eci.max():.1f}; versions beyond [0, 250]: {((eci < 0) | (eci > 250)).sum()}; "
          f"SE > 50: {(eci_se > 50).sum()}; non-finite SE: {(~np.isfinite(eci_se)).sum()}")
    ext = eci[(eci < 0) | (eci > 250) | (eci_se > 50)].sort_values()
    if len(ext):
        print(pd.DataFrame({"eci": ext, "se": eci_se[ext.index], "scores": n_scores[ext.index]}).round(1).to_string())

    # comparison with the model-level fit on Epoch's sample: best version of each ECI model
    e, _ = estimation_sample(eci_data.load(check=False), "model")   # same sample rules as the version-level fit
    res_e, eci_e, se_e = fit(e, "model", ANCHOR_MODELS)
    print(f"\nEpoch-sample model-level fit: converged {res_e.converged}, {res_e.seconds:.0f} s")
    v2m = v.drop_duplicates("model_version").set_index("model_version")["model"]
    best = eci.groupby(v2m.reindex(eci.index).values).max()
    cmp = pd.DataFrame({"epoch_sample": eci_e, "all_versions_best": best}).dropna()
    d = cmp["all_versions_best"] - cmp["epoch_sample"]
    print(f"{len(cmp)} models in both: corr {cmp.corr().iloc[0, 1]:.4f}; best-version minus Epoch-sample ECI: "
          f"median {d.median():.2f}, MAD {np.median(np.abs(d - d.median())):.2f}, max |d| {d.abs().max():.1f}")
    # SEs of the best version against the model-level SEs
    bv = eci.groupby(v2m.reindex(eci.index).values).idxmax()
    with np.errstate(invalid="ignore"):         # the anchors: SE 0 in both fits, excluded below
        ratio = eci_se[bv.values].values / se_e.reindex(bv.index).values
    ok = np.isfinite(ratio) & (se_e.reindex(bv.index).values > 0)
    print(f"SE ratio, best version (all data) / model (Epoch sample): median {np.median(ratio[ok]):.3f}, "
          f"share below 1: {(ratio[ok] < 1).mean():.2f}")
    date = pd.to_datetime(v.drop_duplicates("model_version").set_index("model_version")["date"]).reindex(eci.index)
    out = pd.DataFrame({"model": v2m.reindex(eci.index), "date": date.dt.date, "eci": eci, "se": eci_se,
                        "scores": n_scores.reindex(eci.index)})
    out.sort_values("eci", ascending=False).to_csv(outdir / "all_versions_eci.csv", index_label="model_version")

    # ------------------------------------------------------------------ ECI against release date
    # version level: each version at its own release; model level: each model at its earliest version in the
    # model-level sample. Orange: frontier models (data/frontier_models.csv); at version level only the
    # highest-effort version of each (top_effort). Both figures share their axis ranges.
    BLUE, ORANGE, GRAY = "#2a78d6", "#ff7a00", "#c8c7c1"
    plt.rcParams["font.family"] = "LM Roman 10"
    figdir = here / "output" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    top = top_effort(eci.index, out["model"], out["scores"])
    front_v = (v.drop_duplicates("model_version").set_index("model_version")["frontier"].reindex(eci.index).astype(bool)
               & eci.index.isin(top))
    date_e = pd.to_datetime(e["date"]).groupby(e["model"]).min().reindex(eci_e.index)
    front_e = e.groupby("model")["frontier"].first().reindex(eci_e.index).astype(bool)
    xlim = (min(date.min(), date_e.min()) - pd.Timedelta(60, unit="D"), max(date.max(), date_e.max()) + pd.Timedelta(60, unit="D"))
    ylim = (min(eci.min(), eci_e.min()) - 4, max(eci.max(), eci_e.max()) + 4)

    def scatter(x, y, front, label_front, ylabel, fname):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(x[~front], y[~front], s=12, color=BLUE, edgecolor="white", lw=0.4, label="other")
        ax.scatter(x[front], y[front], s=16, color=ORANGE, edgecolor="white", lw=0.4, label=label_front)
        ax.legend(frameon=False, loc="upper left")
        ax.set(xlabel="release date", ylabel=ylabel, xlim=xlim, ylim=ylim)
        ax.grid(color=GRAY, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(figdir / fname, dpi=150, bbox_inches="tight")
        print(f"scatter of ECI against release date: {x.notna().sum()} dated units ({x.isna().sum()} undated, "
              f"not shown), {front.sum()} orange -> output/figures/{fname}")

    print()
    scatter(date, eci, front_v, "frontier model, highest-effort version", "ECI, floored fractional logit by version",
            "all_versions_eci_vs_releasedate.png")
    scatter(date_e, eci_e, front_e, "frontier model", "ECI, floored fractional logit by model (Epoch's sample)",
            "model_level_eci_vs_releasedate.png")

    # frontier models only, with 90% CIs (ECI +/- 1.645 SE; the anchors have SE 0); shared axes
    Z90 = 1.645
    fx = pd.concat([date[front_v], date_e[front_e]])
    flo = pd.concat([(eci - Z90 * eci_se)[front_v], (eci_e - Z90 * se_e.reindex(eci_e.index))[front_e]])
    fhi = pd.concat([(eci + Z90 * eci_se)[front_v], (eci_e + Z90 * se_e.reindex(eci_e.index))[front_e]])
    fxlim = (fx.min() - pd.Timedelta(60, unit="D"), fx.max() + pd.Timedelta(60, unit="D"))
    fylim = (flo.min() - 2, fhi.max() + 2)

    def frontier_scatter(x, y, se, ylabel, fname):
        x, y, se = x.dropna(), y[x.notna()], se.reindex(y.index)[x.notna()]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.errorbar(x, y, yerr=Z90 * se, fmt="o", ms=4, color=ORANGE, mec="white", mew=0.4, ecolor=ORANGE,
                    elinewidth=1, capsize=0, label="frontier model, 90% CI")
        ax.legend(frameon=False, loc="upper left")
        ax.set(xlabel="release date", ylabel=ylabel, xlim=fxlim, ylim=fylim)
        ax.grid(color=GRAY, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(figdir / fname, dpi=150, bbox_inches="tight")
        print(f"frontier models with 90% CIs: {len(x)} -> output/figures/{fname}")

    frontier_scatter(date[front_v], eci[front_v], eci_se, "ECI, floored fractional logit by version",
                     "all_versions_frontier_eci_ci.png")
    frontier_scatter(date_e[front_e], eci_e[front_e], se_e, "ECI, floored fractional logit by model (Epoch's sample)",
                     "model_level_frontier_eci_ci.png")
