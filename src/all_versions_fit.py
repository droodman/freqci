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
output/figures/all_versions_eci_vs_releasedate.png.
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
              in_eci=("in_eci", "any")).reset_index()
    return v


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

    # anchors: the version of each anchor model with the most scores
    n_scores = v.groupby("model_version").size()
    anchors = {}
    for model, val in ANCHOR_MODELS.items():
        vs = v.loc[v["model"] == model, "model_version"].unique()
        anchors[n_scores[vs].idxmax()] = val
    print("anchor versions:", anchors)

    if DROP_FLOOR_VIOLATORS:
        bad = eci_data.floor_violation(v["raw"], v["benchmark"], v["floor"])
        print(f"floor violators dropped (p < {eci_data.FLOOR_ALPHA}): {bad.sum()} scores: "
              + "; ".join(f"{r.model_version} on {r.benchmark}" for r in v[bad].itertuples()))
        v = v[~bad].reset_index(drop=True)
        n_scores = v.groupby("model_version").size()
    keep = estimable(v["raw"], v["model_version"], v["benchmark"], v["floor"], v["ceiling"])
    print(f"estimable sample: {keep.sum()} scores, {v.loc[keep, 'model_version'].nunique()} versions, "
          f"{v.loc[keep, 'benchmark'].nunique()} benchmarks; "
          f"{v['model_version'].nunique() - v.loc[keep, 'model_version'].nunique()} versions dropped")
    v = v[keep].reset_index(drop=True)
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
    e = eci_data.load(check=False)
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
    BLUE, GRAY = "#2a78d6", "#c8c7c1"
    plt.rcParams["font.family"] = "LM Roman 10"
    figdir = here / "output" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(date, eci, s=12, color=BLUE, edgecolor="white", lw=0.4)
    ax.set_xlabel("release date")
    ax.set_ylabel("ECI, floored fractional logit by version")
    ax.grid(color=GRAY, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figdir / "all_versions_eci_vs_releasedate.png", dpi=150, bbox_inches="tight")
    print(f"\nscatter of ECI against release date: {date.notna().sum()} dated versions "
          f"({date.isna().sum()} undated, not shown) -> output/figures/all_versions_eci_vs_releasedate.png")
