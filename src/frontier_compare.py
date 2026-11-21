"""Where do the model-level and version-level fits disagree most about the frontier?

Two floored fractional logit fits, as in all_versions_fit.py (floor violators and inestimable units dropped,
anchors Claude 3.5 Sonnet at ECI 130 and GPT-5 at 150, SEs CR2 by model x benchmark):
  model level    Epoch's sample (eci_data.load), one ability per model
  version level  every available score (all_versions_fit.version_data), one ability per model version
The frontier at a date is the highest ECI among units released on or before it, on a monthly grid (first day
of each month). Taking the highest ECI over versions is the same as first taking each model's best version
and then the frontier over models, with each model dated by that version.
A version is dated by its own release. A model is dated by the release of the earliest of its versions in the
model-level sample (MODEL_DATE).

Difference: D = version-level frontier - model-level frontier. Its SE comes from the joint sandwich of the
two fits (as in Stata's suest): both are M-estimators on data clustered by model x benchmark, so
Cov(ECI_a, ECI_b) = sum_g IF_a,g IF_b,g, with IF the per-cluster influence of each cluster's (CR2-adjusted)
score sum on each ECI. This gives the cross-fit correlation without an assumption about it.
The SE treats the frontier holders as given: it does not count the chance that another unit holds the
frontier, and the maximum over many noisy estimates is biased upward, more so with more units (versions).

Writes output/all_versions/frontier_compare.csv (one row per month) and
output/figures/frontier_model_vs_version.png and frontier_diff_pvalues.png (histogram of the monthly p-values); prints the months and episodes of largest disagreement.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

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

outdir = here / "output" / "all_versions"
outdir.mkdir(parents=True, exist_ok=True)
GRID = pd.date_range("2023-01-01", "2026-11-01", freq="MS")


def influence(res, df):
    """Units x clusters: each unit's ECI's influence from each model x benchmark cluster (anchors: zero rows).
    influence @ influence.T is the CR covariance of the ECIs."""
    clusters = (df["model"] + "|" + df["benchmark"]).values
    Sg = res.model.cluster_scores(res.params.values, clusters, cr2=F.COV_TYPE == "CR2")
    rows = [i for i, n in enumerate(res.model.names) if n.startswith("model_")]
    A = pd.DataFrame(F.TO_ECI * res.Hinv[rows] @ Sg.values.T, columns=Sg.index,
                     index=[res.model.names[i].removeprefix("model_") for i in rows])
    return A.reindex(res.model.models, fill_value=0.0)


def frontier(eci, date):
    """Frontier holder and ECI at each GRID date."""
    d = pd.DataFrame({"eci": eci, "date": date}).dropna().sort_values("date")
    holder = [d.loc[d["date"] <= t, "eci"].idxmax() if (d["date"] <= t).any() else None for t in GRID]
    return pd.DataFrame({"holder": holder, "eci": [eci.get(h, np.nan) for h in holder]}, index=GRID)


if __name__ == "__main__":
    # ------------------------------------------------------------------ the two fits
    v = F.version_data()
    anchors = F.version_anchors(v)
    v, _ = F.estimation_sample(v, "model_version")
    res_v, eci_v, se_v = F.fit(v, "model_version", anchors)
    m, _ = F.estimation_sample(eci_data.load(check=False), "model")
    res_m, eci_m, se_m = F.fit(m, "model", F.ANCHOR_MODELS)
    print(f"version level: {len(v)} scores, {len(eci_v)} versions, converged {res_v.converged}; "
          f"model level: {len(m)} scores, {len(eci_m)} models, converged {res_m.converged}")

    date_v = pd.to_datetime(v.drop_duplicates("model_version").set_index("model_version")["date"])
    # MODEL_DATE: earliest release among the model's versions in the model-level sample
    date_m = pd.to_datetime(m["date"]).groupby(m["model"]).min()
    v2m = v.drop_duplicates("model_version").set_index("model_version")["model"]

    # ------------------------------------------------------------------ joint covariance via cluster influence
    A_v, A_m = influence(res_v, v), influence(res_m, m)
    A_v, A_m = A_v.align(A_m, axis=1, fill_value=0.0)      # common cluster columns
    assert np.allclose(np.sqrt((A_v.values ** 2).sum(1)), se_v.reindex(A_v.index).values, rtol=1e-6)

    fv, fm = frontier(eci_v, date_v), frontier(eci_m, date_m)
    out = pd.DataFrame({"version_holder": fv["holder"], "version_model": fv["holder"].map(v2m),
                        "version_eci": fv["eci"], "version_se": fv["holder"].map(se_v),
                        "model_holder": fm["holder"], "model_eci": fm["eci"], "model_se": fm["holder"].map(se_m)})
    out = out.dropna(subset=["version_holder", "model_holder"])   # months before either fit has a dated unit
    out["diff"] = out["version_eci"] - out["model_eci"]
    cov = [A_v.loc[a].values @ A_m.loc[b].values for a, b in zip(out["version_holder"], out["model_holder"])]
    out["corr"] = np.array(cov) / (out["version_se"] * out["model_se"])
    out["diff_se"] = np.sqrt(out["version_se"] ** 2 + out["model_se"] ** 2 - 2 * np.array(cov))
    out["diff_se_uncorrelated"] = np.sqrt(out["version_se"] ** 2 + out["model_se"] ** 2)
    out["z"] = out["diff"] / out["diff_se"]
    out["same_model"] = out["version_model"] == out["model_holder"]
    out.round(4).to_csv(outdir / "frontier_compare.csv", index_label="month")

    # ------------------------------------------------------------------ report
    pd.set_option("display.width", 200)
    print(f"\n{len(out)} months, {out.index[0]:%b %Y} to {out.index[-1]:%b %Y}; holders from the same model in "
          f"{out['same_model'].sum()}; |diff| median {out['diff'].abs().median():.2f}, max {out['diff'].abs().max():.2f}; "
          f"|z| > 1.96 in {(out['z'].abs() > 1.96).sum()} months")
    print(f"correlation of the two holders' estimates: median {out['corr'].median():.2f} where the same model holds "
          f"both frontiers, {out.loc[~out['same_model'], 'corr'].median():.2f} otherwise")
    # episodes: runs of months with the same pair of frontier holders
    run = (out[["version_holder", "model_holder"]] != out[["version_holder", "model_holder"]].shift()).any(axis=1).cumsum()
    ep = out.groupby(run).agg(start=("diff", lambda s: s.index[0]), end=("diff", lambda s: s.index[-1]),
                              version_holder=("version_holder", "first"), model_holder=("model_holder", "first"),
                              diff=("diff", "first"), diff_se=("diff_se", "first"), z=("z", "first"),
                              corr=("corr", "first"))
    ep["start"], ep["end"] = ep["start"].dt.strftime("%Y-%m"), ep["end"].dt.strftime("%Y-%m")
    cols = ["start", "end", "version_holder", "model_holder", "diff", "diff_se", "z", "corr"]
    print(f"\n{len(ep)} episodes (runs of months with the same two holders), by |diff|:")
    print(ep.reindex(ep["diff"].abs().sort_values(ascending=False).index)[cols].head(10).round(2).to_string(index=False))
    print("\nby |z|:")
    print(ep.reindex(ep["z"].abs().sort_values(ascending=False).index)[cols].head(10).round(2).to_string(index=False))

    # ------------------------------------------------------------------ figure
    BLUE, ORANGE, GRAY, INK = "#2a78d6", "#d9822b", "#c8c7c1", "#55534e"
    plt.rcParams["font.family"] = "LM Roman 10"
    figdir = here / "output" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, height_ratios=[2, 1])
    ax.step(out.index, out["version_eci"], where="post", color=BLUE, lw=2, label="version level (all data)")
    ax.step(out.index, out["model_eci"], where="post", color=ORANGE, lw=2, label="model level (Epoch's sample)")
    ax.set_ylabel("frontier ECI")
    ax.legend(frameon=False, loc="upper left")
    lo, hi = out["diff"] - 1.96 * out["diff_se"], out["diff"] + 1.96 * out["diff_se"]
    bx.fill_between(out.index, lo, hi, step="post", color=BLUE, alpha=0.18, lw=0, label="95% CI")
    bx.step(out.index, out["diff"], where="post", color=BLUE, lw=2, label="difference")
    bx.axhline(0, color=INK, lw=0.8)
    bx.set_ylabel("version minus model")
    bx.legend(frameon=False, loc="upper right", ncol=2)
    for a in (ax, bx):
        a.grid(color=GRAY, lw=0.5)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(figdir / "frontier_model_vs_version.png", dpi=150, bbox_inches="tight")

    # two-sided p-values of the monthly z's (months where both holders are anchors have no z)
    p = 2 * norm.sf(out["z"].abs().dropna())
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(p, bins=np.linspace(0, 1, 21), color=BLUE, edgecolor="white", lw=2)
    ax.set_xlabel("two-sided p-value, version- minus model-level frontier")
    ax.set_ylabel("months")
    ax.grid(color=GRAY, lw=0.5, axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figdir / "frontier_diff_pvalues.png", dpi=150, bbox_inches="tight")
    print(f"\np-values of the monthly z's: {len(p)} months; below 0.05: {(p < 0.05).sum()}, below 0.10: {(p < 0.10).sum()}, "
          f"median {np.median(p):.2f}")
    print("\n-> output/all_versions/frontier_compare.csv, output/figures/frontier_model_vs_version.png, "
          "output/figures/frontier_diff_pvalues.png")
