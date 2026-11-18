"""Floored fractional logit on every available raw score, with model versions as the units.

Data: eci_data.load_all() (every version, every date, on Epoch's 58 ECI benchmarks), with duplicate
reports of the same version on the same benchmark averaged. No sample restriction is applied; the
markers from load_all() are carried along only to describe the results.

Model: HetFracLogit on the raw score with each benchmark's chance floor and ceiling in the mean
(fixed-guessing 3PL), one ability per version, a difficulty and a log-scale per benchmark. Scale fixed
by two anchor versions at 1 and 2 (ECI 130 and 150), the version of each anchor model with the most scores.

Standard errors are clustered by model x benchmark: sibling versions of a model share errors on the same
benchmark (Pearson residual correlation about 0.4, against about 0 for different models or different
benchmarks). Not by model: each version's ability lies within its model's cluster, and clustering at that
level drops its own sampling noise. In the Epoch-sample fit every cluster is one observation (HC0).

Reports convergence diagnostics, versions whose ability has no finite estimate (every score at or below
floor, or at or above ceiling), and agreement with the model-level fit on Epoch's sample.
"""
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

import eci_data

src = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "src"   # this code
here = src.parent   # project root: data/ and output/
outdir = here / "output" / "all_versions"   # tables and arrays this script writes
outdir.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("myeci", src / "My ECI.py")
myeci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(myeci)

TO_ECI = 20.0
ANCHOR_MODELS = {"Claude 3.5 Sonnet": 1.0, "GPT-5": 2.0}


def version_data():
    a = eci_data.load_all()
    g = a.groupby(["model_version", "benchmark"], sort=True)
    v = g.agg(model=("model", "first"), raw=("raw", "mean"), reports=("raw", "size"), floor=("floor", "first"),
              ceiling=("ceiling", "first"), date=("date", "first"), pre2023=("pre2023", "first"),
              superseded=("superseded", "first"), fails_inclusion=("fails_inclusion", "first"),
              in_eci=("in_eci", "any")).reset_index()
    return v


def fit(df, unit, anchors, start=None):
    X = pd.get_dummies(df[[unit, "benchmark"]], columns=[unit, "benchmark"], dtype=float)
    Z = pd.get_dummies(df["benchmark"], prefix="benchmark", dtype=float)
    offset = sum(val * X.pop(f"{unit}_{name}") for name, val in anchors.items())
    t0 = time.perf_counter()
    res = myeci.HetFracLogit(df["raw"], X, Z, offset=offset, floor=df["floor"], ceiling=df["ceiling"]).fit(
        start_params=start, cov_type="cluster", groups=(df["model"] + "|" + df["benchmark"]).values, disp=False)
    res.seconds = time.perf_counter() - t0
    names = list(X.columns) + list(Z.columns)
    p = pd.Series(np.asarray(res.params), index=names[: len(res.params)])
    se = pd.Series(np.asarray(res.bse), index=p.index)
    pre = f"{unit}_"
    theta = p[p.index.str.startswith(pre)].rename(lambda s: s[len(pre):])
    theta_se = se[se.index.str.startswith(pre)].rename(lambda s: s[len(pre):])
    theta = pd.concat([theta, pd.Series(anchors)])
    theta_se = pd.concat([theta_se, pd.Series({k: 0.0 for k in anchors})])
    return res, 130 + TO_ECI * (theta - 1), TO_ECI * theta_se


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

    # versions with no finite ability: every score at/below floor, or every score at/above ceiling
    by = v.groupby("model_version")
    low = by.apply(lambda d: (d["raw"] <= d["floor"]).all(), include_groups=False)
    high = by.apply(lambda d: (d["raw"] >= d["ceiling"]).all(), include_groups=False)
    print(f"versions with every score at or below floor: {low.sum()}; at or above ceiling: {high.sum()}")
    print("   ", sorted(low[low].index)[:12], sorted(high[high].index)[:12])

    res, eci, eci_se = fit(v, "model_version", anchors)
    r = res.mle_retvals
    grad = np.abs(res.model.score(res.params)).max()
    print(f"\nfull fit: converged {r.get('converged')}, iterations {r.get('iterations')}, {res.seconds:.0f} s, "
          f"log-likelihood {res.llf:.2f}, max |score| {grad:.1e}, parameters {len(res.params)}")
    print(f"ECI range {eci.min():.1f} to {eci.max():.1f}; versions beyond [0, 250]: {((eci < 0) | (eci > 250)).sum()}; "
          f"SE > 50: {(eci_se > 50).sum()}; non-finite SE: {(~np.isfinite(eci_se)).sum()}")
    ext = eci[(eci < 0) | (eci > 250) | (eci_se > 50)].sort_values()
    if len(ext):
        print(pd.DataFrame({"eci": ext, "se": eci_se[ext.index], "scores": n_scores[ext.index]}).round(1).to_string())

    # comparison with the model-level fit on Epoch's sample: best version of each ECI model
    e = eci_data.load(check=False)
    res_e, eci_e, se_e = fit(e, "model", ANCHOR_MODELS)
    print(f"\nEpoch-sample model-level fit: converged {res_e.mle_retvals.get('converged')}, {res_e.seconds:.0f} s")
    v2m = v.drop_duplicates("model_version").set_index("model_version")["model"]
    best = eci.groupby(v2m.reindex(eci.index).values).max()
    cmp = pd.DataFrame({"epoch_sample": eci_e, "all_versions_best": best}).dropna()
    d = cmp["all_versions_best"] - cmp["epoch_sample"]
    print(f"{len(cmp)} models in both: corr {cmp.corr().iloc[0, 1]:.4f}; best-version minus Epoch-sample ECI: "
          f"median {d.median():.2f}, MAD {np.median(np.abs(d - d.median())):.2f}, max |d| {d.abs().max():.1f}")
    # SEs of the best version against the model-level SEs
    bv = eci.groupby(v2m.reindex(eci.index).values).idxmax()
    ratio = (eci_se[bv.values].values / se_e.reindex(bv.index).values)
    ok = np.isfinite(ratio) & (se_e.reindex(bv.index).values > 0)
    print(f"SE ratio, best version (all data) / model (Epoch sample): median {np.median(ratio[ok]):.3f}, "
          f"share below 1: {(ratio[ok] < 1).mean():.2f}")
    out = pd.DataFrame({"model": v2m.reindex(eci.index), "eci": eci, "se": eci_se, "scores": n_scores.reindex(eci.index)})
    out.sort_values("eci", ascending=False).to_csv(outdir / "all_versions_eci.csv", index_label="model_version")
