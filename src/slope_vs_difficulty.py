"""
Scatters of benchmark slope (discrimination) against estimated difficulty, for the plain fractional
logit (chance-corrected score, floor 0, ceiling 1) and the fractional logit with chance floor and
ceiling in the mean (fixed-guessing 3PL on the raw score), both as fitted in "My ECI betabinom.py".

Both are put on the ECI scale of their own fit (Claude 3.5 Sonnet = 130, GPT-5 = 150):
    difficulty_k = (-b_k - theta_Sonnet) * S + 130,   slope_k = exp(-lnsigma_k) / S,
with S = 20 / (theta_GPT-5 - theta_Sonnet). Difficulty is the ECI at which the expected
chance-corrected score is one half; slope is the logit change per ECI point there.
Error bars are 90% intervals from the robust (sandwich) covariance, taking S as known.
"""

import importlib.util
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

outdir = here / "output" / "betabinom"   # tables and arrays this script writes
outdir.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("myeci", src / "My ECI.py")
myeci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(myeci)

df = eci_data.load()   # raw scores from benchmark_data.zip, cells as in eci_benchmarks.csv

X = pd.get_dummies(df[["model", "benchmark"]], columns=["model", "benchmark"], dtype=float)
Z = pd.get_dummies(df["benchmark"], prefix="benchmark", dtype=float)
fixed = {"model_Claude 3.5 Sonnet": 1.0, "model_GPT-5": 2.0}
offset = sum(value * X.pop(name) for name, value in fixed.items())
benchmarks = sorted(df["benchmark"].unique())

fl = myeci.HetFracLogit(df["performance"], X, Z, offset=offset).fit(disp=False)
flf = myeci.HetFracLogit(df["raw"], X, Z, offset=offset, floor=df["floor"], ceiling=df["ceiling"]).fit(
    start_params=fl.params, disp=False)

z90 = norm.ppf(0.95)


def bench_table(res):
    names = res.model.exog_names
    p = pd.Series(res.params, index=names)
    V = pd.DataFrame(np.asarray(res.cov_params()), index=names, columns=names)
    S = 20 / (fixed["model_GPT-5"] - fixed["model_Claude 3.5 Sonnet"])
    bn = [f"benchmark_{b}" for b in benchmarks]
    sn = [f"lnsigma_benchmark_{b}" for b in benchmarks]
    t = pd.DataFrame(index=pd.Index(benchmarks, name="benchmark"))
    t["difficulty"] = (-p[bn].values - fixed["model_Claude 3.5 Sonnet"]) * S + 130
    t["se_difficulty"] = np.sqrt(np.diag(V.loc[bn, bn])) * S
    t["slope"] = np.exp(-p[sn].values) / S
    t["se_lnslope"] = np.sqrt(np.diag(V.loc[sn, sn]))          # SE of log slope = SE of lnsigma
    t["n_obs"] = df.groupby("benchmark").size().reindex(benchmarks).values
    return t


tbl = pd.concat({"plain": bench_table(fl), "floored": bench_table(flf)}, axis=1)
tbl.to_csv(outdir / "bench_tbl_slope_difficulty.csv")

for key in ("plain", "floored"):
    t = tbl[key]
    r = np.corrcoef(t["difficulty"], np.log(t["slope"]))[0, 1]
    print(f"{key}: {len(t)} benchmarks; corr(difficulty, log slope) = {r:.2f}; "
          f"slope median {t['slope'].median():.3f}, range {t['slope'].min():.3f}-{t['slope'].max():.3f}")
d = np.log(tbl["floored", "slope"] / tbl["plain", "slope"])
print(f"log slope, floored - plain: mean {d.mean():+.3f}, sd {d.std():.3f}")

# ------------------------------------------------------------------ figure
BLUE, GRAY, INK = "#2a78d6", "#c8c7c1", "#555555"
plt.rcParams["font.family"] = "LM Roman 10"
labelled = set()
for key in ("plain", "floored"):
    t = tbl[key]
    labelled |= set(t["slope"].nsmallest(3).index) | {t["slope"].idxmax(), t["difficulty"].idxmax(), t["difficulty"].idxmin()}
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
for ax, key, title in zip(axes, ("plain", "floored"), ("Fractional logit", "Fractional logit with floor")):
    t = tbl[key]
    lo = t["slope"] * (1 - np.exp(-z90 * t["se_lnslope"]))
    hi = t["slope"] * (np.exp(z90 * t["se_lnslope"]) - 1)
    ax.errorbar(t["difficulty"], t["slope"], xerr=z90 * t["se_difficulty"], yerr=[lo, hi],
                fmt="none", ecolor=GRAY, elinewidth=0.8, zorder=1)
    ax.scatter(t["difficulty"], t["slope"], s=18, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    # label the same outliers in both panels: lowest slopes, highest slope, extreme difficulties
    for b in labelled:
        ax.annotate(b, (t.at[b, "difficulty"], t.at[b, "slope"]), xytext=(4, 3), textcoords="offset points",
                    fontsize=7.5, color=INK)
    ax.set_yscale("log")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Difficulty (ECI at which chance-corrected score = 0.5)")
    ax.grid(color=GRAY, lw=0.5, alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Slope (logit per ECI point, log scale)")
fig.tight_layout()
(here / "output" / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(here / "output" / "figures" / "slope_vs_difficulty.png", dpi=150, bbox_inches="tight")
