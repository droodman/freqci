"""
Monte Carlo check of the floored fractional logit augmented with unbounded (ELO-type) scores.

The bounded scores are the real data. Ten ELO-type benchmarks are simulated from the capabilities
theta_m estimated on the bounded scores alone, which serve as the truth: benchmark b covers the
models released in a window, and

    y_mb = (theta_m + beta_b) / sigma_b + e_mb,   e_mb ~ N(0, omega_b^2),

in ELO points (1/sigma_b = ELO points per unit of theta). The augmented model is fitted with a
single omega, both when the truth has one (omega_b = omega) and when it does not, since a single
omega should not matter for consistency. Reported: recovery of the ELO benchmarks' parameters and
of omega; bias in the ECIs of the models the ELO benchmarks cover, relative to the truth; and how
much the ELO scores sharpen and move those ECIs, a gauge of their weight against the bounded scores.
"""

import importlib.util
import time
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

import eci_data

outdir = here / "output" / "elo"   # tables and arrays this script writes
outdir.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("myeci", src / "My ECI.py")
myeci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(myeci)

REPS = 200
N_ELO = 10
OMEGA = 25.0                     # true residual SD in ELO points, when common
rng = np.random.default_rng(20261027)

df = eci_data.load()   # raw scores from benchmark_data.zip, cells as in eci_benchmarks.csv
fixed = {"model_Claude 3.5 Sonnet": 1.0, "model_GPT-5": 2.0}
to_eci = 20.0                    # ECI points per unit of theta, given the two fixed models


def design(d):
    X = pd.get_dummies(d[["model", "benchmark"]], columns=["model", "benchmark"], dtype=float)
    Z = pd.get_dummies(d["benchmark"], prefix="benchmark", dtype=float)
    offset = sum(value * X.pop(name) for name, value in fixed.items())
    return X, Z, offset


# ------------------------------------------------------------------ truth: the bounded-only fit
X, Z, offset = design(df)
fl = myeci.HetFracLogit(df["performance"], X, Z, offset=offset).fit(disp=False)
flf = myeci.HetFracLogit(df["raw"], X, Z, offset=offset, floor=df["floor"], ceiling=df["ceiling"]).fit(start_params=fl.params, disp=False)
truth = pd.Series(flf.params, index=flf.model.exog_names)
models = sorted(df["model"].unique())
theta = pd.concat([truth[[f"model_{m}" for m in models if f"model_{m}" not in fixed]], pd.Series(fixed)])
theta.index = theta.index.str.removeprefix("model_")
se_flf = pd.Series(np.sqrt(np.diag(flf.cov_params())), index=flf.model.exog_names)
release = pd.to_datetime(df.groupby("model")["date"].first())

# ------------------------------------------------------------------ the simulated ELO benchmarks
# Each covers 15-60 models released in an 18-month window starting between 2023-01 and 2025-12,
# like a leaderboard of contemporaries, at 100-250 ELO points per unit of theta (about 5-12 per
# ECI point), centred near 1200 ELO.
rows, elo = [], {}
for k in range(N_ELO):
    name = f"ELO-sim {k + 1:02d}"
    start = pd.Timestamp("2023-01-01") + pd.Timedelta(int(rng.integers(0, 3 * 365)), unit="D")
    pool = release.index[(release >= start) & (release < start + pd.Timedelta(548, unit="D"))]
    covered = rng.choice(pool, size=min(len(pool), int(rng.integers(15, 61))), replace=False)
    a = rng.uniform(100, 250)
    beta = 1200 / a - theta[covered].mean()
    elo[name] = dict(a=a, beta=beta, lnsigma=-np.log(a), omega_b=rng.uniform(10, 50), n=len(covered))
    rows += [dict(model=m, benchmark=name) for m in covered]
elo = pd.DataFrame(elo).T
sim = pd.DataFrame(rows)
sim["mean"] = (sim["model"].map(theta) + sim["benchmark"].map(elo["beta"])) * sim["benchmark"].map(elo["a"])
covered_models = sorted(sim["model"].unique())
print(f"{len(sim)} simulated ELO scores on {N_ELO} benchmarks, covering {len(covered_models)} of {len(models)} models")

both = pd.concat([df[["model", "benchmark", "raw", "floor", "ceiling"]].assign(unbounded=False),
                  sim[["model", "benchmark"]].assign(raw=np.nan, floor=0.0, ceiling=1.0, unbounded=True)], ignore_index=True)
Xa, Za, offset_a = design(both)
names = list(Xa.columns) + [f"lnsigma_{c}" for c in Za.columns] + ["lnomega"]
true_a = pd.Series(np.nan, index=names)
true_a.update(truth)
for b, r in elo.iterrows():
    true_a[f"benchmark_{b}"], true_a[f"lnsigma_benchmark_{b}"] = r["beta"], r["lnsigma"]
true_a["lnomega"] = np.log(OMEGA)
assert not true_a.isna().any()


def one_rep(hetero):
    sd = sim["benchmark"].map(elo["omega_b"]) if hetero else OMEGA
    y = both["raw"].copy()
    y[both["unbounded"]] = sim["mean"].values + rng.normal(0.0, 1.0, len(sim)) * np.asarray(sd)
    model = myeci.HetFracLogit(y, Xa, Za, offset=offset_a, floor=both["floor"], ceiling=both["ceiling"], unbounded=both["unbounded"])
    res = model.fit(start_params=true_a.values, disp=False)
    p = pd.Series(res.params, index=names)
    se = pd.Series(np.sqrt(np.diag(res.cov_params())), index=names)
    return p, se, res.mle_retvals["converged"]


summary = {}
for hetero in (False, True):
    label = "omega_b varies, 10-50" if hetero else f"common omega = {OMEGA:g}"
    t0 = time.perf_counter()
    draws = [one_rep(hetero) for _ in range(REPS)]
    P = pd.DataFrame([d[0] for d in draws]); SE = pd.DataFrame([d[1] for d in draws])
    print(f"\n==================== truth: {label}   ({REPS} reps, {time.perf_counter() - t0:.0f} s, "
          f"{sum(d[2] for d in draws)} converged)")

    # ELO benchmarks: ELO points per theta unit and location, mean estimate vs truth, Monte Carlo SD vs mean SE
    tab = pd.DataFrame({
        "n": elo["n"].astype(int),
        "true a": elo["a"],
        "mean a_hat": [np.exp(-P[f"lnsigma_benchmark_{b}"]).mean() for b in elo.index],
        "bias lnsigma": [(P[f"lnsigma_benchmark_{b}"] - elo.loc[b, "lnsigma"]).mean() for b in elo.index],
        "MC sd lnsigma": [P[f"lnsigma_benchmark_{b}"].std() for b in elo.index],
        "mean SE lnsigma": [SE[f"lnsigma_benchmark_{b}"].mean() for b in elo.index],
        "bias beta": [(P[f"benchmark_{b}"] - elo.loc[b, "beta"]).mean() for b in elo.index],
        "MC sd beta": [P[f"benchmark_{b}"].std() for b in elo.index],
        "mean SE beta": [SE[f"benchmark_{b}"].mean() for b in elo.index],
    })
    print(tab.round(3).to_string())
    print(f"omega_hat: mean {np.exp(P['lnomega']).mean():.1f} ELO (truth {'pooled ' if hetero else ''}"
          f"{np.sqrt((elo['omega_b'] ** 2 * elo['n']).sum() / elo['n'].sum()) if hetero else OMEGA:.1f})")

    # ECIs of the covered models (anchors excluded: fixed by construction)
    cm = [m for m in covered_models if f"model_{m}" not in fixed]
    err = (P[[f"model_{m}" for m in cm]] - truth[[f"model_{m}" for m in cm]].values) * to_eci
    se_aug = SE[[f"model_{m}" for m in cm]].mean() * to_eci
    se_bnd = se_flf[[f"model_{m}" for m in cm]] * to_eci
    bias_t = err.mean() / (err.std() / np.sqrt(REPS))
    print(f"covered models' ECIs, in ECI points ({len(cm)} models):")
    print(f"  bias:  mean over models {err.mean().mean():+.3f}, largest |bias| {err.mean().abs().max():.3f}; "
          f"|t| > 2 for {int((bias_t.abs() > 2).sum())} of {len(cm)} models (about {0.05 * len(cm):.0f} expected by chance)")
    print(f"  Monte Carlo SD over SE (calibration of the sandwich): median {(err.std() / se_aug).median():.2f}")
    print(f"  SE with ELO / SE bounded-only: median {(se_aug / se_bnd).median():.2f}, 10th-90th pct "
          f"{(se_aug / se_bnd).quantile(0.1):.2f}-{(se_aug / se_bnd).quantile(0.9):.2f}")
    print(f"  bounded-only SE, median {se_bnd.median():.2f}; SE with ELO, median {se_aug.median():.2f}")
    summary[label] = pd.DataFrame({"bias": err.mean(), "mc_sd": err.std(), "se_aug": se_aug.values, "se_bounded": se_bnd.values}, index=cm)

pd.concat(summary, names=["truth", "model"]).to_csv(outdir / "elo_sim_results.csv")
