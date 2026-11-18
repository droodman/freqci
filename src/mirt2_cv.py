"""
Does the second dimension of mirt2.py predict held-out scores? Five-fold cross-validation on the core
sample (models with >= K benchmarks, benchmarks with >= K of those models; K = first command-line
argument, default 10). Each model's scores are
dealt round-robin into the folds in random order, so every model keeps at least 8 scores for training.
The 1-D and 2-D floored fractional logits are refitted on each training set and scored on the held-out
set by Bernoulli quasi-deviance and squared error, both on the chance-corrected scale.
Also reports the quasi-likelihood F statistic on the full core sample:
    F = (2 * gain in quasi-log-likelihood / extra parameters) / phi,  phi = Pearson chi2 / residual df of the 2-D fit.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import f as fdist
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


spec = importlib.util.spec_from_file_location("myeci", src / "My ECI.py")
myeci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(myeci)
spec = importlib.util.spec_from_file_location("mirt2", src / "mirt2.py")
m2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m2)

K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
df = m2.load_data()
while True:
    n0 = len(df)
    df = df[df.groupby("model")["model"].transform("size") >= K]
    df = df[df.groupby("benchmark")["benchmark"].transform("size") >= K]
    if len(df) == n0:
        break
df = df.reset_index(drop=True)
print(f"sample (K = {K}): {len(df)} scores, {df['model'].nunique()} models, {df['benchmark'].nunique()} benchmarks")
models, benchmarks = sorted(df["model"].unique()), sorted(df["benchmark"].unique())
mi = df["model"].map({m: k for k, m in enumerate(models)}).values
bi = df["benchmark"].map({b: k for k, b in enumerate(benchmarks)}).values
g, h, y = df["floor"].values, df["ceiling"].values, df["raw"].values


def pred_1d(p, rows):
    th = p[[f"model_{m}" for m in models]].values
    bb = p[[f"benchmark_{b}" for b in benchmarks]].values
    a = np.exp(-p[[f"lnsigma_benchmark_{b}" for b in benchmarks]].values)
    return g[rows] + (h[rows] - g[rows]) * expit(a[bi[rows]] * (th[mi[rows]] + bb[bi[rows]]))


def pred_2d(C, A, d, rows):
    return g[rows] + (h[rows] - g[rows]) * expit(np.sum(A[bi[rows]] * C[mi[rows]], axis=1) - d[bi[rows]])


def losses(p, rows):
    """Quasi-deviance and squared error of the chance-corrected score."""
    q = np.clip((p - g[rows]) / (h[rows] - g[rows]), 1e-9, 1 - 1e-9)
    t = df["performance"].values[rows]
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = 2 * (np.where(t > 0, t * np.log(t / q), 0) + np.where(t < 1, (1 - t) * np.log((1 - t) / (1 - q)), 0))
    return dev, (t - q) ** 2


# ---------------------------------------------------------------- full-sample fits and F statistic
res1, p1 = m2.fit_1d(df, myeci)
C0, A0, d0 = m2.start_from_1d(p1, models, benchmarks, df, mi, bi)
# anchors as in mirt2.py: the three of the 25 most-evaluated models furthest from collinear in the starting values
nb = df.groupby("model").size().reindex(models).values
cand = np.argsort(-nb)[:25]
best, anchors = -1, None
for i in range(len(cand)):
    for j in range(i + 1, len(cand)):
        for k in range(j + 1, len(cand)):
            P = C0[[cand[i], cand[j], cand[k]]]
            area = abs(np.linalg.det(np.column_stack([P[1] - P[0], P[2] - P[0]])))
            if area > best:
                best, anchors = area, [cand[i], cand[j], cand[k]]
print("anchor models:", [models[a] for a in anchors])
mod = m2.MIRT2FracLogit(y, mi, bi, len(models), len(benchmarks), g, h, anchors=anchors, anchor_values=C0[anchors])
full = mod.fit(mod.pack(C0, A0, d0))
print(f"2-D full fit: {full.nit} iterations, max |grad| {np.abs(full.jac).max():.1e}, {full.message}", flush=True)
Cf, Af, df_ = mod.unpack(full.x)
p2 = mod.mean(full.x)
phi = np.sum((y - p2) ** 2 / (p2 * (1 - p2))) / (len(y) - mod.k)
gain, extra = -full.fun - res1.llf, mod.k - len(res1.params)
F = 2 * gain / extra / phi
print(f"quasi-log-likelihood gain {gain:.2f} for {extra} parameters; dispersion phi = {phi:.4f}; "
      f"F({extra}, {len(y) - mod.k}) = {F:.2f}, p = {fdist.sf(F, extra, len(y) - mod.k):.3g}")

# ---------------------------------------------------------------- cross-validation
rng = np.random.default_rng(20261113)
fold = np.empty(len(df), dtype=int)
offset = rng.integers(5)
for m, rows in df.groupby("model").indices.items():
    rows = rng.permutation(rows)
    fold[rows] = (np.arange(len(rows)) + offset) % 5
    offset = (offset + len(rows)) % 5

out = []
for k in range(5):
    test, train = np.where(fold == k)[0], np.where(fold != k)[0]
    tr = df.iloc[train].reset_index(drop=True)
    print(f"fold {k}: {len(test)} held out; fewest training scores per benchmark "
          f"{tr.groupby('benchmark').size().min()}, per model {tr.groupby('model').size().min()}", flush=True)
    r1, q1 = m2.fit_1d(tr, myeci, start=res1.params)
    mtr = m2.MIRT2FracLogit(y[train], mi[train], bi[train], len(models), len(benchmarks), g[train], h[train],
                            anchors=anchors, anchor_values=C0[anchors])
    r2 = mtr.fit(full.x)
    C, A, d = mtr.unpack(r2.x)
    for name, p in (("1-D", pred_1d(q1, test)), ("2-D", pred_2d(C, A, d, test))):
        dev, se = losses(p, test)
        out.append(dict(fold=k, model=name, n=len(test), deviance=dev.sum(), sq_err=se.sum(), converged=(r2.success or np.abs(r2.jac).max() < 1e-4)))
cv = pd.DataFrame(out)
print(cv.round(3).to_string())
tot = cv.groupby("model")[["n", "deviance", "sq_err"]].sum()
tot["rmse"] = np.sqrt(tot["sq_err"] / tot["n"])
print(tot.round(4))
by_fold = cv.pivot(index="fold", columns="model", values="deviance")
print("2-D minus 1-D held-out deviance by fold:", (by_fold["2-D"] - by_fold["1-D"]).round(2).tolist())
