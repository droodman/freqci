"""
Two-dimensional fractional logit with the second model coordinate as a random effect:

    E[raw_i] = g_b + (h_b - g_b) Lambda(eta_i),   eta_i = a_b c_m + beta_b z_m - d_b,   z_m ~ N(0, 1).

c_m is a fixed effect as in the 1-D fit, pinned at Claude 3.5 Sonnet = 1, GPT-5 = 2. z_m is integrated
out on a grid, so the fit maximizes the marginal quasi-likelihood
    sum_m log  int exp( sum_{i in m} w_b ql_i(z) ) phi(z) dz.
Integrating out z is what keeps the fit from collapsing: with z_m as free parameters a penalty on them
can always be lowered by shrinking z and inflating beta, which leaves the fit unchanged.

Normalizations: z has mean 0 and variance 1 (location and scale of dimension 2); beta = 0 for GPQA diamond
(adding k z_m to c_m and subtracting k a_b from beta_b otherwise leaves the fit unchanged).

Weights. Integrating treats the quasi-likelihood as a likelihood, so its curvature must match the scores'
actual precision, or the posterior of z is far too wide and the shrinkage too strong. Each benchmark's terms
are weighted by w_b = sum p(1-p)(1-h) / sum e^2 from the 1-D floored fit, the residual-implied trial count
used for the two-stage floored fractional logit in "My ECI betabinom.py". The 1-D comparison uses the same weights.

Sample: models with >= 10 benchmarks and benchmarks with >= 10 of those models, applied repeatedly.
Cross-validation as in mirt2_cv.py: five folds, each model's scores dealt round-robin.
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
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

outdir = here / "output" / "mirt2"   # tables and arrays this script writes
outdir.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("myeci", src / "My ECI.py")
myeci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(myeci)

ZGRID = np.linspace(-6, 6, 241)
LOGW = -0.5 * ZGRID ** 2 - 0.5 * np.log(2 * np.pi) + np.log(ZGRID[1] - ZGRID[0])   # log of phi(z) dz
FIXED = {"Claude 3.5 Sonnet": 1.0, "GPT-5": 2.0}
NORM_BENCH = "GPQA diamond"


class RE2FracLogit:
    def __init__(self, y, mi, bi, models, benchmarks, g, h, w):
        self.y, self.mi, self.bi, self.g, self.h = (np.asarray(v) for v in (y, mi, bi, g, h))
        self.w = np.asarray(w, dtype=float)                       # per observation (benchmark weight)
        self.M, self.B = len(models), len(benchmarks)
        self.fixed_idx = np.array([models.index(m) for m in FIXED])
        self.fixed_val = np.array(list(FIXED.values()))
        self.free_c = np.setdiff1d(np.arange(self.M), self.fixed_idx)
        self.nb = benchmarks.index(NORM_BENCH)
        self.free_beta = np.setdiff1d(np.arange(self.B), [self.nb])
        self.nc, self.k = self.free_c.size, self.free_c.size + 3 * self.B - 1
        self.Ind = np.zeros((self.M, self.y.size))
        self.Ind[self.mi, np.arange(self.y.size)] = 1.0           # model-by-observation indicator

    def unpack(self, th):
        c = np.empty(self.M)
        c[self.free_c], c[self.fixed_idx] = th[: self.nc], self.fixed_val
        a = th[self.nc : self.nc + self.B]
        beta = np.zeros(self.B)
        beta[self.free_beta] = th[self.nc + self.B : self.nc + 2 * self.B - 1]
        d = th[self.nc + 2 * self.B - 1 :]
        return c, a, beta, d

    def pack(self, c, a, beta, d):
        return np.concatenate([c[self.free_c], a, beta[self.free_beta], d])

    def _grid(self, th):
        c, a, beta, d = self.unpack(th)
        eta = (a[self.bi] * c[self.mi] - d[self.bi])[:, None] + beta[self.bi][:, None] * ZGRID[None, :]
        q = np.clip(expit(eta), 1e-12, 1 - 1e-12)
        g, h = self.g[:, None], self.h[:, None]
        p = g + (h - g) * q
        y = self.y[:, None]
        ll = self.w[:, None] * (y * np.log(p) + (1 - y) * np.log(1 - p))
        l1 = self.w[:, None] * (y - p) / (p * (1 - p)) * (h - g) * q * (1 - q)       # d ll / d eta
        S = self.Ind @ ll + LOGW[None, :]                        # models x grid
        lm = logsumexp(S, axis=1)
        post = np.exp(S - lm[:, None])                           # posterior weights of z for each model
        return c, a, beta, d, p, l1, lm, post

    def negll(self, th):
        return -self._grid(th)[6].sum()

    def negll_grad(self, th):
        c, a, beta, d, p, l1, lm, post = self._grid(th)
        pi = post[self.mi]                                       # obs x grid
        u = np.sum(pi * l1, axis=1)                              # E_post[l1]
        v = np.sum(pi * l1 * ZGRID[None, :], axis=1)             # E_post[l1 z]
        gc = np.bincount(self.mi, u * a[self.bi], self.M)
        ga = np.bincount(self.bi, u * c[self.mi], self.B)
        gb = np.bincount(self.bi, v, self.B)
        gd = -np.bincount(self.bi, u, self.B)
        grad = np.concatenate([gc[self.free_c], ga, gb[self.free_beta], gd])
        return -lm.sum(), -grad

    def fit(self, start, maxiter=20000):
        t0 = time.perf_counter()
        r = minimize(self.negll_grad, start, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, maxfun=4 * maxiter, gtol=1e-8, ftol=1e-15, maxcor=50))
        r.seconds = time.perf_counter() - t0
        return r

    def posterior(self, th):
        post = self._grid(th)[7]
        zbar = post @ ZGRID
        zsd = np.sqrt(np.maximum(post @ ZGRID ** 2 - zbar ** 2, 0))
        return post, zbar, zsd

    def predict(self, th, mi, bi, g, h):
        """Posterior-mean prediction of the raw score for (model, benchmark) pairs, from this fit's data."""
        c, a, beta, d = self.unpack(th)
        post = self.posterior(th)[0]
        eta = (a[bi] * c[mi] - d[bi])[:, None] + beta[bi][:, None] * ZGRID[None, :]
        p = g[:, None] + (h - g)[:, None] * expit(eta)
        return np.sum(post[mi] * p, axis=1)


def core(df, k=10):
    while True:
        n0 = len(df)
        df = df[df.groupby("model")["model"].transform("size") >= k]
        df = df[df.groupby("benchmark")["benchmark"].transform("size") >= k]
        if len(df) == n0:
            return df.reset_index(drop=True)


def fit_1d(df, models, benchmarks, weights=None, start=None):
    X = pd.get_dummies(df[["model", "benchmark"]], columns=["model", "benchmark"], dtype=float)
    X = X.reindex(columns=[f"model_{m}" for m in models] + [f"benchmark_{b}" for b in benchmarks], fill_value=0.0)
    Z = pd.get_dummies(df["benchmark"], prefix="benchmark", dtype=float).reindex(columns=[f"benchmark_{b}" for b in benchmarks], fill_value=0.0)
    fixed = {f"model_{m}": v for m, v in FIXED.items()}
    offset = sum(v * X.pop(k) for k, v in fixed.items())
    mod = myeci.HetFracLogit(df["raw"], X, Z, offset=offset, floor=df["floor"], ceiling=df["ceiling"], weights=weights)
    if start is None:
        start = myeci.HetFracLogit(df["performance"], X, Z, offset=offset).fit(disp=False).params
    res = mod.fit(start_params=start, disp=False)
    p = pd.concat([pd.Series(res.params, index=mod.exog_names), pd.Series(fixed)])
    return res, mod, p


def resid_weights(res, mod, df):
    """Residual-implied trial count per benchmark, sum p(1-p)(1-h) / sum e^2 (as in "My ECI betabinom.py")."""
    p = mod._mean(res.params)[2]
    lev = mod.leverage(res.params)
    t = pd.DataFrame({"b": df["benchmark"].values, "pq": p * (1 - p) * (1 - lev), "e2": (df["raw"].values - p) ** 2}).groupby("b")
    return t["pq"].sum() / t["e2"].sum()


def params_1d(p, models, benchmarks):
    th = p[[f"model_{m}" for m in models]].values
    bb = p[[f"benchmark_{b}" for b in benchmarks]].values
    a = np.exp(-p[[f"lnsigma_benchmark_{b}" for b in benchmarks]].values)
    return th, a, -a * bb                                       # eta = a th - d


def start_2d(p1, models, benchmarks, df, mi, bi, mod):
    c, a, d = params_1d(p1, models, benchmarks)
    eta = a[bi] * c[mi] - d[bi]
    q = np.clip(expit(eta), 0.02, 0.98)
    pc = df["performance"].clip(0.02, 0.98).values
    R = np.zeros((len(models), len(benchmarks)))
    R[mi, bi] = np.log(pc / (1 - pc)) - np.log(q / (1 - q))
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    beta = Vt[0] * s[0] * U[:, 0].std()
    beta -= beta[benchmarks.index(NORM_BENCH)] / a[benchmarks.index(NORM_BENCH)] * a   # GPQA normalization
    return mod.pack(c, a, beta, d)


def qdev(t, q):
    q = np.clip(q, 1e-9, 1 - 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * (np.where(t > 0, t * np.log(t / q), 0) + np.where(t < 1, (1 - t) * np.log((1 - t) / (1 - q)), 0))


if __name__ == "__main__":
    df = eci_data.load()   # raw scores from benchmark_data.zip, cells as in eci_benchmarks.csv
    df = core(df)
    models, benchmarks = sorted(df["model"].unique()), sorted(df["benchmark"].unique())
    mi = df["model"].map({m: k for k, m in enumerate(models)}).values
    bi = df["benchmark"].map({b: k for k, b in enumerate(benchmarks)}).values
    g, h, y = df["floor"].values, df["ceiling"].values, df["raw"].values
    print(f"core sample: {len(df)} scores, {len(models)} models, {len(benchmarks)} benchmarks")

    # ------------------------------------------------------------ full core sample
    r0, m0, p0 = fit_1d(df, models, benchmarks)
    wb = resid_weights(r0, m0, df)
    w = df["benchmark"].map(wb).values
    r1, m1, p1 = fit_1d(df, models, benchmarks, weights=w, start=r0.params)
    mod = RE2FracLogit(y, mi, bi, models, benchmarks, g, h, w)
    th0 = start_2d(p1, models, benchmarks, df, mi, bi, mod)
    res = mod.fit(th0)
    print(f"1-D weighted quasi-log-likelihood {r1.llf:.2f} ({len(r1.params)} parameters); "
          f"2-D marginal {-res.fun:.2f} ({mod.k} parameters); {res.nit} iterations, {res.seconds:.1f} s, "
          f"max |grad| {np.abs(res.jac).max():.1e}, {res.message}")

    c, a, beta, d = mod.unpack(res.x)
    post, zbar, zsd = mod.posterior(res.x)
    S1 = 20 / (FIXED["GPT-5"] - FIXED["Claude 3.5 Sonnet"])
    c1d, a1d, _ = params_1d(p1, models, benchmarks)
    bt = pd.DataFrame({"a_per_eci": a / S1, "beta_per_sd": beta, "a_1d_per_eci": a1d / S1,
                       "weight": wb.reindex(benchmarks).values,
                       "n_obs": df.groupby("benchmark").size().reindex(benchmarks).values}, index=pd.Index(benchmarks, name="benchmark"))
    # beta in ECI-equivalent points: how many ECI points a 1-SD move on dimension 2 is worth on this benchmark
    bt["beta_in_eci_pts"] = bt["beta_per_sd"] / bt["a_per_eci"]
    mt = pd.DataFrame({"eci_dim1": (c - 1) * S1 + 130, "eci_1d": (c1d - 1) * S1 + 130, "z_mean": zbar, "z_sd": zsd,
                       "n_benchmarks": df.groupby("model").size().reindex(models).values},
                      index=pd.Index(models, name="model"))
    bt.to_csv(outdir / "bench_tbl_mirt2_re.csv")
    mt.to_csv(outdir / "model_tbl_mirt2_re.csv")
    pd.set_option("display.width", 200)
    print(bt.sort_values("beta_in_eci_pts").round(3).to_string())
    print(f"posterior SD of z: median {np.median(zsd):.2f}, range {zsd.min():.2f}-{zsd.max():.2f} (prior SD 1)")
    print(mt.sort_values("z_mean").round(2).iloc[np.r_[0:12, -12:0]].to_string())

    # ------------------------------------------------------------ cross-validation
    rng = np.random.default_rng(20261113)
    fold = np.empty(len(df), dtype=int)
    off = rng.integers(5)
    for _, rows in df.groupby("model").indices.items():
        rows = rng.permutation(rows)
        fold[rows] = (np.arange(len(rows)) + off) % 5
        off = (off + len(rows)) % 5
    out = []
    t = df["performance"].values
    for k in range(5):
        te, tr = np.where(fold == k)[0], np.where(fold != k)[0]
        dtr = df.iloc[tr].reset_index(drop=True)
        q0, mq0, pq0 = fit_1d(dtr, models, benchmarks, start=r0.params)
        wk = resid_weights(q0, mq0, dtr)
        wtr = dtr["benchmark"].map(wk).values
        q1, _, pq1 = fit_1d(dtr, models, benchmarks, weights=wtr, start=q0.params)
        mk = RE2FracLogit(y[tr], mi[tr], bi[tr], models, benchmarks, g[tr], h[tr], wtr)
        rk = mk.fit(res.x)
        preds = {}
        for name, pp in (("1-D unweighted", pq0), ("1-D weighted", pq1)):
            cc, aa, dd = params_1d(pp, models, benchmarks)
            preds[name] = g[te] + (h[te] - g[te]) * expit(aa[bi[te]] * cc[mi[te]] - dd[bi[te]])
        preds["2-D random effect"] = mk.predict(rk.x, mi[te], bi[te], g[te], h[te])
        for name, p in preds.items():
            qc = (p - g[te]) / (h[te] - g[te])
            out.append(dict(fold=k, fit=name, n=len(te), deviance=qdev(t[te], qc).sum(), sq_err=((t[te] - qc) ** 2).sum()))
        print(f"fold {k}: 2-D {rk.nit} iterations, max |grad| {np.abs(rk.jac).max():.1e}; "
              + ", ".join(f"{o['fit']} {o['deviance']:.2f}" for o in out[-3:]), flush=True)
    cv = pd.DataFrame(out)
    tot = cv.groupby("fit")[["n", "deviance", "sq_err"]].sum()
    tot["rmse"] = np.sqrt(tot["sq_err"] / tot["n"])
    print(tot.round(4))
    piv = cv.pivot(index="fold", columns="fit", values="deviance")
    print("2-D minus 1-D weighted, held-out deviance by fold:", (piv["2-D random effect"] - piv["1-D weighted"]).round(2).tolist())
    cv.to_csv(outdir / "mirt2_re_cv.csv", index=False)
