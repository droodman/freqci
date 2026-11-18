"""
Two-dimensional compensatory MIRT version of the fractional logit:

    E[raw_i] = g_b + (h_b - g_b) * Lambda(eta_i),   eta_i = alpha_b' c_m - d_b,

with alpha_b and c_m 2-vectors, g_b, h_b the chance floor and ceiling from Epoch's metadata (as in the
floored fractional logit of "My ECI betabinom.py"), and the Bernoulli quasi-likelihood on the raw score.
The 1-D fractional logit is the special case alpha_b = (a_b, 0): a_b (c_m - d_b/a_b).

Identification. The fit is unchanged by c -> A c + t, alpha -> A^{-T} alpha, d -> d - alpha'A^{-1} t for any
invertible 2x2 A and 2-vector t: 6 dimensions, against 2 in 1-D. During fitting they are fixed by pinning
both coordinates of three anchor models at their starting values (any three non-collinear points identify
an affine map). Results are then reported in a basis that does not depend on the anchors:

    whiten:  centre the models' coordinates and make their sample covariance the identity, so the two
             dimensions are uncorrelated across models and have equal spread;
    rotate:  dimension 1 is the direction in that space best correlated with the 1-D ECI; dimension 2 is
             orthogonal to it, signed so that benchmarks released earlier load more positively on it;
    scale:   both dimensions in units of the 1-D ECI's SD across models; dimension 1 shifted to the 1-D
             ECI's mean, dimension 2 centred at 0.

The angle of alpha_b in that basis says which mix of the two dimensions benchmark b measures, and |alpha_b|
its discrimination (logit per ECI-SD-scaled point).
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
from scipy.optimize import minimize
from scipy.special import expit

outdir = here / "output" / "mirt2"   # tables and arrays this script writes
outdir.mkdir(parents=True, exist_ok=True)


class MIRT2FracLogit:
    """Fractional logit with eta = alpha_b'c_m - d_b, 2-D alpha and c; three anchor models pinned."""

    def __init__(self, y, model_idx, bench_idx, n_models, n_benchmarks, floor=0.0, ceiling=1.0, anchors=(), anchor_values=None):
        self.y = np.asarray(y, dtype=float)
        self.m, self.b = np.asarray(model_idx), np.asarray(bench_idx)
        self.M, self.B = n_models, n_benchmarks
        self.g = np.broadcast_to(np.asarray(floor, dtype=float), self.y.shape)
        self.h = np.broadcast_to(np.asarray(ceiling, dtype=float), self.y.shape)
        self.anchors = list(anchors)
        self.anchor_values = np.asarray(anchor_values, dtype=float) if anchor_values is not None else np.zeros((0, 2))
        self.free_models = np.array([k for k in range(self.M) if k not in self.anchors])
        # free parameter vector: c (free models x 2), alpha (B x 2), d (B)
        self.nc = 2 * self.free_models.size
        self.k = self.nc + 3 * self.B
        # column index of each free model's coordinates, -1 for anchors
        pos = -np.ones(self.M, dtype=int)
        pos[self.free_models] = np.arange(self.free_models.size)
        self.cpos = pos

    def unpack(self, theta):
        C = np.empty((self.M, 2))
        C[self.free_models] = theta[: self.nc].reshape(-1, 2)
        if self.anchors:
            C[self.anchors] = self.anchor_values
        A = theta[self.nc : self.nc + 2 * self.B].reshape(-1, 2)
        d = theta[self.nc + 2 * self.B :]
        return C, A, d

    def pack(self, C, A, d):
        return np.concatenate([C[self.free_models].ravel(), A.ravel(), d])

    def eta(self, theta):
        C, A, d = self.unpack(theta)
        return np.sum(A[self.b] * C[self.m], axis=1) - d[self.b], C, A

    def mean(self, theta):
        e = self.eta(theta)[0]
        return self.g + (self.h - self.g) * expit(e)

    def _l(self, theta):
        e, C, A = self.eta(theta)
        q = np.clip(expit(e), 1e-15, 1 - 1e-15)
        p = self.g + (self.h - self.g) * q
        dp = (self.h - self.g) * q * (1 - q)
        dpp = dp * (1 - 2 * q)
        v = p * (1 - p)
        ratio = dp / v
        r = self.y - p
        l1 = r * ratio
        l2 = -dp * ratio + r * (dpp / v - ratio ** 2 * (1 - 2 * p))
        return e, C, A, p, l1, l2

    def loglike(self, theta):
        _, _, _, p, _, _ = self._l(theta)
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return np.sum(self.y * np.log(p) + (1 - self.y) * np.log(1 - p))

    def _jac_index(self):
        """For each observation, the parameter columns of d eta: c_m (2, or none for anchors), alpha_b (2), d_b (1)."""
        n = self.y.size
        cols = np.full((n, 5), -1)
        cp = self.cpos[self.m]
        free = cp >= 0
        cols[free, 0] = 2 * cp[free]
        cols[free, 1] = 2 * cp[free] + 1
        cols[:, 2] = self.nc + 2 * self.b
        cols[:, 3] = self.nc + 2 * self.b + 1
        cols[:, 4] = self.nc + 2 * self.B + self.b
        return cols

    def _jac_vals(self, C, A):
        return np.column_stack([A[self.b, 0], A[self.b, 1], C[self.m, 0], C[self.m, 1], -np.ones(self.y.size)])

    def score_obs(self, theta):
        _, C, A, _, l1, _ = self._l(theta)
        cols, vals = self._jac_index(), self._jac_vals(C, A)
        S = np.zeros((self.y.size, self.k))
        rows = np.repeat(np.arange(self.y.size), 5)
        ok = cols.ravel() >= 0
        S[rows[ok], cols.ravel()[ok]] = (l1[:, None] * vals).ravel()[ok]
        return S

    def grad(self, theta):
        _, C, A, _, l1, _ = self._l(theta)
        cols, vals = self._jac_index(), self._jac_vals(C, A)
        g = np.zeros(self.k)
        ok = cols >= 0
        np.add.at(g, cols[ok], (l1[:, None] * vals)[ok])
        return g

    def hessian(self, theta):
        """H = sum_i l2_i (d eta_i)(d eta_i)' + l1_i d2 eta_i; d2 eta / d c_mk d alpha_bk = 1."""
        _, C, A, _, l1, l2 = self._l(theta)
        cols, vals = self._jac_index(), self._jac_vals(C, A)
        H = np.zeros((self.k, self.k))
        for a in range(5):
            for b in range(5):
                ok = (cols[:, a] >= 0) & (cols[:, b] >= 0)
                np.add.at(H, (cols[ok, a], cols[ok, b]), l2[ok] * vals[ok, a] * vals[ok, b])
        for kdim in range(2):   # cross term between c_m,k and alpha_b,k
            ok = cols[:, kdim] >= 0
            np.add.at(H, (cols[ok, kdim], cols[ok, 2 + kdim]), l1[ok])
            np.add.at(H, (cols[ok, 2 + kdim], cols[ok, kdim]), l1[ok])
        return H

    def fit(self, start, maxiter=2000, gtol=1e-7):
        t0 = time.perf_counter()
        res = minimize(lambda t: -self.loglike(t), start, jac=lambda t: -self.grad(t), hess=lambda t: -self.hessian(t),
                       method="trust-exact", options=dict(maxiter=maxiter, gtol=gtol))
        res.seconds = time.perf_counter() - t0
        return res


def load_data():
    df = eci_data.load()   # raw scores from benchmark_data.zip, cells as in eci_benchmarks.csv
    return df


def fit_1d(df, myeci, start=None):
    """Floored fractional logit (1-D), returning the fitted result and its index-scale parameters."""
    X = pd.get_dummies(df[["model", "benchmark"]], columns=["model", "benchmark"], dtype=float)
    Z = pd.get_dummies(df["benchmark"], prefix="benchmark", dtype=float)
    fixed = {"model_Claude 3.5 Sonnet": 1.0, "model_GPT-5": 2.0}
    offset = sum(v * X.pop(k) for k, v in fixed.items())
    mod = myeci.HetFracLogit(df["raw"], X, Z, offset=offset, floor=df["floor"], ceiling=df["ceiling"])
    if start is None:
        fl = myeci.HetFracLogit(df["performance"], X, Z, offset=offset).fit(disp=False)
        start = fl.params
    res = mod.fit(start_params=start, disp=False)
    p = pd.concat([pd.Series(res.params, index=mod.exog_names), pd.Series(fixed)])
    return res, p


def start_from_1d(p1, models, benchmarks, df, mi, bi):
    """1-D fit as dimension 1; dimension 2 from the leading singular vectors of the logit-scale residuals."""
    theta = p1[[f"model_{m}" for m in models]].values
    a = np.exp(-p1[[f"lnsigma_benchmark_{b}" for b in benchmarks]].values)
    bb = p1[[f"benchmark_{b}" for b in benchmarks]].values
    d = -a * bb                                  # eta = a (theta + bb) = a theta - d
    eta = a[bi] * theta[mi] - d[bi]
    q = np.clip(expit(eta), 0.02, 0.98)
    pc = df["performance"].clip(0.02, 0.98).values
    R = np.zeros((len(models), len(benchmarks)))
    R[mi, bi] = (np.log(pc / (1 - pc)) - np.log(q / (1 - q)))
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    c2 = U[:, 0] * theta.std() / U[:, 0].std()   # same spread as dimension 1
    a2 = Vt[0] * s[0] * U[:, 0].std() / theta.std() * 0.5
    C = np.column_stack([theta, c2])
    A = np.column_stack([a, a2])
    return C, A, d


def normalize(C, A, d, eci1d, release):
    """Whiten, rotate to the 1-D ECI, scale to its SD (see module docstring). Returns S (models), A_new, d_new."""
    mu = C.mean(axis=0)
    L = np.linalg.cholesky(np.cov(C.T))
    W = np.linalg.inv(L).T                       # z = (c - mu) W has identity covariance
    Zm = (C - mu) @ W
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(Zm)), Zm]), eci1d, rcond=None)[0][1:]
    u = beta / np.linalg.norm(beta)
    R = np.column_stack([u, [-u[1], u[0]]])
    sd, m = eci1d.std(ddof=1), eci1d.mean()
    Mmap = W @ R * sd                            # s = (c - mu) M + k
    k = np.array([m, 0.0])
    A_new = (np.linalg.inv(Mmap) @ A.T).T        # eta = s . (M^-1 alpha) + const
    if np.corrcoef(release, A_new[:, 1])[0, 1] > 0:   # sign: earlier benchmarks load positively on dim 2
        Mmap[:, 1] *= -1
        A_new = (np.linalg.inv(Mmap) @ A.T).T
    S = (C - mu) @ Mmap + k
    d_new = d - A @ mu + A_new @ k
    return S, A_new, d_new


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("myeci", src / "My ECI.py")
    myeci = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(myeci)

    df = load_data()
    # core sample: a model with few scores cannot pin down two coordinates (the fit drifts along a
    # ridge on which such models' second coordinates run off), so keep models with at least
    # MIN_PER_MODEL benchmarks and benchmarks with at least MIN_PER_BENCH of those models, repeatedly
    MIN_PER_MODEL, MIN_PER_BENCH = 10, 10
    while True:
        n0 = len(df)
        df = df[df.groupby("model")["model"].transform("size") >= MIN_PER_MODEL]
        df = df[df.groupby("benchmark")["benchmark"].transform("size") >= MIN_PER_BENCH]
        if len(df) == n0:
            break
    df = df.reset_index(drop=True)
    print(f"core sample: {len(df)} scores, {df['model'].nunique()} models, {df['benchmark'].nunique()} benchmarks")
    models, benchmarks = sorted(df["model"].unique()), sorted(df["benchmark"].unique())
    mi = df["model"].map({m: k for k, m in enumerate(models)}).values
    bi = df["benchmark"].map({b: k for k, b in enumerate(benchmarks)}).values

    res1, p1 = fit_1d(df, myeci)
    S1 = 20 / (p1["model_GPT-5"] - p1["model_Claude 3.5 Sonnet"])
    eci1d = (p1[[f"model_{m}" for m in models]].values - p1["model_Claude 3.5 Sonnet"]) * S1 + 130
    print(f"1-D floored fractional logit: quasi-log-likelihood {res1.llf:.2f}, {len(res1.params)} parameters")

    C0, A0, d0 = start_from_1d(p1, models, benchmarks, df, mi, bi)
    # anchors: the three most-evaluated models, as far from collinear as possible in the starting values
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

    mod = MIRT2FracLogit(df["raw"], mi, bi, len(models), len(benchmarks), df["floor"].values, df["ceiling"].values,
                         anchors=anchors, anchor_values=C0[anchors])
    start = mod.pack(C0, A0, d0)
    res = mod.fit(start)
    print(f"2-D: quasi-log-likelihood {-res.fun:.2f}, {mod.k} parameters, {res.nit} iterations, {res.seconds:.1f} s, "
          f"max |grad| {np.abs(res.jac).max():.1e}, {res.message}")
    ev = np.linalg.eigvalsh(-mod.hessian(res.x))
    print(f"Hessian eigenvalues of the negative quasi-log-likelihood: min {ev.min():.2e}, max {ev.max():.2e}")

    C, A, d = mod.unpack(res.x)
    release = pd.to_datetime(df.groupby("benchmark")["benchmark_release_date"].first().reindex(benchmarks)).map(pd.Timestamp.toordinal).values
    S, An, dn = normalize(C, A, d, eci1d, release)
    a1d = np.exp(-p1[[f"lnsigma_benchmark_{b}" for b in benchmarks]].values) / S1
    sd = eci1d.std(ddof=1)

    bt = pd.DataFrame({
        "alpha1": An[:, 0], "alpha2": An[:, 1],
        "discrimination": np.hypot(An[:, 0], An[:, 1]),
        "angle_deg": np.degrees(np.arctan2(An[:, 1], An[:, 0])),
        "slope_1d": a1d,
        "difficulty_1d": (-p1[[f"benchmark_{b}" for b in benchmarks]].values - p1["model_Claude 3.5 Sonnet"]) * S1 + 130,
        "n_obs": df.groupby("benchmark").size().reindex(benchmarks).values,
        "release": df.groupby("benchmark")["benchmark_release_date"].first().reindex(benchmarks).values,
    }, index=pd.Index(benchmarks, name="benchmark"))
    mt = pd.DataFrame({"dim1": S[:, 0], "dim2": S[:, 1], "eci_1d": eci1d, "n_benchmarks": nb,
                       "date": df.groupby("model")["date"].first().reindex(models).values},
                      index=pd.Index(models, name="model"))
    bt.to_csv(outdir / "bench_tbl_mirt2.csv")
    mt.to_csv(outdir / "model_tbl_mirt2.csv")
    pd.set_option("display.width", 200)
    print(bt.sort_values("angle_deg").round(3).to_string())
    print(f"corr(dim1, 1-D ECI) across models: {np.corrcoef(S[:, 0], eci1d)[0, 1]:.3f}")
    print(f"corr(angle, 1-D difficulty): {np.corrcoef(bt['angle_deg'], bt['difficulty_1d'])[0, 1]:.2f}; "
          f"corr(log 2-D discrimination, 1-D difficulty): {np.corrcoef(np.log(bt['discrimination']), bt['difficulty_1d'])[0, 1]:.2f}")
    print("models furthest from zero on dimension 2:")
    print(mt.reindex(mt["dim2"].abs().sort_values(ascending=False).index).head(20).round(1).to_string())
    np.save(outdir / "mirt2_theta.npy", res.x)
