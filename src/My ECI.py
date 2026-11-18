"""
Python equivalent of the Stata lines

    import delimited "https://epoch.ai/data/eci_benchmarks.csv", clear
    egen _model_id = group(model), label
    egen _benchmark_id = group(benchmark), label
    constraint 1 [performance]`="Claude 3.5 Sonnet":_model_id'._model_id=1
    constraint 2 [performance]`=            "GPT-5":_model_id'._model_id=2
    fracreg probit performance ibn._*_id, het(ibn._benchmark_id) constr(1 2) nocons coll

but with a logit instead of a probit link.

Model (quasi-ML, Bernoulli log-likelihood on fractional y in [0, 1]):

    E[y | x, z] = Lambda( x'b / exp(z'g) )

where x = dummies for every model and every benchmark (no constant) and z = dummies for
every benchmark, exactly as Stata's ibn. and het() specify. Without the constraints the
parameters are not identified: the model dummies and the benchmark dummies both sum to
one (location), and scaling every b by c while adding log c to every g leaves the fit
unchanged (scale). Fixing two model coefficients pins down both. A coefficient fixed at a
constant is just a known term in the linear index, so the two anchor columns are moved
out of x into an offset and the remaining parameters are estimated freely; the fixed
coefficients then have zero variance, as in Stata's constrained e(V).
Standard errors are robust (sandwich), which is Stata's default for fracreg.

Unbounded scores (ELO-type benchmarks, flagged by `unbounded`) enter through the normal linear
model on the same index, y = x'b / exp(z'g) + e with e ~ N(0, omega^2), and a single lnomega
parameter shared by all such observations. The normal is a linear exponential family for any
fixed omega, so the estimator stays a quasi-ML estimator in the sense of Gourieroux, Monfort and
Trognon (1984), consistent if the mean is right. omega is a nuisance parameter; it sets the weight
of the unbounded scores relative to the bounded ones, whose Bernoulli variance p(1-p) is not
estimated. Passing `omega` fixes it instead, for when weights already carry the variance of the
unbounded scores.

Optional observation weights multiply each log-likelihood term. The estimator stays consistent for
any fixed or separately estimated weights; weights of N_k on the bounded scores (count / N_k on an
integer grid) give the binomial likelihood, and weights from a first-stage fit's residuals give
quasi-generalized PML.
"""

import http.client
import time
import urllib.request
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
import statsmodels.api as sm
from scipy.stats import norm
from scipy.special import expit
from statsmodels.base.model import GenericLikelihoodModel

from fraclogit import set_statsmodels_cov


class HetFracLogit(GenericLikelihoodModel):
    """Fractional logit with multiplicative heteroskedasticity, like fracreg ..., het()."""

    def __init__(self, endog, exog, exog_scale, offset=None, floor=0.0, ceiling=1.0, unbounded=None, weights=None, omega=None, **kwargs):
        super().__init__(endog, exog, **kwargs)
        self.weights = np.ones(self.endog.shape[0]) if weights is None else np.asarray(weights, dtype=float)
        self.exog_scale = np.asarray(exog_scale, dtype=float)
        # known part of the mean index x'b, e.g. coefficients constrained to fixed values
        self.offset = np.zeros(self.endog.shape[0]) if offset is None else np.asarray(offset, dtype=float)
        # observations whose score is unbounded: normal linear model E[y] = eta instead of the logit curve
        self.unbounded = np.zeros(self.endog.shape[0], dtype=bool) if unbounded is None else np.asarray(unbounded, dtype=bool)
        # chance floor and ceiling of the raw score:  E[y] = floor + (ceiling - floor) * Lambda(eta),
        # the fixed-guessing 3PL. The defaults (0, 1) give the plain 2PL on chance-corrected scores.
        self.floor = np.broadcast_to(np.asarray(floor, dtype=float), self.endog.shape).copy()
        self.ceiling = np.broadcast_to(np.asarray(ceiling, dtype=float), self.endog.shape).copy()
        self.floor[self.unbounded], self.ceiling[self.unbounded] = 0.0, 1.0   # unused there; keeps the logit terms finite
        self.k_mean = self.exog.shape[1]
        self.k_scale = self.exog_scale.shape[1]
        self.omega = omega                     # fixed omega; None: estimated as lnomega
        self.k_omega = int(self.unbounded.any() and omega is None)
        scale_names = [f"lnsigma_{c}" for c in getattr(exog_scale, "columns", range(self.k_scale))]
        self.exog_names.extend(scale_names + ["lnomega"] * self.k_omega)  # so params get labelled in the summary
        self.k_extra = self.k_scale + self.k_omega
        self.df_model = self.k_mean - self.k_constant  # statsmodels counts the scale params via k_extra
        self.df_resid = self.endog.shape[0] - self.k_mean - self.k_extra

    def _split(self, params):
        return params[: self.k_mean], params[self.k_mean : self.k_mean + self.k_scale]

    def _omega2(self, params):
        if self.k_omega:
            return np.exp(2.0 * params[-1])
        return 1.0 if self.omega is None else self.omega ** 2

    def _eta(self, params):
        b, g = self._split(params)
        sigma = np.exp(self.exog_scale @ g)
        return (self.exog @ b + self.offset) / sigma, sigma

    def _mean(self, params):
        """eta, sigma, the mean p = g + (c - g) q with q = Lambda(eta), and dp/deta, d2p/deta2."""
        eta, sigma = self._eta(params)
        q = np.clip(expit(eta), 1e-15, 1 - 1e-15)
        g, c = self.floor, self.ceiling
        p = g + (c - g) * q
        dp = (c - g) * q * (1.0 - q)
        dpp = dp * (1.0 - 2.0 * q)
        return eta, sigma, p, dp, dpp

    def loglikeobs(self, params):
        eta, _ = self._eta(params)
        y, g, c = self.endog, self.floor, self.ceiling
        q = expit(eta)
        # y*log(p) + (1-y)*log(1-p), written stably where p or 1-p can underflow (floor 0, ceiling 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.where(g > 0, np.log(g + (c - g) * q), np.log(c) - np.logaddexp(0.0, -eta))
            log1mp = np.where(c < 1, np.log(1.0 - g - (c - g) * q), np.log(1.0 - g) - np.logaddexp(0.0, eta))
        omega2 = self._omega2(params)
        normal = -0.5 * (np.log(2.0 * np.pi * omega2) + (y - eta) ** 2 / omega2)
        return self.weights * np.where(self.unbounded, normal, y * logp + (1.0 - y) * log1mp)

    def _dl_deta(self, params):
        """First and second derivatives of each observation's log-likelihood with respect to eta."""
        eta, sigma, p, dp, dpp = self._mean(params)
        v = p * (1.0 - p)
        ratio = dp / v                                   # = 1 exactly for floor 0, ceiling 1
        r = self.endog - p
        l1 = r * ratio
        l2 = -dp * ratio + r * (dpp / v - ratio ** 2 * (1.0 - 2.0 * p))
        omega2 = self._omega2(params)                    # normal: l1 = (y - eta)/omega^2, l2 = -1/omega^2
        l1 = np.where(self.unbounded, (self.endog - eta) / omega2, l1)
        l2 = np.where(self.unbounded, -1.0 / omega2, l2)
        return eta, sigma, self.weights * l1, self.weights * l2

    def score_obs(self, params):
        eta, sigma, l1, _ = self._dl_deta(params)
        d_mean = self.exog / sigma[:, None]
        d_scale = -eta[:, None] * self.exog_scale
        s = l1[:, None] * np.hstack([d_mean, d_scale])
        if self.k_omega:   # d/d lnomega of the normal terms: (y - eta)^2/omega^2 - 1
            d_omega = self.weights * np.where(self.unbounded, (self.endog - eta) ** 2 / self._omega2(params) - 1.0, 0.0)
            s = np.hstack([s, d_omega[:, None]])
        return s

    def score(self, params):
        return self.score_obs(params).sum(axis=0)

    def hessian(self, params):
        # With eta = (x'b + offset) / exp(z'g):  d eta/db = x/sigma,  d eta/dg = -eta z,
        # d2 eta/db dg' = -(x/sigma) z',  d2 eta/dg dg' = eta z z',  d2 eta/db db' = 0.
        # H = sum_i [ l2_i (d eta)(d eta)' + l1_i d2 eta ],  l1 = y - p and l2 = -p(1-p) without floors.
        # The normal terms fit the same formula with their own l1, l2; lnomega adds a row and column:
        # d2/d eta d lnomega = -2 (y - eta)/omega^2,  d2/d lnomega2 = -2 (y - eta)^2/omega^2.
        eta, sigma, l1, l2 = self._dl_deta(params)
        Xs = self.exog / sigma[:, None]
        Z = self.exog_scale
        D = np.hstack([Xs, -eta[:, None] * Z])
        k = self.k_mean + self.k_scale
        H = np.zeros((params.size, params.size))
        H[:k, :k] = (D * l2[:, None]).T @ D
        H_bg = -(Xs * l1[:, None]).T @ Z
        H[: self.k_mean, self.k_mean : k] += H_bg
        H[self.k_mean : k, : self.k_mean] += H_bg.T
        H[self.k_mean : k, self.k_mean : k] += (Z * (l1 * eta)[:, None]).T @ Z
        if self.k_omega:
            r = np.where(self.unbounded, self.endog - eta, 0.0)
            w, omega2 = self.weights, self._omega2(params)
            H[:k, -1] = H[-1, :k] = D.T @ (-2.0 * w * r / omega2)
            H[-1, -1] = -2.0 * np.sum(w * r ** 2) / omega2
        return H

    def leverage(self, params):
        """Diagonal of the hat matrix: h_i = -l2_i d_i' I^-1 d_i, with d_i = d eta_i / d(b, g), l2_i the
        expected second derivative of observation i's quasi-log-likelihood in eta_i, and
        I = -sum_i l2_i d_i d_i' the expected information. The h_i sum to the number of mean and scale
        parameters, and E[(y_i - p_i)^2] ~ Var(y_i) (1 - h_i)."""
        eta, sigma, p, dp, _ = self._mean(params)
        l2 = -self.weights * np.where(self.unbounded, 1.0 / self._omega2(params), dp ** 2 / (p * (1.0 - p)))
        D = np.hstack([self.exog / sigma[:, None], -eta[:, None] * self.exog_scale])
        Q = np.linalg.qr(D * np.sqrt(-l2)[:, None])[0]
        return (Q ** 2).sum(axis=1)

    def fit(self, start_params=None, maxiter=1000, gtol=1e-8, cov_type="HC0", groups=None, disp=True, **kwargs):
        """cov_type: "HC0" (default), "cluster" with `groups` (one label per observation), or "nonrobust"."""
        if start_params is None and self.unbounded.any():
            raise ValueError("starting values are required when some scores are unbounded")
        if start_params is None:
            # Start the mean equation at the plain fractional logit (a Binomial GLM) and
            # the variance equation at zero.
            glm = sm.GLM(self.endog, self.exog, family=sm.families.Binomial(), offset=self.offset).fit()
            start_params = np.concatenate([glm.params, np.zeros(self.k_scale)])
        # Newton's method with the analytic Hessian and a trust region (SciPy's
        # trust-exact), which safeguards the step like Stata's ml does with step halving.
        # statsmodels' own "newton" takes unguarded full steps and diverges on this problem.
        # SciPy's default gtol is loose enough to stop short of the optimum, so tighten it.
        # The covariance is computed afterwards from a Cholesky inverse of the Hessian (set_statsmodels_cov).
        res = super().fit(
            start_params=start_params,
            method="minimize",
            min_method="trust-exact",
            maxiter=maxiter,
            gtol=gtol,
            cov_type="nonrobust",
            skip_hessian=True,
            disp=disp,
            **kwargs,
        )
        return set_statsmodels_cov(res, cov_type, groups)


if __name__ == "__main__":
    outdir = here / "output" / "fraclogit"   # tables and arrays this script writes
    outdir.mkdir(parents=True, exist_ok=True)

    def read_csv(name, attempts=3):
        """Epoch's data file from data/, downloaded there from epoch.ai first if it is missing.
        epoch.ai sometimes drops a connection without answering, so the download is retried."""
        path = here / "data" / name
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            for attempt in range(1, attempts + 1):
                try:
                    with urllib.request.urlopen(f"https://epoch.ai/data/{name}", timeout=60) as response:
                        path.write_bytes(response.read())
                    break
                except (OSError, http.client.HTTPException) as e:
                    if attempt == attempts:
                        raise
                    print(f"download of {name} failed ({e}); retrying")
                    time.sleep(2)
        return pd.read_csv(path)

    df = eci_data.load()  # Epoch's eci_benchmarks.csv cells, rebuilt from the raw scores in benchmark_data.zip

    # ibn._*_id, nocons: dummies for every model and every benchmark, no constant
    X = pd.get_dummies(df[["model", "benchmark"]], columns=["model", "benchmark"], dtype=float)

    # het(ibn._benchmark_id): dummies for every benchmark in the log-scale equation
    Z = pd.get_dummies(df["benchmark"], prefix="benchmark", dtype=float)

    # constraints 1 and 2: fix two model coefficients, which pins down location and scale.
    # The values are arbitrary because results will be rescaled; 1 and 2 mesh with the
    # starting values (lnsigma = 0), easing estimation.
    fixed = {"model_Claude 3.5 Sonnet": 1.0, "model_GPT-5": 2.0}  # could use 130 & 150, but doesn't mesh with current starting values and hurts convergence
    offset = sum(value * X.pop(name) for name, value in fixed.items())  # moves those columns out of X

    t0 = time.perf_counter()
    res = HetFracLogit(df["performance"], X, Z, offset=offset).fit()
    fit_seconds = time.perf_counter() - t0
    print(res.summary())
    print(f"fitting took {fit_seconds:.2f} seconds")
    print("max |score| at optimum:", np.abs(res.model.score(res.params)).max())

    # ------------------------------------------------------------------ extract results
    # Stata's e(b) and e(V) carry the constrained coefficients at their fixed values with
    # 0 variance; reproduce that so every model and benchmark gets a value.
    names = res.model.exog_names
    params = pd.concat([pd.Series(res.params, index=names), pd.Series(fixed)])
    V = pd.DataFrame(np.asarray(res.cov_params()), index=names, columns=names)
    V = V.reindex(index=params.index, columns=params.index, fill_value=0.0)

    def coefs_by_level(prefix, levels):
        names = [f"{prefix}{lvl}" for lvl in levels]
        return params[names].set_axis(levels), pd.Series(np.diag(V.loc[names, names]), index=levels)

    models = sorted(df["model"].unique())  # pd.get_dummies levels are sorted, like egen group
    benchmarks = sorted(df["benchmark"].unique())

    myeci, myeci_V = coefs_by_level("model_", models)
    z = norm.ppf(1 - (1 - 0.90) / 2)  # 90% confidence interval
    myeci_lo = myeci - z * np.sqrt(myeci_V)
    myeci_hi = myeci + z * np.sqrt(myeci_V)

    myedi, _ = coefs_by_level("benchmark_", benchmarks)
    myedi = -myedi  # negate difficulties to follow the sign convention

    # fracreg divides by the scale parameters rather than multiplying as in the standard
    # IRT 2PL, and parameterizes them in logs
    lnsigma, _ = coefs_by_level("lnsigma_benchmark_", benchmarks)
    myslope = np.exp(-lnsigma)

    # ------------------------------------------------------------------ rescale
    lower_anchor = myeci["Claude 3.5 Sonnet"]  # = 1 and 2 by construction
    upper_anchor = myeci["GPT-5"]
    S = (150 - 130) / (upper_anchor - lower_anchor)
    rescale = lambda x: (x - lower_anchor) * S + 130
    myeci, myeci_lo, myeci_hi, myedi = map(rescale, (myeci, myeci_lo, myeci_hi, myedi))
    myslope = myslope / S

    # ------------------------------------------------------------------ my results, by model and by benchmark
    my_models = (
        df.assign(releasedate=pd.to_datetime(df["date"], format="%Y-%m-%d"))
        .groupby("model", sort=True)[["releasedate"]]
        .first()
        .assign(myeci=myeci, myeci_lo=myeci_lo, myeci_hi=myeci_hi)
    )
    my_models["myciwidth"] = my_models["myeci_hi"] - my_models["myeci_lo"]
    my_benchs = pd.DataFrame({"myedi": myedi, "myslope": myslope}, index=sorted(df["benchmark"].unique()))
    my_benchs.index.name = "benchmark"

    # ------------------------------------------------------------------ scatter plots
    BLUE, KELLY_GREEN, GRAY = "#2a78d6", "#4cbb17", "#c8c7c1"
    plt.rcParams["font.family"] = "LM Roman 10"
    figdir = here / "output" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    def square_axes(ax, lo, hi, step, xlabel, ylabel):
        """aspect(1) with matching axis ranges and ticks, plus a 45-degree reference line."""
        ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, zorder=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks(np.arange(lo, hi + step / 2, step))
        ax.set_yticks(np.arange(lo, hi + step / 2, step))
        ax.set_aspect("equal")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(color=GRAY, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(my_models["releasedate"], my_models["myeci"], s=16, color=BLUE, edgecolor="white", lw=0.5)
    ax.set_xlabel("release date")
    ax.set_ylabel("Fractional logit ECI")
    ax.grid(color=GRAY, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figdir / "eci_vs_releasedate.png", dpi=150, bbox_inches="tight")

    # ------------------------------------------------------------------ compare with other estimates
    # Each comparison set is a pair of files in data/: scores by model, with columns Model, eci,
    # eci_ci_low, eci_ci_high; and scores by benchmark, with (after the renames given here)
    # benchmark_name, edi, estimated_slope_scaled. The label goes into the figure file names.
    comparisons = {
        "public": ("eci_scores.csv", "edi_scores.csv", {}),  # Epoch's published scores: the Bayesian ECI
        "freq_2026-10-13": ("eci_scores 2026-10-13.csv", "edi_scores 2026-10-13.csv", {}),  # the earlier frequentist ECI
    }

    for label, (eci_file, edi_file, edi_renames) in comparisons.items():
        other_eci = read_csv(eci_file)
        other_edi = read_csv(edi_file).rename(columns=edi_renames)

        model_tbl = my_models.merge(other_eci[["Model", "eci", "eci_ci_low", "eci_ci_high"]],
                                    left_index=True, right_on="Model", how="left")
        model_tbl["ciwidth"] = model_tbl["eci_ci_high"] - model_tbl["eci_ci_low"]
        model_tbl.to_csv(outdir / f"model_tbl_{label}.csv", index=False)

        bench_tbl = my_benchs.merge(other_edi[["benchmark_name", "edi", "estimated_slope_scaled"]],
                                    left_index=True, right_on="benchmark_name", how="left")

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.hlines(model_tbl["myeci"], model_tbl["eci_ci_low"], model_tbl["eci_ci_high"], color=KELLY_GREEN, lw=1, label=f"{label} 90% CI")
        ax.vlines(model_tbl["eci"], model_tbl["myeci_lo"], model_tbl["myeci_hi"], color=BLUE, lw=1, label="Fractional logit 90% CI")
        ax.scatter(model_tbl["eci"], model_tbl["myeci"], s=8, color=KELLY_GREEN, zorder=3)
        square_axes(ax, 0, 180, 20, f"ECI ({label})", "Fractional logit ECI")
        ax.legend(frameon=False, loc="upper left")
        fig.savefig(figdir / f"eci_check_{label}.png", dpi=150, bbox_inches="tight")

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(model_tbl["ciwidth"], model_tbl["myciwidth"], s=16, color=BLUE, edgecolor="white", lw=0.5)
        square_axes(ax, 0, 60, 10, f"ECI CI width ({label})", "my ECI CI width")
        fig.savefig(figdir / f"eci_ci_check_{label}.png", dpi=150, bbox_inches="tight")

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(bench_tbl["edi"], bench_tbl["myedi"], s=16, color=BLUE, edgecolor="white", lw=0.5)
        square_axes(ax, 0, 200, 50, f"EDI ({label})", "my EDI")
        fig.savefig(figdir / f"edi_check_{label}.png", dpi=150, bbox_inches="tight")

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(bench_tbl["estimated_slope_scaled"], bench_tbl["myslope"], s=16, color=BLUE, edgecolor="white", lw=0.5)
        square_axes(ax, 0, 0.3, 0.1, f"estimated slope, scaled ({label})", "my slope")
        fig.savefig(figdir / f"myslope_check_{label}.png", dpi=150, bbox_inches="tight")

    plt.show()
