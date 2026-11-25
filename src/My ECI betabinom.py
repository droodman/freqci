"""
Beta-binomial ECI estimator: the 2PL mean function of "My ECI.py" with a proper likelihood for
the scores.

Each score is treated as a count of successes out of N_k trials on benchmark k (questions times
repeated runs where the reported score averages over runs). On the raw score scale, with chance
floor g_k and ceiling c_k from Epoch's benchmark metadata, the mean is

    p_i = g_k + (c_k - g_k) * Lambda( (x_i'b + offset_i) / exp(z_i'g) ),

the same curve the fractional logit fits to the corrected score (p - g)/(c - g). Given p_i, the
count C_i = N_k * raw_i is beta-binomial with mean p_i and intra-benchmark correlation rho_k:

    A_i = p_i * phi_k,   B_i = (1 - p_i) * phi_k,   phi_k = (1 - rho_k)/rho_k,
    log Pr(C_i) = lgamma(C_i + A_i) + lgamma(N_k - C_i + B_i) - lgamma(N_k + A_i + B_i)
                  - lgamma(A_i) - lgamma(B_i) + lgamma(A_i + B_i) + const,

so Var(raw_i) = p_i (1 - p_i) [1 + (N_k - 1) rho_k] / N_k: binomial sampling that falls with N_k
plus a persistent model-by-benchmark component that does not. The dispersion is parameterized as
lnphi_k = log(phi_k), unconstrained; rho_k = 1/(1 + phi_k). Counts are rounded to the nearest
integer, so the likelihood is a proper pmf: N_k * raw_i misses an integer only by source rounding
of the score or, on benchmarks with partial credit per task, by less than one trial.

Shrinkage of the dispersions (on by default): lnphi_k ~ N(mu, tau^2) with mu and tau estimated
jointly, i.e. the penalty  sum_k [ -(lnphi_k - mu)^2 / (2 tau^2) - log tau ]  is added to the
log-likelihood. A benchmark with few observations cannot pin down its own dispersion, and left
free it drifts to rho = 0, where the benchmark gets its full question count as weight (3,200 for
ANLI, from 9 observations) and the log-gamma terms lose all precision. The hierarchical prior
pulls such benchmarks toward the common dispersion in proportion to how little they say.

Identification as in "My ECI.py": two model coefficients fixed, moved into the offset.
Standard errors are robust (sandwich) by default, as in fracreg.

Unbounded scores (ELO-type benchmarks, flagged by `unbounded`) enter as in "My ECI.py": the normal
linear model y = x'b / exp(z'g) + e, e ~ N(0, omega^2), with one lnomega parameter, placed last.
They have no dispersion, so the dispersion equation takes its own design `exog_disp`, by default
the scale design; it should have columns for the bounded benchmarks only.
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
from scipy.special import digamma, expit, gammaln, polygamma
from scipy.stats import norm
from statsmodels.base.model import GenericLikelihoodModel

from fraclogit import set_statsmodels_cov


class BetaBinomialIRT(GenericLikelihoodModel):
    """Beta-binomial 2PL: mean equation with a multiplicative scale per benchmark, dispersion per benchmark."""

    def __init__(self, raw, exog, exog_scale, trials, floor, ceiling, offset=None, shrink=True, lnphi_max=12.0,
                 unbounded=None, exog_disp=None, **kwargs):
        super().__init__(np.asarray(raw, dtype=float), exog, **kwargs)
        self.shrink = shrink            # hierarchical normal prior on the lnphi_k, with mu and log tau as parameters
        self.lnphi_max = lnphi_max      # cap on lnphi (rho >= 6e-6) for numerical safety when not shrinking
        self.exog_scale = np.asarray(exog_scale, dtype=float)   # benchmark dummies: scale equation
        self.exog_disp = self.exog_scale if exog_disp is None else np.asarray(exog_disp, dtype=float)   # and dispersion
        self.unbounded = np.zeros(self.endog.shape[0], dtype=bool) if unbounded is None else np.asarray(unbounded, dtype=bool)
        # the beta-binomial terms are computed for every row; on unbounded rows these values keep them finite
        self.trials = np.where(self.unbounded, 1.0, np.asarray(trials, dtype=float))
        self.floor = np.where(self.unbounded, 0.0, np.asarray(floor, dtype=float))
        self.ceiling = np.where(self.unbounded, 1.0, np.asarray(ceiling, dtype=float))
        self.counts = np.where(self.unbounded, 0.0, np.round(self.trials * self.endog))
        self.offset = np.zeros(self.endog.shape[0]) if offset is None else np.asarray(offset, dtype=float)
        self.k_mean = self.exog.shape[1]
        self.k_scale = self.exog_scale.shape[1]
        self.k_disp = self.exog_disp.shape[1]
        self.k_omega = int(self.unbounded.any())
        names = list(getattr(exog_scale, "columns", range(self.k_scale)))
        disp_names = names if exog_disp is None else list(getattr(exog_disp, "columns", range(self.k_disp)))
        self.exog_names.extend([f"lnsigma_{c}" for c in names] + [f"lnphi_{c}" for c in disp_names])
        if shrink:
            self.exog_names.extend(["lnphi_mu", "lnphi_lntau"])
        self.exog_names.extend(["lnomega"] * self.k_omega)
        self.k_extra = len(self.exog_names) - self.k_mean
        self.df_model = self.k_mean - self.k_constant
        self.df_resid = self.endog.shape[0] - len(self.exog_names)
        # constant part of the log-likelihood: log of the generalized binomial coefficient
        N, C = self.trials, self.counts
        self._const = gammaln(N + 1) - gammaln(C + 1) - gammaln(N - C + 1)

    def _split(self, params):
        k, m, d = self.k_mean, self.k_scale, self.k_disp
        return params[:k], params[k : k + m], params[k + m : k + m + d]

    def _omega2(self, params):
        return np.exp(2.0 * params[-1]) if self.k_omega else 1.0

    def _penalty(self, params):
        """log prior density of the lnphi_k (up to a constant), its gradient and Hessian in the full parameter vector."""
        n = params.size
        grad, hess = np.zeros(n), np.zeros((n, n))
        if not self.shrink:
            return 0.0, grad, hess
        k, m, nd = self.k_mean, self.k_scale, self.k_disp
        ih, im, it = slice(k + m, k + m + nd), k + m + nd, k + m + nd + 1   # lnphi_k, mu, lntau
        h = params[ih]
        mu, lntau = params[im], params[it]
        tau2 = np.exp(2 * lntau)
        d = h - mu
        value = -0.5 * np.sum(d ** 2) / tau2 - nd * lntau
        grad[ih] = -d / tau2
        grad[im] = np.sum(d) / tau2
        grad[it] = np.sum(d ** 2) / tau2 - nd
        hess[ih, ih] = -np.eye(nd) / tau2
        hess[ih, im] = hess[im, ih] = 1.0 / tau2
        hess[im, im] = -nd / tau2
        hess[ih, it] = hess[it, ih] = 2 * d / tau2
        hess[im, it] = hess[it, im] = -2 * np.sum(d) / tau2
        hess[it, it] = -2 * np.sum(d ** 2) / tau2
        return value, grad, hess

    def _pieces(self, params):
        b, g, h = self._split(params)
        sigma = np.exp(self.exog_scale @ g)
        eta = (self.exog @ b + self.offset) / sigma
        q = np.clip(expit(eta), 1e-15, 1 - 1e-15)
        p = self.floor + (self.ceiling - self.floor) * q
        lnphi = self.exog_disp @ h
        phi = np.exp(np.minimum(lnphi, self.lnphi_max))
        return eta, sigma, q, p, phi, lnphi < self.lnphi_max   # last: whether phi still responds to h

    def loglikeobs(self, params):
        eta, _, _, p, phi, _ = self._pieces(params)
        N, C = self.trials, self.counts
        A, B = p * phi, (1.0 - p) * phi
        omega2 = self._omega2(params)
        normal = -0.5 * (np.log(2.0 * np.pi * omega2) + (self.endog - eta) ** 2 / omega2)
        return np.where(self.unbounded, normal,
                        gammaln(C + A) + gammaln(N - C + B) - gammaln(N + A + B)
                        - gammaln(A) - gammaln(B) + gammaln(A + B) + self._const)

    def _derivs(self, params):
        """
        Per-observation derivatives of the log-likelihood with respect to the index eta and the
        dispersion phi, via the beta parameters A = p phi and B = (1 - p) phi:
            l_A, l_B, l_AA, l_BB, l_AB  from digamma / trigamma;
            l_p = phi (l_A - l_B),  l_phi = p l_A + (1 - p) l_B,
            l_pp = phi^2 (l_AA - 2 l_AB + l_BB),  l_phiphi = p^2 l_AA + 2 p (1-p) l_AB + (1-p)^2 l_BB,
            l_pphi = (l_A - l_B) + phi [p (l_AA - l_AB) - (1 - p)(l_BB - l_AB)];
        then with p' = dp/deta and p'' = d2p/deta2:
            l_eta = l_p p',  l_etaeta = l_pp p'^2 + l_p p'',  l_etaphi = l_pphi p'.
        """
        eta, sigma, q, p, phi, active = self._pieces(params)
        N, C = self.trials, self.counts
        A, B = p * phi, (1.0 - p) * phi
        lA = digamma(C + A) - digamma(N + A + B) - digamma(A) + digamma(A + B)
        lB = digamma(N - C + B) - digamma(N + A + B) - digamma(B) + digamma(A + B)
        tri = lambda x: polygamma(1, x)
        lAA = tri(C + A) - tri(N + A + B) - tri(A) + tri(A + B)
        lBB = tri(N - C + B) - tri(N + A + B) - tri(B) + tri(A + B)
        lAB = -tri(N + A + B) + tri(A + B)
        l_p = phi * (lA - lB)
        l_phi = p * lA + (1.0 - p) * lB
        l_pp = phi ** 2 * (lAA - 2.0 * lAB + lBB)
        l_phiphi = p ** 2 * lAA + 2.0 * p * (1.0 - p) * lAB + (1.0 - p) ** 2 * lBB
        l_pphi = (lA - lB) + phi * (p * (lAA - lAB) - (1.0 - p) * (lBB - lAB))
        dp = (self.ceiling - self.floor) * q * (1.0 - q)
        dpp = dp * (1.0 - 2.0 * q)
        # normal terms: l_eta = r/omega^2, l_etaeta = -1/omega^2, nothing in phi
        u, omega2 = self.unbounded, self._omega2(params)
        r = np.where(u, self.endog - eta, 0.0)
        return dict(eta=eta, sigma=sigma, phi=phi * active,   # d phi / d lnphi, zero beyond the cap
                    l_eta=np.where(u, r / omega2, l_p * dp), l_etaeta=np.where(u, -1.0 / omega2, l_pp * dp ** 2 + l_p * dpp),
                    l_etaphi=np.where(u, 0.0, l_pphi * dp), l_phi=np.where(u, 0.0, l_phi), l_phiphi=np.where(u, 0.0, l_phiphi),
                    r=r, omega2=omega2)

    def loglike(self, params):
        return self.loglikeobs(params).sum() + self._penalty(params)[0]

    def score_obs(self, params):
        """Per-observation scores (the data part only; the prior is not an observation)."""
        d = self._derivs(params)
        d_mean = d["l_eta"][:, None] * self.exog / d["sigma"][:, None]
        d_scale = -(d["l_eta"] * d["eta"])[:, None] * self.exog_scale
        d_disp = (d["l_phi"] * d["phi"])[:, None] * self.exog_disp
        extra = np.zeros((self.endog.shape[0], 2 if self.shrink else 0))
        d_omega = np.where(self.unbounded, d["r"] ** 2 / d["omega2"] - 1.0, 0.0)[:, None][:, : self.k_omega]
        return np.hstack([d_mean, d_scale, d_disp, extra, d_omega])

    def score(self, params):
        return self.score_obs(params).sum(axis=0) + self._penalty(params)[1]

    def hessian(self, params):
        """
        Analytic Hessian. With eta = (x'b + offset)/exp(z'g) and phi = exp(z'h):
            d eta/db = x/sigma,  d eta/dg = -eta z,  d2 eta/db dg' = -(x/sigma) z',  d2 eta/dg dg' = eta z z',
            d phi/dh = phi z,  d2 phi/dh dh' = phi z z'.
        H = sum_i [ l_etaeta (d eta)(d eta)' + l_eta d2 eta + l_etaphi ((d eta)(d phi)' + (d phi)(d eta)')
                    + l_phiphi (d phi)(d phi)' + l_phi d2 phi ].
        """
        d = self._derivs(params)
        k, m, nd = self.k_mean, self.k_scale, self.k_disp
        Xs = self.exog / d["sigma"][:, None]
        Z, Zd = self.exog_scale, self.exog_disp
        D = np.hstack([Xs, -d["eta"][:, None] * Z])                      # d eta / d(b, g)
        H = np.zeros((params.size, params.size))
        top = (D * d["l_etaeta"][:, None]).T @ D
        H_bg = -(Xs * d["l_eta"][:, None]).T @ Z
        top[:k, k:] += H_bg
        top[k:, :k] += H_bg.T
        top[k:, k:] += (Z * (d["l_eta"] * d["eta"])[:, None]).T @ Z
        H[: k + m, : k + m] = top
        cross = (D * (d["l_etaphi"] * d["phi"])[:, None]).T @ Zd          # d(b, g) x d h
        H[: k + m, k + m : k + m + nd] = cross
        H[k + m : k + m + nd, : k + m] = cross.T
        H[k + m : k + m + nd, k + m : k + m + nd] = (Zd * (d["l_phiphi"] * d["phi"] ** 2 + d["l_phi"] * d["phi"])[:, None]).T @ Zd
        if self.k_omega:   # d2/d eta d lnomega = -2 r/omega^2,  d2/d lnomega2 = -2 r^2/omega^2
            H[: k + m, -1] = H[-1, : k + m] = D.T @ (-2.0 * d["r"] / d["omega2"])
            H[-1, -1] = -2.0 * np.sum(d["r"] ** 2) / d["omega2"]
        return H + self._penalty(params)[2]

    def hessian_fd(self, params, eps=1e-5):
        """Central finite differences of the analytic score, symmetrized; a check on hessian()."""
        params = np.asarray(params, dtype=float)
        k = params.size
        H = np.empty((k, k))
        for j in range(k):
            step = np.zeros(k)
            step[j] = eps * max(1.0, abs(params[j]))
            H[j] = (self.score(params + step) - self.score(params - step)) / (2 * step[j])
        return (H + H.T) / 2

    def fit(self, start_params, maxiter=500, gtol=1e-8, cov_type="HC0", disp=True, **kwargs):
        # trust-region Newton with the analytic Hessian; covariance from a Cholesky inverse of the Hessian
        res = super().fit(start_params=start_params, method="minimize", min_method="trust-exact",
                          maxiter=maxiter, gtol=gtol, cov_type="nonrobust", skip_hessian=True, disp=disp, **kwargs)
        return set_statsmodels_cov(res, cov_type)


if __name__ == "__main__":
    outdir = here / "output" / "betabinom"   # tables and arrays this script writes
    outdir.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("myeci", src / "My ECI.py")
    myeci = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(myeci)   # only defines HetFracLogit; its main block does not run

    df = eci_data.load()   # raw scores from benchmark_data.zip, cells as in eci_benchmarks.csv
    counts = pd.read_csv(here / "data" / "benchmark_counts.csv").set_index("benchmark")   # question and run counts, with notes

    X = pd.get_dummies(df[["model", "benchmark"]], columns=["model", "benchmark"], dtype=float)
    Z = pd.get_dummies(df["benchmark"], prefix="benchmark", dtype=float)
    fixed = {"model_Claude 3.5 Sonnet": 1.0, "model_GPT-5": 2.0}
    offset = sum(value * X.pop(name) for name, value in fixed.items())
    benchmarks = sorted(df["benchmark"].unique())

    # ------------------------------------------------------------------ fractional logit, for starting values and comparison
    t0 = time.perf_counter()
    fl = myeci.HetFracLogit(df["performance"], X, Z, offset=offset).fit(disp=False)
    print(f"fractional logit: log-likelihood {fl.llf:.3f}, {time.perf_counter() - t0:.1f} s")
    # the same quasi-likelihood on the raw score with the chance floor and ceiling in the mean
    # (fixed-guessing 3PL): isolates the effect of the floor from that of the beta-binomial weighting
    t0 = time.perf_counter()
    flf = myeci.HetFracLogit(df["raw"], X, Z, offset=offset, floor=df["floor"], ceiling=df["ceiling"]).fit(start_params=fl.params, disp=False)
    print(f"floored fractional logit: log-likelihood {flf.llf:.3f}, {time.perf_counter() - t0:.1f} s, max |score| {np.abs(flf.model.score(flf.params)).max():.2e}")

    # ------------------------------------------------------------------ trial counts
    # The trial count is the question count times the number of runs averaged into each score,
    # which puts those scores on an integer grid. The near-perfect correlation of a question's runs
    # is left to rho. The beta-binomial can only add variance to binomial sampling, so a count that
    # is too small is the harmful direction: where a benchmark has no count, or its residual scatter
    # about the fractional-logit curve is smaller than binomial sampling at that count would produce
    # (per-task scores that are themselves averages), the residual-implied count
    # sum p(1-p)(1-h) / sum e^2 is used instead. The leverages h make it a degrees-of-freedom
    # correction: fitted residuals understate the variance by the share of it the fit absorbs.
    p_fl = flf.model._mean(flf.params)[2]
    h_fl = flf.model.leverage(flf.params)
    print(f"leverages sum to {h_fl.sum():.1f} for {flf.params.size} parameters")
    g = pd.DataFrame({"benchmark": df["benchmark"], "e2": (df["raw"] - p_fl) ** 2, "pq": p_fl * (1 - p_fl) * (1 - h_fl)}).groupby("benchmark")
    N_resid = (g["pq"].sum() / g["e2"].sum()).reindex(benchmarks)
    ratio = 1 - g["pq"].sum() / pd.Series(p_fl * (1 - p_fl), index=df.index).groupby(df["benchmark"]).sum()
    print(f"degrees-of-freedom correction lowers residual-implied counts by {ratio.median():.1%} at the median benchmark "
          f"(range {ratio.min():.1%}-{ratio.max():.1%})")
    N_table = (counts["questions"] * counts["runs"]).reindex(benchmarks)
    N_used = N_table.where(N_table >= N_resid, N_resid).round()
    floored = N_used.index[N_table.isna() | (N_table < N_resid)]
    print("trial count raised to the residual-implied value for:",
          ", ".join(f"{b} ({'none' if pd.isna(N_table[b]) else int(N_table[b])} -> {int(N_used[b])})" for b in floored))
    df["trials"] = df["benchmark"].map(N_used)

    # two-stage floored fractional logit: each benchmark's quasi-likelihood weighted by its
    # residual-implied trial count from the one-stage fit, sum p(1-p)(1-h) / sum e^2. With those weights
    # the quasi-likelihood's variance matches the residuals', so its SEs are model-based (inverse
    # Hessian), which were close to calibrated in elo_compare.py's simulations.
    t0 = time.perf_counter()
    flf2 = myeci.HetFracLogit(df["raw"], X, Z, offset=offset, floor=df["floor"], ceiling=df["ceiling"],
                              weights=df["benchmark"].map(N_resid)).fit(start_params=flf.params, cov_type="nonrobust", disp=False)
    print(f"two-stage floored fractional logit: {time.perf_counter() - t0:.1f} s, max |score| {np.abs(flf2.model.score(flf2.params)).max():.2e}")

    # dispersion start: rho from the residual variance in excess of binomial sampling,
    # Var(raw) = p(1-p)[1 + (N-1) rho]/N  =>  rho = (N/N_resid - 1)/(N - 1)
    rho0 = ((N_used / N_resid - 1) / (N_used - 1)).clip(1e-4, 0.5)
    lnphi0 = np.log((1 - rho0) / rho0)
    start = np.concatenate([flf.params, lnphi0.values, [lnphi0.mean(), np.log(lnphi0.std())]])

    t0 = time.perf_counter()
    model = BetaBinomialIRT(df["raw"], X, Z, df["trials"], df["floor"], df["ceiling"], offset=offset)
    res = model.fit(start_params=start)
    print(f"beta-binomial: penalized log-likelihood {res.llf:.3f}, {time.perf_counter() - t0:.1f} s, max |score| {np.abs(model.score(res.params)).max():.2e}")
    mu_hat, tau_hat = res.params[-2], np.exp(res.params[-1])
    print(f"dispersion prior: lnphi ~ N({mu_hat:.2f}, {tau_hat:.2f}^2), i.e. rho centred on {1 / (1 + np.exp(mu_hat)):.4f} "
          f"with a factor of {np.exp(tau_hat):.2f} either way at one sd")

    # the same likelihood without the floor: the chance-corrected score treated as a fraction of
    # N_k trials, as eci-public treats it. Isolates the beta-binomial weighting from the floor
    # when comparing with estimates that have no floor.
    t0 = time.perf_counter()
    ones, zeros = np.ones(len(df)), np.zeros(len(df))
    start_nf = np.concatenate([fl.params, lnphi0.values, [lnphi0.mean(), np.log(lnphi0.std())]])
    model_nf = BetaBinomialIRT(df["performance"], X, Z, df["trials"], zeros, ones, offset=offset)
    res_nf = model_nf.fit(start_params=start_nf)
    print(f"beta-binomial: penalized log-likelihood {res_nf.llf:.3f}, {time.perf_counter() - t0:.1f} s, "
          f"max |score| {np.abs(model_nf.score(res_nf.params)).max():.2e}")

    # ------------------------------------------------------------------ extract results
    def extract(res, fixed):
        names = res.model.exog_names
        params = pd.concat([pd.Series(res.params, index=names), pd.Series(fixed)])
        V = pd.DataFrame(np.asarray(res.cov_params()), index=names, columns=names)
        V = V.reindex(index=params.index, columns=params.index, fill_value=0.0)
        return params, V

    models = sorted(df["model"].unique())
    benchmarks = sorted(df["benchmark"].unique())

    def eci_table(res, fixed):
        params, V = extract(res, fixed)
        names = [f"model_{m}" for m in models]
        eci = params[names].set_axis(models)
        se = pd.Series(np.sqrt(np.diag(V.loc[names, names])), index=models)
        lower, upper = eci["Claude 3.5 Sonnet"], eci["GPT-5"]
        S = 20 / (upper - lower)
        return (eci - lower) * S + 130, se * S, S, params

    eci_bb, se_bb, S_bb, params_bb = eci_table(res, fixed)       # robust (sandwich) SEs, as for the fractional logit
    eci_bbnf, se_bbnf, S_bbnf, params_bbnf = eci_table(res_nf, fixed)
    eci_fl, se_fl, S_fl, params_fl = eci_table(fl, fixed)
    eci_flf, se_flf, S_flf, params_flf = eci_table(flf, fixed)
    eci_flf2, se_flf2, S_flf2, params_flf2 = eci_table(flf2, fixed)
    # model-based SEs from the observed information: meaningful here because the beta-binomial is a
    # genuine likelihood, and steadier than the sandwich for models with only a few benchmarks,
    # whose sandwich variance rests on that handful of residuals
    V_model = pd.DataFrame(res.normalized_cov_params, index=res.model.exog_names, columns=res.model.exog_names)   # inverse negative Hessian
    names = [f"model_{m}" for m in models]
    se_bb_model = pd.Series(np.sqrt(np.diag(V_model.reindex(index=names, columns=names, fill_value=0.0))), index=models) * S_bb

    lnsigma = params_bb[[f"lnsigma_benchmark_{b}" for b in benchmarks]].set_axis(benchmarks)
    lnphi = params_bb[[f"lnphi_benchmark_{b}" for b in benchmarks]].set_axis(benchmarks)
    rho = 1 / (1 + np.exp(lnphi))
    N = N_used
    bench_tbl = pd.DataFrame({
        "N": N,
        "rho": rho,
        "N_eff": N / (1 + (N - 1) * rho),                      # trials a binomial would need for the same variance
        "myslope": np.exp(-lnsigma) / S_bb,
        "myedi": (-params_bb[[f"benchmark_{b}" for b in benchmarks]].set_axis(benchmarks) - eci_table(res, fixed)[3]["model_Claude 3.5 Sonnet"]) * S_bb + 130,
        "n_obs": df.groupby("benchmark").size().reindex(benchmarks),
    })
    # how well the scale and dispersion parameters are separated: model-based SEs and their correlation
    sig_names = [f"lnsigma_benchmark_{b}" for b in benchmarks]
    phi_names = [f"lnphi_benchmark_{b}" for b in benchmarks]
    bench_tbl["lnsigma"] = lnsigma.values
    bench_tbl["se_lnsigma"] = np.sqrt(np.diag(V_model.loc[sig_names, sig_names]))
    bench_tbl["lnphi"] = lnphi.values
    bench_tbl["se_lnphi"] = np.sqrt(np.diag(V_model.loc[phi_names, phi_names]))
    bench_tbl["corr_sigma_phi"] = np.diag(V_model.loc[sig_names, phi_names]) / (bench_tbl["se_lnsigma"] * bench_tbl["se_lnphi"])
    bench_tbl.index.name = "benchmark"
    pd.Series(res.params, index=res.model.exog_names).to_csv(outdir / "params_betabinom.csv", header=["estimate"])

    z = norm.ppf(0.95)
    model_tbl = (
        df.assign(releasedate=pd.to_datetime(df["date"]))
        .groupby("model", sort=True)[["releasedate"]].first()
        .assign(eci_bb=eci_bb, se_bb=se_bb, se_bb_model=se_bb_model, eci_bb_lo=eci_bb - z * se_bb, eci_bb_hi=eci_bb + z * se_bb,
                eci_bbnf=eci_bbnf, se_bbnf=se_bbnf,
                eci_fl=eci_fl, se_fl=se_fl, eci_flf=eci_flf, se_flf=se_flf, eci_flf2=eci_flf2, se_flf2=se_flf2,
                n_benchmarks=df.groupby("model").size())
    )
    model_tbl.index.name = "model"
    model_tbl.to_csv(outdir / "model_tbl_betabinom.csv")
    # joint covariance of the floored fractional logit ECIs (eci_flf), models in the order of model_tbl; the anchors'
    # rows and columns are zero. For analyses that take the ECIs as data, e.g. frontier_feller.jl in the eci-trends repository
    mnames = [f"model_{m}" for m in models]
    V_flf = S_flf ** 2 * extract(flf, fixed)[1].loc[mnames, mnames]
    assert np.allclose(np.sqrt(np.diag(V_flf)), se_flf)
    V_flf.set_axis(models).set_axis(models, axis=1).to_csv(outdir / "eci_flf_cov.csv", index_label="model")
    bench_tbl.to_csv(outdir / "bench_tbl_betabinom.csv")

    for label, a, b in (("floored fractional logit vs fractional logit", "eci_flf", "eci_fl"),
                        ("two-stage vs one-stage floored fractional logit", "eci_flf2", "eci_flf"),
                        ("beta-binomial vs floored fractional logit", "eci_bb", "eci_flf"),
                        ("beta-binomial vs fractional logit", "eci_bb", "eci_fl"),
                        ("beta-binomial without floor vs fractional logit", "eci_bbnf", "eci_fl")):
        d = model_tbl[a] - model_tbl[b]
        print(f"ECI {label}: mean diff {d.mean():+.2f}, sd {d.std():.2f}, max |diff| {d.abs().max():.2f}")
    rf = (model_tbl["se_flf"] / model_tbl["se_fl"]).replace([np.inf, -np.inf], np.nan)
    print(f"SE ratio, floored / plain fractional logit (both robust): median {rf.median():.2f}, 10th-90th pct {rf.quantile(0.1):.2f}-{rf.quantile(0.9):.2f}")
    r = (model_tbl["se_bb"] / model_tbl["se_fl"]).replace([np.inf, -np.inf], np.nan)
    rm = (model_tbl["se_bb_model"] / model_tbl["se_fl"]).replace([np.inf, -np.inf], np.nan)
    print(f"SE ratio, robust beta-binomial / robust fractional logit: median {r.median():.2f}, 10th-90th pct {r.quantile(0.1):.2f}-{r.quantile(0.9):.2f}")
    print(f"SE ratio, model-based beta-binomial / robust fractional logit: median {rm.median():.2f}, 10th-90th pct {rm.quantile(0.1):.2f}-{rm.quantile(0.9):.2f}")
    print("\nbenchmarks by implied effective trials:")
    print(bench_tbl.sort_values("N_eff")[["N", "rho", "N_eff", "n_obs"]].round(4).to_string())

    # ------------------------------------------------------------------ figures
    # one square scatter per pair of estimators, with 90% intervals (robust SEs) on both axes
    BLUE, KELLY_GREEN, GRAY = "#2a78d6", "#4cbb17", "#c8c7c1"
    plt.rcParams["font.family"] = "LM Roman 10"
    figdir = here / "output" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    def square_scatter(x, y, xerr, yerr, xlabel, ylabel, fname):
        """90% intervals as in "My ECI.py": the x estimate's in green, the y estimate's in blue."""
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        ax.plot([0, 180], [0, 180], color=GRAY, lw=1, zorder=0)
        ax.errorbar(x, y, xerr=xerr, fmt="none", ecolor=KELLY_GREEN, elinewidth=1, label=f"{xlabel} 90% CI")
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=BLUE, elinewidth=1, label=f"{ylabel} 90% CI")
        ax.scatter(x, y, s=8, color=KELLY_GREEN, zorder=3)
        ax.set_xlabel(f"ECI, {xlabel}"); ax.set_ylabel(f"ECI, {ylabel}"); ax.set_aspect("equal")
        ax.set_xlim(0, 180); ax.set_ylim(0, 180)
        ax.grid(color=GRAY, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
        fig.savefig(figdir / f"{fname}.png", dpi=150, bbox_inches="tight")

    pairs = [("eci_fl", "se_fl", "fractional logit without floor", "eci_flf", "se_flf", "fractional logit with floor", "floored_vs_fraclogit"),
             ("eci_flf", "se_flf", "floored fractional logit", "eci_bb", "se_bb", "beta-binomial", "betabinom_vs_floored"),
             ("eci_fl", "se_fl", "fractional logit", "eci_bb", "se_bb", "beta-binomial", "betabinom_vs_fraclogit"),
             ("eci_bbnf", "se_bbnf", "beta-binomial without floor", "eci_bb", "se_bb", "beta-binomial with floor", "betabinom_vs_nofloor"),
             ("eci_flf", "se_flf", "floored fractional logit", "eci_flf2", "se_flf2", "two-stage floored fractional logit", "floored2s_vs_floored")]
    for xcol, xse, xlabel, ycol, yse, ylabel, fname in pairs:
        square_scatter(model_tbl[xcol], model_tbl[ycol], z * model_tbl[xse], z * model_tbl[yse], xlabel, ylabel, fname)

    # the beta-binomial without floor against other estimates that also have no floor: Epoch's
    # published scores (the Bayesian ECI) and the earlier frequentist ECI of 13 Oct 2026. Files in
    # data/ with columns Model, eci, eci_ci_low, eci_ci_high; their intervals are asymmetric, so they
    # are passed as bounds.
    comparisons = {"public": "eci_scores.csv", "freq_2026-10-13": "eci_scores 2026-10-13.csv"}
    for label, eci_file in comparisons.items():
        other = pd.read_csv(here / "data" / eci_file).set_index("Model")[["eci", "eci_ci_low", "eci_ci_high"]].reindex(model_tbl.index)
        xerr = np.vstack([other["eci"] - other["eci_ci_low"], other["eci_ci_high"] - other["eci"]])
        square_scatter(other["eci"], model_tbl["eci_bbnf"], xerr, z * model_tbl["se_bbnf"],
                       label, "beta-binomial", f"betabinom_nofloor_vs_{label}")
    other = pd.read_csv(here / "data" / comparisons["public"]).set_index("Model")[["eci", "eci_ci_low", "eci_ci_high"]].reindex(model_tbl.index)
    xerr = np.vstack([other["eci"] - other["eci_ci_low"], other["eci_ci_high"] - other["eci"]])
    square_scatter(other["eci"], model_tbl["eci_flf2"], xerr, z * model_tbl["se_flf2"],
                   "public", "two-stage floored fractional logit", "floored2s_vs_public")
    square_scatter(other["eci"], model_tbl["eci_flf"], xerr, z * model_tbl["se_flf"],
                   "public", "floored fractional logit", "floored_vs_public")
    plt.show()
