"""
The fractional logit of "My ECI.py" (HetFracLogit), computed from each score's model and benchmark
numbers instead of from a table of 0/1 indicator columns.

Model (quasi-ML). For score i of model m on benchmark k,

    eta_i = (theta_m + b_k) / sigma_k,   sigma_k = exp(lnsigma_k).

Bounded scores (raw score y in [0, 1]) use the Bernoulli log-likelihood with mean

    E[y_i] = floor_k + (ceiling_k - floor_k) * Lambda(eta_i).

Unbounded scores (rows flagged by `unbounded`, e.g. Arena ratings converted to logits) use the
normal linear model y_i = eta_i + e_i, e_i ~ N(0, omega^2), with one lnomega parameter shared by all
unbounded rows, or omega fixed by passing `omega`. The normal is a linear exponential family for any
fixed omega, so the estimator stays quasi-ML in the sense of Gourieroux, Monfort and Trognon (1984).

Two models' theta are fixed (by default Claude 3.5 Sonnet = 1, GPT-5 = 2), which pins location and
scale. Optional weights multiply each score's log-likelihood term. Standard errors are robust
(sandwich): HC0 by default, or HC2 with cov_type="HC2", which divides each score's contribution to
the middle of the sandwich, s_i s_i', by 1 - h_i, with h_i its leverage. cov_type="nonrobust" gives
the inverse Hessian.

Cluster-robust standard errors take `clusters`, one label per score, e.g. model x benchmark when the
units are model versions and versions of one model share errors on a benchmark:
    CR0   sum_g S_g S_g', with S_g the sum of the scores in cluster g (the analogue of HC0; Stata's
          vce(cluster) multiplies this by G/(G-1))
    CR2   Bell and McCaffrey (2002): each cluster's working residuals u_g are replaced by
          (I - H_gg)^(-1/2) u_g before summing, with H_gg the cluster's block of the hat matrix
          (the analogue of HC2, to which it reduces when every cluster is one score)
Do not cluster at the level of a parameter's own unit (e.g. by model when each model has its own
theta): that parameter's scores sum to zero within the cluster at the optimum, so its own sampling
noise drops out of the sandwich.

Each score's log-likelihood depends on at most four free parameters: theta_m (unless m is an
anchor), b_k, lnsigma_k, and lnomega for an unbounded score when omega is estimated. The derivatives
of eta are
    d eta/d theta_m = d eta/d b_k = 1/sigma_k,   d eta/d lnsigma_k = -eta,
so the gradient, the Hessian and the sandwich are sums over scores of 4 x 4 blocks, added into place
with np.bincount. Rows whose fourth parameter does not exist point it at a scratch column that is
dropped.

Starting values: OLS on additive model and benchmark terms, with every sigma equal, of
    z = logit of the rescaled score (y - floor)/(ceiling - floor), clipped to [0.005, 0.995], for
        bounded rows,
    z = y for unbounded rows (already on the eta scale),
gives theta_hat and b_hat. These are rescaled so the anchors hold: with
s = (theta_hat[anchor 2] - theta_hat[anchor 1]) / (value 2 - value 1),
    theta = (theta_hat - theta_hat[anchor 1]) / s + value 1,   lnsigma = -ln s for every benchmark,
    b = (b_hat + theta_hat[anchor 1]) / s - value 1,
which leaves eta = theta_hat + b_hat unchanged. lnomega starts at the log of the RMS residual of the
unbounded rows.
"""

import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.optimize import minimize
from scipy.special import expit

ANCHORS = {"Claude 3.5 Sonnet": 1.0, "GPT-5": 2.0}
GTOL_ACCEPT = 1e-6     # largest gradient component accepted as converged when SciPy stops short of gtol


def sym_inv(A):
    """Inverse of a symmetric positive definite matrix from its Cholesky factor (LAPACK potrf, potri)."""
    c, info = dpotrf(A, lower=True)
    if info:
        raise np.linalg.LinAlgError(f"matrix not positive definite (potrf info {info})")
    Ainv, info = dpotri(c, lower=True)
    if info:
        raise np.linalg.LinAlgError(f"potri info {info}")
    Ainv = np.tril(Ainv)
    return Ainv + np.tril(Ainv, -1).T          # potri fills only the lower triangle


def set_statsmodels_cov(res, cov_type="HC0", groups=None):
    """Covariance of a statsmodels likelihood fit made with skip_hessian=True and cov_type="nonrobust",
    computed with sym_inv. statsmodels would otherwise invert the Hessian twice, by eigendecomposition
    for the model-based covariance and by np.linalg.inv again for the sandwich. Sets
    normalized_cov_params to the inverse negative Hessian, and for HC0 the sandwich
    H^-1 (sum_i s_i s_i') H^-1, which is what statsmodels' HC0 computes for likelihood models.
    cov_type="cluster" with `groups` (one label per observation) sums the scores within each group
    first: H^-1 (sum_g S_g S_g') H^-1 times G/(G-1), as Stata's ml does with vce(cluster). Do not cluster
    at the level of a parameter's own unit (e.g. by model when each model has its own ability): its
    scores sum to zero within the group at the optimum, so its own sampling noise drops out."""
    r = getattr(res, "_results", res)
    Hinv = sym_inv(-r.model.hessian(r.params))
    r.normalized_cov_params = Hinv
    if cov_type == "HC0":
        S = r.model.score_obs(r.params)
        r.cov_params_default = Hinv @ (S.T @ S) @ Hinv
        r.cov_type = "HC0"
        r.cov_kwds = {"description": "Standard Errors are heteroscedasticity robust (HC0)"}
    elif cov_type == "cluster":
        if groups is None:
            raise ValueError('cov_type="cluster" requires groups')
        S = r.model.score_obs(r.params)
        codes = pd.factorize(np.asarray(groups))[0]
        if codes.shape[0] != S.shape[0] or (codes < 0).any():
            raise ValueError("groups must give one non-missing label per observation")
        G = codes.max() + 1
        Sg = np.zeros((G, S.shape[1]))
        np.add.at(Sg, codes, S)
        r.cov_params_default = G / (G - 1) * Hinv @ (Sg.T @ Sg) @ Hinv
        r.cov_type = "cluster"
        r.cov_kwds = {"description": f"Standard Errors are robust to clustering in {G} groups",
                      "groups": codes}
    elif cov_type != "nonrobust":
        raise ValueError(f"cov_type must be HC0, cluster or nonrobust, not {cov_type}")
    return res


def no_finite_estimate(y, unit, floor=0.0, ceiling=1.0, unbounded=None):
    """Units (models or versions) whose theta has no finite estimate: every bounded score at or below
    its floor, or every one at or above its ceiling, and no unbounded score. The quasi-likelihood
    keeps rising as theta goes to -inf or +inf, so the Hessian is singular at any stopping point."""
    y = np.asarray(y, dtype=float)
    g = np.broadcast_to(np.asarray(floor, dtype=float), y.shape)
    c = np.broadcast_to(np.asarray(ceiling, dtype=float), y.shape)
    unb = np.zeros(y.shape, bool) if unbounded is None else np.asarray(unbounded, bool)
    d = pd.DataFrame({"unit": np.asarray(unit), "above": unb | (y > g), "below": unb | (y < c)})
    by = d.groupby("unit")[["above", "below"]].any()           # any score off the floor / off the ceiling
    return sorted(by.index[~by["above"] | ~by["below"]])


def estimable(y, unit, benchmark, floor=0.0, ceiling=1.0, unbounded=None, min_scores=2, min_units=3):
    """Boolean mask of the scores to keep so that every parameter has a finite, identified estimate,
    in one pass of two rules:
      1. drop units with fewer than min_scores scores (a unit with one score fits it exactly and
         carries no information about any other parameter) or with no finite theta (no_finite_estimate);
      2. then drop benchmarks with fewer than min_units units (b and lnsigma need at least three).
    Rule 2 can in principle leave a unit that fails rule 1 (if it loses scores on a dropped benchmark);
    rather than repeat, this raises ValueError naming such units."""
    unit, benchmark = np.asarray(unit), np.asarray(benchmark)
    y = np.asarray(y, dtype=float)
    g = np.broadcast_to(np.asarray(floor, dtype=float), y.shape)
    c = np.broadcast_to(np.asarray(ceiling, dtype=float), y.shape)
    unb = np.zeros(y.shape, bool) if unbounded is None else np.asarray(unbounded, bool)
    n_unit = pd.Series(unit).value_counts()
    keep = np.isin(unit, n_unit[n_unit >= min_scores].index) & ~np.isin(unit, no_finite_estimate(y, unit, g, c, unb))
    units_per_bench = pd.DataFrame({"u": unit[keep], "b": benchmark[keep]}).groupby("b")["u"].nunique()
    keep &= np.isin(benchmark, units_per_bench[units_per_bench >= min_units].index)
    n_left = pd.Series(unit[keep]).value_counts()
    still = sorted(set(n_left.index[n_left < min_scores]) |
                   set(no_finite_estimate(y[keep], unit[keep], g[keep], c[keep], unb[keep])))
    if still:
        raise ValueError(f"after dropping benchmarks with fewer than {min_units} units, these units fail rule 1: "
                         f"{still[:10]}{' ...' if len(still) > 10 else ''}")
    return keep


class FracLogit:
    def __init__(self, y, model, benchmark, floor=0.0, ceiling=1.0, weights=None, unbounded=None, omega=None,
                 anchors=ANCHORS):
        self.y = np.asarray(y, dtype=float)
        n = self.y.size
        self.models = sorted(pd.unique(np.asarray(model)))
        self.benchmarks = sorted(pd.unique(np.asarray(benchmark)))
        self.mi = pd.Index(self.models).get_indexer(np.asarray(model))
        self.bi = pd.Index(self.benchmarks).get_indexer(np.asarray(benchmark))
        self.unb = np.zeros(n, dtype=bool) if unbounded is None else np.asarray(unbounded, dtype=bool)
        self.floor = np.broadcast_to(np.asarray(floor, dtype=float), n).copy()
        self.ceiling = np.broadcast_to(np.asarray(ceiling, dtype=float), n).copy()
        self.floor[self.unb], self.ceiling[self.unb] = 0.0, 1.0      # unused there; keeps the logit terms finite
        self.w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        self.omega = omega                                           # None: estimated as lnomega
        self.k_omega = int(self.unb.any() and omega is None)
        self.anchors = dict(anchors)
        M, B = len(self.models), len(self.benchmarks)
        self.fixed = np.full(M, np.nan)
        for name, value in self.anchors.items():
            self.fixed[self.models.index(name)] = value
        self.free = np.isnan(self.fixed)
        self.nf = int(self.free.sum())
        self.k = self.nf + 2 * B + self.k_omega
        # parameter vector: theta of free models, b (B), lnsigma (B), then lnomega if estimated.
        # Column k is a scratch column for anchors' theta and for rows without lnomega; it is dropped.
        col_theta = np.full(M, self.k)
        col_theta[self.free] = np.arange(self.nf)
        col_omega = np.where(self.unb & bool(self.k_omega), self.k - 1, self.k)
        self.cols = np.column_stack([col_theta[self.mi], self.nf + self.bi, self.nf + B + self.bi, col_omega])
        self.names = ([f"model_{m}" for m, f in zip(self.models, self.free) if f]
                      + [f"benchmark_{b}" for b in self.benchmarks]
                      + [f"lnsigma_benchmark_{b}" for b in self.benchmarks]
                      + ["lnomega"] * self.k_omega)

    # ------------------------------------------------------------------ pieces
    def split(self, p):
        theta = self.fixed.copy()
        theta[self.free] = p[: self.nf]
        B = len(self.benchmarks)
        return theta, p[self.nf : self.nf + B], p[self.nf + B : self.nf + 2 * B]

    def omega2(self, p):
        if self.k_omega:
            return np.exp(2.0 * p[-1])
        return 1.0 if self.omega is None else self.omega ** 2

    def eta(self, p):
        theta, b, lns = self.split(p)
        sigma = np.exp(lns[self.bi])
        return (theta[self.mi] + b[self.bi]) / sigma, sigma

    def mean(self, p):
        """E[y]: floor + (ceiling - floor) Lambda(eta) for bounded rows, eta for unbounded rows."""
        e, _ = self.eta(p)
        return np.where(self.unb, e, self.floor + (self.ceiling - self.floor) * expit(e))

    def variance(self, p):
        """Variance the quasi-likelihood assumes, up to the weights: p(1-p) bounded, omega^2 unbounded."""
        mu = self.mean(p)
        return np.where(self.unb, self.omega2(p), mu * (1 - mu))

    def loglikeobs(self, p):
        e, _ = self.eta(p)
        y, g, c = self.y, self.floor, self.ceiling
        q = expit(e)
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.where(g > 0, np.log(g + (c - g) * q), np.log(c) - np.logaddexp(0.0, -e))
            log1mp = np.where(c < 1, np.log(1.0 - g - (c - g) * q), np.log(1.0 - g) - np.logaddexp(0.0, e))
        om2 = self.omega2(p)
        normal = -0.5 * (np.log(2.0 * np.pi * om2) + (y - e) ** 2 / om2)
        return self.w * np.where(self.unb, normal, y * logp + (1.0 - y) * log1mp)

    def _derivs(self, p):
        """eta, sigma, the first and second derivatives of each weighted term in eta, and the expected
        second derivative (for leverage)."""
        e, sigma = self.eta(p)
        q = np.clip(expit(e), 1e-15, 1 - 1e-15)
        g, c = self.floor, self.ceiling
        mu = g + (c - g) * q
        dp = (c - g) * q * (1 - q)
        dpp = dp * (1 - 2 * q)
        v = mu * (1 - mu)
        ratio = dp / v
        r = self.y - mu
        l1 = r * ratio
        l2 = -dp * ratio + r * (dpp / v - ratio ** 2 * (1 - 2 * mu))
        l2e = -dp * ratio
        om2 = self.omega2(p)                       # normal: l1 = (y - eta)/omega^2, l2 = -1/omega^2
        l1 = np.where(self.unb, (self.y - e) / om2, l1)
        l2 = np.where(self.unb, -1.0 / om2, l2)
        l2e = np.where(self.unb, -1.0 / om2, l2e)
        return e, sigma, self.w * l1, self.w * l2, self.w * l2e

    @staticmethod
    def _grad_eta(e, sigma):
        """Nonzero entries of d eta_i / d (theta_m, b_k, lnsigma_k), n x 3."""
        return np.column_stack([1 / sigma, 1 / sigma, -e])

    def score_obs(self, p):
        """n x 4: derivatives of each term in (theta_m, b_k, lnsigma_k, lnomega), matching self.cols."""
        e, sigma, l1, _, _ = self._derivs(p)
        s_omega = np.where(self.unb, self.w * ((self.y - e) ** 2 / self.omega2(p) - 1.0), 0.0) if self.k_omega \
            else np.zeros_like(e)
        return np.column_stack([l1[:, None] * self._grad_eta(e, sigma), s_omega])

    def _accumulate(self, vals):
        """Sum n x 4 x 4 blocks into a k x k matrix at (cols, cols)."""
        K = self.k + 1
        idx = self.cols[:, :, None] * K + self.cols[:, None, :]
        H = np.bincount(idx.ravel(), weights=vals.ravel(), minlength=K * K).reshape(K, K)
        return H[: self.k, : self.k]

    # ------------------------------------------------------------------ objective
    def negll(self, p):
        return -self.loglikeobs(p).sum()

    def grad(self, p):
        s = self.score_obs(p)
        return -np.bincount(self.cols.ravel(), weights=s.ravel(), minlength=self.k + 1)[: self.k]

    def hessian_ll(self, p):
        """Hessian of the quasi-log-likelihood: sum of l2 (d eta)(d eta)' + l1 d2 eta, where the only
        nonzero second derivatives of eta are d2/d theta d lnsigma = d2/d b d lnsigma = -1/sigma
        and d2/d lnsigma2 = eta. lnomega adds d2/d eta d lnomega = -2 w (y - eta)/omega^2 and
        d2/d lnomega2 = -2 w (y - eta)^2/omega^2 on unbounded rows."""
        e, sigma, l1, l2, _ = self._derivs(p)
        D = self._grad_eta(e, sigma)
        vals = np.zeros((e.size, 4, 4))
        vals[:, :3, :3] = l2[:, None, None] * D[:, :, None] * D[:, None, :]
        for a in (0, 1):
            vals[:, a, 2] += -l1 / sigma
            vals[:, 2, a] += -l1 / sigma
        vals[:, 2, 2] += l1 * e
        if self.k_omega:
            r = np.where(self.unb, self.y - e, 0.0)
            om2 = self.omega2(p)
            cross = -2.0 * self.w * r / om2
            vals[:, :3, 3] = D * cross[:, None]
            vals[:, 3, :3] = vals[:, :3, 3]
            vals[:, 3, 3] = -2.0 * self.w * r ** 2 / om2
        return self._accumulate(vals)

    def meat(self, p, hc2=False):
        """sum_i s_i s_i', or sum_i s_i s_i' / (1 - h_i) for HC2."""
        S = self.score_obs(p)
        if hc2:
            S = S / np.sqrt(1.0 - self.leverage(p))[:, None]
        return self._accumulate(S[:, :, None] * S[:, None, :])

    def _hat_pieces(self, p):
        """d_i = d eta_i/d(theta, b, lnsigma) padded to 4 columns, a_i = -l2E_i (the weight of score i in
        the expected information), and the inverse of that information padded with a zero row and
        column for the scratch column and lnomega (excluded, as in HetFracLogit)."""
        e, sigma, _, _, l2e = self._derivs(p)
        D = np.column_stack([self._grad_eta(e, sigma), np.zeros_like(e)])
        a = -l2e
        I = self._accumulate(a[:, None, None] * D[:, :, None] * D[:, None, :])
        k = self.k - self.k_omega
        Ipad = np.zeros((self.k + 1, self.k + 1))
        Ipad[:k, :k] = sym_inv(I[:k, :k])
        return D, a, Ipad

    def leverage(self, p):
        """Diagonal of the hat matrix, h_i = -l2E_i d_i' I^-1 d_i, with d_i = d eta_i/d(theta, b,
        lnsigma) and I the expected information of those parameters (lnomega excluded, as in
        HetFracLogit). The h_i sum to the number of theta, b and lnsigma parameters."""
        D, a, Ipad = self._hat_pieces(p)
        sub = Ipad[self.cols[:, :, None], self.cols[:, None, :]]
        return a * np.einsum("na,nab,nb->n", D, sub, D)

    def cluster_meat(self, p, clusters, cr2=False):
        """sum_g S_g S_g' over clusters (CR0 or CR2): see cluster_scores."""
        Sg = self.cluster_scores(p, clusters, cr2).values
        return Sg.T @ Sg

    def cluster_scores(self, p, clusters, cr2=False):
        """S_g, the summed scores of each cluster, as a DataFrame (one row per cluster label, one column
        per parameter); sum_g S_g S_g' is the CR0 meat. With cr2, each cluster's working residuals are adjusted by
        (I - H_gg)^(-1/2) first (CR2). Score i is x_i u_i with x_i = sqrt(a_i) d_i and u_i = s_i/x_i its
        working residual, so the adjustment rescales the u's of a cluster jointly; lnomega's score is
        adjusted by the same matrix. H_gg[i, j] = sqrt(a_i a_j) d_i' I^-1 d_j. Directions in which
        I - H_gg is singular (a version whose only score is in the cluster, fitted exactly) get zero
        weight, the generalized inverse of Bell and McCaffrey."""
        codes, labels = pd.factorize(np.asarray(clusters))
        if codes.shape[0] != self.y.size or (codes < 0).any():
            raise ValueError("clusters must give one non-missing label per score")
        S = self.score_obs(p)
        if cr2:
            D, a, Ipad = self._hat_pieces(p)
            sub = Ipad[self.cols[:, :, None], self.cols[:, None, :]]
            h = a * np.einsum("na,nab,nb->n", D, sub, D)
            size = np.bincount(codes)[codes]
            one = size == 1                       # one-score clusters: HC2's 1/sqrt(1 - h)
            with np.errstate(divide="ignore", invalid="ignore"):
                S[one] *= np.where(1.0 - h[one] > 1e-10, 1.0 / np.sqrt(1.0 - h[one]), 0.0)[:, None]
            multi = np.flatnonzero(~one)
            order = multi[np.argsort(codes[multi], kind="stable")]
            bounds = np.flatnonzero(np.diff(codes[order])) + 1
            for rows in (np.split(order, bounds) if order.size else []):
                # H_gg from the padded inverse, block by block between the rows' parameter columns
                Dg, sa = D[rows], np.sqrt(np.maximum(a[rows], 0.0))
                Hg = np.array([[Dg[i] @ Ipad[np.ix_(self.cols[r], self.cols[c])] @ Dg[j]
                                for j, c in enumerate(rows)] for i, r in enumerate(rows)]) * np.outer(sa, sa)
                lam, Q = np.linalg.eigh(np.eye(rows.size) - (Hg + Hg.T) / 2)
                inv_sqrt = np.where(lam > 1e-10, 1.0 / np.sqrt(np.clip(lam, 1e-300, None)), 0.0)
                A = (Q * inv_sqrt) @ Q.T
                # eta columns: x_i (A u)_i with x_i = sqrt(a_i) d_i, u_i = l1_i / sqrt(a_i)
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = np.where(sa > 0, S[rows, 0] / (sa * Dg[:, 0]), 0.0)   # l1 / sqrt(a), from the theta column
                S[rows, :3] = (sa * (A @ u))[:, None] * Dg[:, :3]
                S[rows, 3] = A @ S[rows, 3]
        K = self.k + 1
        Sg = np.zeros((codes.max() + 1, K))
        np.add.at(Sg, (np.repeat(codes, 4), self.cols.ravel()), S.ravel())
        return pd.DataFrame(Sg[:, : self.k], index=labels, columns=self.names)

    # ------------------------------------------------------------------ start and fit
    def start(self):
        g, c = self.floor, self.ceiling
        t = np.clip((self.y - g) / (c - g), 0.005, 0.995)
        z = np.where(self.unb, self.y, np.log(t / (1 - t)))
        M, B = len(self.models), len(self.benchmarks)
        a1, a2 = [self.models.index(name) for name in self.anchors]
        # OLS of z on model and benchmark terms with model a1's term set to 0; normal equations by np.add.at
        keep = np.arange(M) != a1
        cm = np.where(keep, np.cumsum(keep) - 1, -1)[self.mi]           # column of each score's model, -1 for a1
        cb = (M - 1) + self.bi
        P = M - 1 + B
        has = cm >= 0
        XtX = np.zeros((P, P))
        np.add.at(XtX, (cb, cb), 1.0)
        np.add.at(XtX, (cm[has], cm[has]), 1.0)
        np.add.at(XtX, (cm[has], cb[has]), 1.0)
        np.add.at(XtX, (cb[has], cm[has]), 1.0)
        Xtz = np.bincount(cb, weights=z, minlength=P) + np.bincount(cm[has], weights=z[has], minlength=P)
        coef = cho_solve(cho_factor(XtX), Xtz)
        th = np.zeros(M)
        th[keep] = coef[: M - 1]
        bh = coef[M - 1 :]
        v1, v2 = self.anchors.values()
        s = (th[a2] - th[a1]) / (v2 - v1)
        theta = (th - th[a1]) / s + v1
        b = (bh + th[a1]) / s - v1
        p0 = [theta[self.free], b, np.full(B, -np.log(s))]
        if self.k_omega:
            resid = (z - th[self.mi] - bh[self.bi])[self.unb]
            p0.append([np.log(np.sqrt(np.mean(resid ** 2)))])
        return np.concatenate(p0)

    def fit(self, start=None, maxiter=1000, gtol=1e-8, cov_type="HC0", clusters=None, method="trust-krylov"):
        """cov_type: "HC0" (default), "HC2", "CR0" or "CR2" (both need `clusters`, one label per score),
        or "nonrobust". method: a SciPy trust-region method using the exact Hessian. "trust-krylov"
        (default) solves each step iteratively (Lanczos) instead of factoring the k x k Hessian, about 3x
        faster than "trust-exact" on the version-level data, to the same optimum (parameters within 2e-6);
        "trust-exact" is kept as a cross-check."""
        t0 = time.perf_counter()
        if start is None:
            p0 = self.start()
        elif isinstance(start, pd.Series):          # e.g. a previous fit's params; missing names from OLS start
            p0 = start.reindex(self.names).fillna(pd.Series(self.start(), index=self.names)).values
        else:
            p0 = np.asarray(start, dtype=float)
        if method not in ("trust-krylov", "trust-exact"):
            raise ValueError(f"method must be trust-krylov or trust-exact, not {method}")
        r = minimize(self.negll, p0, jac=self.grad, hess=lambda p: -self.hessian_ll(p),
                     method=method, options={"maxiter": maxiter, "gtol": gtol})
        r.hess = -self.hessian_ll(r.x)      # Hessian of the negative quasi-log-likelihood at the optimum
        try:
            Hinv = sym_inv(r.hess)
        except np.linalg.LinAlgError:
            lam, Q = np.linalg.eigh(r.hess)
            worst = pd.Series(np.abs(Q[:, 0]), index=self.names).nlargest(5)
            raise np.linalg.LinAlgError(
                f"Hessian not positive definite at the optimum (smallest eigenvalue {lam[0]:.2e}); the parameters "
                f"loading most on that direction: {', '.join(worst.index)}. Units with no finite theta "
                f"(see no_finite_estimate) or benchmarks with too few units are the usual causes.") from None
        V = self.covariance(r.x, Hinv, cov_type, clusters)
        res = FracLogitResult(self, r, V, time.perf_counter() - t0)
        res.cov_type, res.Hinv = cov_type, Hinv
        return res

    def covariance(self, p, Hinv, cov_type="HC0", clusters=None):
        """Covariance of the estimates at p, given Hinv, the inverse of the negative Hessian."""
        if cov_type == "nonrobust":
            return Hinv
        if cov_type in ("HC0", "HC2"):
            return Hinv @ self.meat(p, hc2=cov_type == "HC2") @ Hinv
        if cov_type in ("CR0", "CR2"):
            if clusters is None:
                raise ValueError(f'cov_type="{cov_type}" requires clusters')
            return Hinv @ self.cluster_meat(p, clusters, cr2=cov_type == "CR2") @ Hinv
        raise ValueError(f"cov_type must be HC0, HC2, CR0, CR2 or nonrobust, not {cov_type}")


class FracLogitResult:
    def __init__(self, model, r, V, seconds):
        self.model = model
        self.params = pd.Series(r.x, index=model.names)
        self.cov = pd.DataFrame(V, index=model.names, columns=model.names)
        self.bse = pd.Series(np.sqrt(np.diag(V)), index=model.names)
        self.llf = -r.fun
        self.nit = r.nit
        self.max_grad = np.abs(r.jac).max()
        self.message = r.message
        # trust-exact can stop at the optimum without meeting gtol (1e-8) when rounding error keeps its
        # model of the objective from predicting further improvement; a gradient this small is converged
        self.converged = bool(r.success or self.max_grad < GTOL_ACCEPT)
        self.seconds = seconds

    def theta(self):
        """theta of every model, anchors included."""
        return pd.Series(self.model.split(self.params.values)[0], index=self.model.models)
