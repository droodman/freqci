"""Did the frontier jump, or speed up, when OpenAI released o1-preview (BREAK = 12 Sep 2024)?

Broken trend in release date t (years) for the frontier models of data/frontier_models.csv:
    ability_i = a + b t_i + jump D_i + slope_change D_i (t_i - BREAK),   D_i = 1[t_i >= BREAK]
Data: the model-level sample of all_versions_fit.py (Epoch's sample, floor violators and inestimable models dropped).
Each model is dated by its earliest version in the sample.

One stage. The floored fractional logit with each frontier model's ability replaced by the line; every other
model keeps its own ability. The anchors, Claude 3.5 Sonnet and GPT-5, keep their own abilities fixed at 1 and 2 and
are left off the line: that only fixes the units (one location, one scale), so the fit and the score tests do not
depend on it, and ECI = 130 + 20 (ability - 1) keeps its usual meaning. Clusters: model for frontier models (a model's
deviation from the line is shared by all its scores), model x benchmark otherwise; CR0.
  Tests: robust score (Lagrange multiplier) tests of jump = 0, slope_change = 0 and both, each from a fit with the
  restriction imposed. They do not depend on the normalization. Robust Wald SEs are also reported for the
  coefficients and for two unit-free ratios: acceleration (slope after / slope before) and the jump in years of
  pre-break progress (jump / slope before).
  Omitting each model's deviation from the line inside the logistic slightly flattens benchmark curves; for these
  data the bias in the slope change is of order 0.03 ECI/yr.

Two stage, for comparison. OLS of the frontier models' model-level ECIs on the line (anchors included), with
covariance (X'X)^-1 X' M X (X'X)^-1, M = V - diag(V) + diag(r^2) n/(n - k): HC1 plus the off-diagonal of the ECI
covariance V. Its t statistics depend somewhat on the choice of anchors.

Writes output/o1_break/o1_break.csv and output/figures/o1_break.png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, norm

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

outdir = here / "output" / "o1_break"
outdir.mkdir(parents=True, exist_ok=True)
BREAK = pd.Timestamp("2024-09-12")
TERMS = ["level at break", "slope before (ECI/yr)", "jump", "slope change (ECI/yr)"]


def design(dates):
    """Columns: constant, years since BREAK, D, D x years since BREAK; the constant is the pre-break trend's
    value at BREAK."""
    t = ((pd.to_datetime(pd.Series(dates)) - BREAK).dt.days / 365.25).to_numpy()
    d = (t >= 0).astype(float)
    return np.column_stack([np.ones_like(t), t, d, d * t])


def to_eci(beta):
    """Line coefficients from ability units to ECI units."""
    return np.array([130 + F.TO_ECI * (beta[0] - 1), *(F.TO_ECI * beta[1:])])


# ---------------------------------------------------------------------- two stage
def two_stage(eci, V, X):
    """OLS with covariance (X'X)^-1 X' M X (X'X)^-1, M = V off its diagonal + HC1-scaled squared residuals."""
    bread = np.linalg.inv(X.T @ X)
    b = bread @ X.T @ eci
    r = eci - X @ b
    n, k = X.shape
    M = V - np.diag(np.diag(V)) + np.diag(r ** 2 * n / (n - k))
    return b, bread @ X.T @ M @ X @ bread


# ---------------------------------------------------------------------- one stage
class OneStage:
    """FracLogit with the abilities of the (non-anchor) frontier models replaced by X beta[cols]. Parameters q:
    the free abilities of the other models, beta[cols], then the benchmark parameters; the FracLogit parameter
    vector is p = T q."""

    def __init__(self, m, frontier, X):
        self.m, self.X = m, X
        free = [n.removeprefix("model_") for n in m.names[: m.nf]]
        self.f_pos = np.array([free.index(u) for u in frontier])
        self.o_pos = np.array([i for i, u in enumerate(free) if u not in set(frontier)])

    def T(self, cols):
        m, n1, kb = self.m, len(self.o_pos), len(cols)
        T = np.zeros((m.k, n1 + kb + m.k - m.nf))
        T[self.o_pos, np.arange(n1)] = 1.0
        T[np.ix_(self.f_pos, n1 + np.arange(kb))] = self.X[:, cols]
        T[m.nf:, n1 + kb:] = np.eye(m.k - m.nf)
        return T

    def q_from(self, p, beta, cols):
        """q for parameter vector p (other models' abilities and benchmark parameters) and line beta[cols]."""
        return np.concatenate([p[self.o_pos], beta[cols], p[self.m.nf:]])

    def fit(self, cols, p0, beta0):
        T, m = self.T(cols), self.m
        r = minimize(lambda q: m.negll(T @ q), self.q_from(p0, beta0, cols), jac=lambda q: T.T @ m.grad(T @ q),
                     hess=lambda q: T.T @ -m.hessian_ll(T @ q) @ T, method="trust-krylov",
                     options={"maxiter": 1000, "gtol": 1e-8})
        beta = np.zeros(4)
        beta[cols] = r.x[len(self.o_pos): len(self.o_pos) + len(cols)]
        return T @ r.x, beta, r

    def pieces(self, p, clusters):
        """Score of the negative quasi-log-likelihood, its Hessian and the CR0 meat, all in the full model's q."""
        T, m = self.T([0, 1, 2, 3]), self.m
        Sg = m.cluster_scores(p, clusters).values @ T
        return T.T @ m.grad(p), T.T @ -m.hessian_ll(p) @ T, Sg.T @ Sg

    def beta_rows(self):
        return len(self.o_pos) + np.arange(4)


def score_test(s, H, B, R):
    """Robust score statistic s' Hi R' (R Hi B Hi R')^-1 R Hi s, at the restricted estimate."""
    Hi = np.linalg.inv(H)
    a = R @ Hi @ s
    return float(a @ np.linalg.solve(R @ Hi @ B @ Hi @ R.T, a))


def ratios(b, cov):
    """Acceleration (slope after / slope before) and jump in years of pre-break progress, with delta-method SEs.
    Unit-free: the same under any normalization."""
    acc, yrs = (b[1] + b[3]) / b[1], b[2] / b[1]
    g_acc = np.array([0, -b[3] / b[1] ** 2, 0, 1 / b[1]])
    g_yrs = np.array([0, -b[2] / b[1] ** 2, 1 / b[1], 0])
    return [("acceleration (after/before)", acc, np.sqrt(g_acc @ cov @ g_acc), 1.0),
            ("jump in years of pre-break progress", yrs, np.sqrt(g_yrs @ cov @ g_yrs), 0.0)]


if __name__ == "__main__":
    # ------------------------------------------------------------------ data and the model-level fit
    df, _ = F.estimation_sample(eci_data.load(check=False), "model")
    res, eci, _ = F.fit(df, "model", F.ANCHOR_MODELS)
    m = res.model
    date = pd.to_datetime(df["date"]).groupby(df["model"]).min()
    is_front = df.groupby("model")["frontier"].first().astype(bool)
    front_all = [u for u in eci.index if is_front[u]]                   # 52, anchors included
    front = [u for u in front_all if u not in F.ANCHOR_MODELS]          # 50, on the line in the one-stage fit
    rows = []

    # ------------------------------------------------------------------ two stage
    names = [f"model_{u}" for u in front_all]
    V = F.TO_ECI ** 2 * res.cov.reindex(index=names, columns=names, fill_value=0.0).values
    X2 = design(date[front_all])
    b2, cov2 = two_stage(eci[front_all].values, V, X2)
    se2 = np.sqrt(np.diag(cov2))
    rows += [{"method": "two-stage OLS", "statistic": t, "estimate": b, "se": s, "p_wald": 2 * norm.sf(abs(b / s)) if j else np.nan}
             for j, (t, b, s) in enumerate(zip(TERMS, b2, se2))]
    rows += [{"method": "two-stage OLS", "statistic": t, "estimate": e, "se": s, "p_wald": 2 * norm.sf(abs((e - h0) / s))}
             for t, e, s, h0 in ratios(b2, cov2)]

    # ------------------------------------------------------------------ one stage
    os_ = OneStage(m, front, design(date[front]))
    clusters = np.where(np.isin(np.array(m.models)[m.mi], front), np.array(m.models)[m.mi],
                        np.array(m.models)[m.mi] + "|" + np.array(m.benchmarks)[m.bi])
    beta_start = np.linalg.lstsq(os_.X, res.theta()[front].values, rcond=None)[0]
    p1, beta1, r1 = os_.fit([0, 1, 2, 3], res.params.values, beta_start)
    s, H, B = os_.pieces(p1, clusters)
    Hi = np.linalg.inv(H)
    br = os_.beta_rows()
    cov_beta = (Hi @ B @ Hi)[np.ix_(br, br)]
    J = np.diag([F.TO_ECI] * 4)
    b1, cov1 = to_eci(beta1), J @ cov_beta @ J
    se1 = np.sqrt(np.diag(cov1))
    print(f"one-stage fit: converged {r1.success or np.abs(r1.jac).max() < 1e-6}, iterations {r1.nit}, "
          f"quasi-log-likelihood {-r1.fun:.2f} (model-level fit {res.llf:.2f}); {len(front)} frontier models on the line, "
          f"{len(set(clusters))} clusters")

    # score tests: restricted fits, then the full model's score at each
    tests = {"jump = 0": [0, 1, 3], "slope change = 0": [0, 1, 2], "jump = slope change = 0": [0, 1]}
    p_score = {}
    for label, cols in tests.items():
        pr, betar, rr = os_.fit(cols, p1, beta1)
        s, H, B = os_.pieces(pr, clusters)
        R = np.zeros((4 - len(cols), H.shape[0]))
        for i, c in enumerate(sorted(set(range(4)) - set(cols))):
            R[i, br[c]] = 1.0
        lm = score_test(s, H, B, R)
        p_score[label] = (lm, R.shape[0], chi2.sf(lm, R.shape[0]))
        rows.append({"method": "one-stage", "statistic": f"score test: {label}", "estimate": lm, "df": R.shape[0],
                     "p_score": p_score[label][2]})
    rows += [{"method": "one-stage", "statistic": t, "estimate": b, "se": se, "p_wald": 2 * norm.sf(abs(b / se)) if j else np.nan}
             for j, (t, b, se) in enumerate(zip(TERMS, b1, se1))]
    rows += [{"method": "one-stage", "statistic": t, "estimate": e, "se": se, "p_wald": 2 * norm.sf(abs((e - h0) / se))}
             for t, e, se, h0 in ratios(b1, cov1)]

    out = pd.DataFrame(rows)
    out.round(4).to_csv(outdir / "o1_break.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\nbreak at {BREAK:%d %b %Y}\n")
    print(out.round(3).to_string(index=False, na_rep=""))

    # ------------------------------------------------------------------ figure
    BLUE, ORANGE, GRAY, INK = "#2a78d6", "#ff7a00", "#c8c7c1", "#55534e"
    plt.rcParams["font.family"] = "LM Roman 10"
    grid = pd.date_range(date[front_all].min(), date[front_all].max(), freq="D")
    Xg = design(grid)
    pre, post = grid < BREAK, grid >= BREAK
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(date[front_all], eci[front_all], yerr=1.645 * np.sqrt(np.diag(V)), fmt="o", ms=4, color=ORANGE,
                mec="white", mew=0.4, elinewidth=1, capsize=0, label="frontier model (own ECI), 90% CI")
    band = 1.645 * np.sqrt(np.einsum("ij,jk,ik->i", Xg, cov1, Xg))
    for part in (pre, post):
        ax.fill_between(grid[part], (Xg @ b1 - band)[part], (Xg @ b1 + band)[part], color=BLUE, alpha=0.15, lw=0)
    for b, color, ls, label in ((b1, BLUE, "-", "one-stage line, 90% band"), (b2, INK, "--", "two-stage OLS")):
        ax.plot(grid[pre], (Xg @ b)[pre], color=color, lw=1.4, ls=ls, label=label)
        ax.plot(grid[post], (Xg @ b)[post], color=color, lw=1.4, ls=ls)
    ax.axvline(BREAK, color=GRAY, lw=1)
    ax.set(xlabel="release date", ylabel="ECI, floored fractional logit by model")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color=GRAY, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(here / "output" / "figures" / "o1_break.png", dpi=150, bbox_inches="tight")
    print("\n-> output/o1_break/o1_break.csv, output/figures/o1_break.png")
