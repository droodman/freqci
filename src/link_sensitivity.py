"""How much do the ECIs depend on the link function, without and with the chance floor?

The fractional logit has E[score] = floor + (ceiling - floor) F(eta), eta = (theta_m + b_k) / sigma_k, with F logistic.
Here F is also the normal CDF (probit), the Cauchy CDF (cauchit), 1 - exp(-exp(eta)) (complementary log-log: a long
tail of easy tasks) and exp(-exp(-eta)) (log-log: a long tail of hard tasks), the links of METR's robustness table
(https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/). Same quasi-likelihood (Bernoulli), same
anchors (Claude 3.5 Sonnet = 130, GPT-5 = 150), same data: Epoch's sample, model level, as in "My ECI betabinom.py".
  unfloored   on Epoch's chance-corrected score, performance = clip((raw - floor) / (ceiling - floor), 0, 1); mean F(eta)
  floored     on the raw score, with the floor and ceiling in the mean
On a benchmark with floor 0 and ceiling 1 the two are the same model, so they differ only through the benchmarks with a
floor (or a ceiling below 1): there the unfloored fit treats a score at chance as a score of exactly 0, with variance
F(1 - F) -> 0, while the floored fit gives it the variance of guessing.

Sensitivity: each link's ECIs against the logit's, over the models that are not anchors: correlations, the root mean
square and mean absolute difference, and the RMS difference left after the best straight-line map from one to the other
(the anchors fix location and scale by two models only, so part of a difference can be a difference in units).

Run from the project root: python src/link_sensitivity.py
Writes output/link_sensitivity/eci_by_link.csv (one row per model, a column per fit) and link_sensitivity.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, log_ndtr, ndtr, ndtri
from scipy.stats import spearmanr

src = Path(__file__).resolve().parent
here = src.parent
if str(src) not in sys.path:
    sys.path.insert(0, str(src))
import eci_data
from fraclogit import FracLogit

outdir = here / "output" / "link_sensitivity"
outdir.mkdir(parents=True, exist_ok=True)

# each link: F, log F, log(1 - F), F', F'', and F^-1 (for starting values)
_phi = lambda e: np.exp(-e * e / 2) / np.sqrt(2 * np.pi)
LINKS = {
    "logit": (expit, lambda e: -np.logaddexp(0, -e), lambda e: -np.logaddexp(0, e), lambda e: expit(e) * expit(-e),
              lambda e: expit(e) * expit(-e) * (1 - 2 * expit(e)), lambda t: np.log(t / (1 - t))),
    "probit": (ndtr, log_ndtr, lambda e: log_ndtr(-e), _phi, lambda e: -e * _phi(e), ndtri),
    "cauchit": (lambda e: np.arctan2(1, -e) / np.pi, lambda e: np.log(np.arctan2(1, -e) / np.pi), lambda e: np.log(np.arctan2(1, e) / np.pi),
                lambda e: 1 / (np.pi * (1 + e * e)), lambda e: -2 * e / (np.pi * (1 + e * e) ** 2), lambda t: np.tan(np.pi * (t - .5))),
    "cloglog": (lambda e: -np.expm1(-np.exp(e)), lambda e: np.log(-np.expm1(-np.exp(e))), lambda e: -np.exp(e),
                lambda e: np.exp(e - np.exp(e)), lambda e: np.exp(e - np.exp(e)) * (1 - np.exp(e)), lambda t: np.log(-np.log1p(-t))),
    "loglog": (lambda e: np.exp(-np.exp(-e)), lambda e: -np.exp(-e), lambda e: np.log(-np.expm1(-np.exp(-e))),
               lambda e: np.exp(-e - np.exp(-e)), lambda e: np.exp(-e - np.exp(-e)) * (np.exp(-e) - 1), lambda t: -np.log(-np.log(t))),
}


class FracLink(FracLogit):
    """FracLogit with the logistic function replaced by another link (bounded scores only)."""

    def __init__(self, *args, link="logit", **kwargs):
        super().__init__(*args, **kwargs)
        assert not self.unb.any()
        self.F, self.logF, self.log1mF, self.f, self.df, self.Finv = LINKS[link]

    def eta(self, p):
        """As FracLogit.eta(), bounded: a trial step of the optimizer can make sigma underflow to 0, and then the Hessian is not
        finite. The bounds are far outside any fit (at |eta| = 1e6 every link's derivatives are 0)."""
        theta, b, lns = self.split(p)
        sigma = np.exp(np.clip(lns[self.bi], -30, 30))
        return np.clip((theta[self.mi] + b[self.bi]) / sigma, -1e6, 1e6), sigma

    def mean(self, p):
        return self.floor + (self.ceiling - self.floor) * self.F(self.eta(p)[0])

    def loglikeobs(self, p):
        e, _ = self.eta(p)
        y, g, c = self.y, self.floor, self.ceiling
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            q = self.F(e)
            logp = np.where(g > 0, np.log(g + (c - g) * q), np.log(c) + self.logF(e))
            log1mp = np.where(c < 1, np.log(1.0 - g - (c - g) * q), np.log(1.0 - g) + self.log1mF(e))
            # a term with weight 0 (y = 0 or y = 1) contributes 0 even where its log is -inf
            return self.w * (np.where(y > 0, y * logp, 0.0) + np.where(y < 1, (1.0 - y) * log1mp, 0.0))

    def _derivs(self, p):
        e, sigma = self.eta(p)
        g, c = self.floor, self.ceiling
        with np.errstate(over="ignore", invalid="ignore"):
            q = np.clip(self.F(e), 1e-15, 1 - 1e-15)
            dp, dpp = (c - g) * np.nan_to_num(self.f(e)), (c - g) * np.nan_to_num(self.df(e))
        mu = g + (c - g) * q
        v = mu * (1 - mu)
        ratio = dp / v
        r = self.y - mu
        return e, sigma, self.w * r * ratio, self.w * (-dp * ratio + r * (dpp / v - ratio ** 2 * (1 - 2 * mu))), self.w * (-dp * ratio)

    def start(self):
        """As FracLogit.start(), with the link's own inverse in place of the logit."""
        y0 = self.y
        t = np.clip((self.y - self.floor) / (self.ceiling - self.floor), 0.005, 0.995)
        z = self.Finv(t)
        self.y, self.unb = z, np.ones(z.size, bool)     # FracLogit.start() takes unbounded rows as already on the eta scale
        try:
            return super().start()
        finally:
            self.y, self.unb = y0, np.zeros(z.size, bool)


if __name__ == "__main__":
    df = eci_data.load()
    data = {"unfloored": dict(y=df["performance"], floor=0.0, ceiling=1.0), "floored": dict(y=df["raw"], floor=df["floor"], ceiling=df["ceiling"])}
    with_floor = df["floor"] > 0
    print(f"{len(df)} scores, {df['model'].nunique()} models, {df['benchmark'].nunique()} benchmarks; {df.loc[with_floor, 'benchmark'].nunique()} benchmarks with a floor "
          f"({with_floor.sum()} scores), {df.loc[df['ceiling_epoch'] < 1, 'benchmark'].nunique()} with a ceiling below 1; "
          f"performance exactly 0: {(df['performance'] == 0).sum()} scores, at most 0.05: {(df['performance'] <= .05).sum()} "
          f"({(with_floor & (df['performance'] <= .05)).sum()} of them on benchmarks with a floor)")

    eci, fits, params = {}, [], {}
    for variant, kw in data.items():
        for link in LINKS:
            m = FracLink(kw["y"], df["model"], df["benchmark"], floor=kw["floor"], ceiling=kw["ceiling"], link=link)
            res = m.fit(start=params.get(link), method="trust-exact")   # the floored fit starts from the unfloored fit of the same link
            params[link] = res.params
            eci[(variant, link)] = 130 + 20 * (res.theta() - 1)
            mu = m.mean(res.params.values)
            fits.append({"variant": variant, "link": link, "converged": res.converged, "iterations": res.nit, "quasi_loglik": res.llf,
                         "rms_residual": np.sqrt(np.mean((m.y - mu) ** 2)), "eci_min": eci[(variant, link)].min(), "eci_max": eci[(variant, link)].max()})
            print(f"{variant:10s} {link:8s} converged {res.converged}, {res.nit:3d} iterations, quasi-log-likelihood {res.llf:.3f}, {res.seconds:.1f} s")
    eci = pd.DataFrame(eci)
    eci.columns = [f"{v}_{l}" for v, l in eci.columns]
    eci.index.name = "model"

    # check: the logit fits are those of "My ECI betabinom.py"
    tbl = pd.read_csv(here / "output" / "betabinom" / "model_tbl_betabinom.csv", index_col="model").reindex(eci.index)
    print(f"logit fits against model_tbl_betabinom.csv: largest difference {np.abs(eci['unfloored_logit'] - tbl['eci_fl']).max():.2e} (unfloored), "
          f"{np.abs(eci['floored_logit'] - tbl['eci_flf']).max():.2e} (floored)")

    # exposure of each model to scores at chance: its scores with performance at most 0.05 on benchmarks that have a floor
    low = (with_floor & (df["performance"] <= .05)).groupby(df["model"]).sum().reindex(eci.index)
    eci.assign(n_scores=df.groupby("model").size(), n_at_chance=low).round(3).to_csv(outdir / "eci_by_link.csv")

    free = ~eci.index.isin(["Claude 3.5 Sonnet", "GPT-5"])
    rows = []
    for variant in data:
        base = eci.loc[free, f"{variant}_logit"]
        for link in [l for l in LINKS if l != "logit"]:
            x = eci.loc[free, f"{variant}_{link}"]
            dev = x - base
            line = np.polyfit(base, x, 1)
            band = {f"rms_{name}": np.sqrt((dev[sel] ** 2).mean()) for name, sel in (("below130", base < 130), ("130to150", (base >= 130) & (base <= 150)), ("above150", base > 150))}
            rows.append({"variant": variant, "link": link, "pearson": np.corrcoef(base, x)[0, 1], "spearman": spearmanr(base, x)[0],
                         "rms_dev": np.sqrt((dev ** 2).mean()), "mean_abs_dev": dev.abs().mean(), "max_abs_dev": dev.abs().max(),
                         "rms_after_line": np.sqrt(((x - np.polyval(line, base)) ** 2).mean()), "slope": line[0], **band,
                         "corr_absdev_at_chance": np.corrcoef(dev.abs(), low[free])[0, 1],
                         "mean_abs_dev_some_at_chance": dev.abs()[low[free] > 0].mean(), "mean_abs_dev_none_at_chance": dev.abs()[low[free] == 0].mean()})
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "link_sensitivity.csv", index=False)
    pd.DataFrame(fits).to_csv(outdir / "fits.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n{free.sum()} models that are not anchors; {int((low[free] > 0).sum())} of them have a score at chance on a benchmark with a floor")
    print(out.round(3).to_string(index=False))
    print("-> output/link_sensitivity/eci_by_link.csv, link_sensitivity.csv, fits.csv")
