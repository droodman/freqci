"""
Monte Carlo comparison of estimators of the floored 2PL, with and without unbounded (ELO-type)
scores. All share the mean and, for the unbounded scores, the normal model with one omega:

    FL         unweighted fractional logit
    FL-2s      two-stage: weights N_resid_b = sum p(1-p) / sum e^2 by benchmark, from FL's residuals
    FL-2s-com  the same with one common weight (with ELO scores only; without them it equals FL)
    Binomial   fractional logit weighted by the trial counts N_b, on scores rounded to the 1/N_b grid
    BetaBin    beta-binomial, the dispersions shrunk toward a common mean as in "My ECI betabinom.py"

The first four are linear exponential family quasi-likelihoods, consistent if the mean is right;
the beta-binomial also needs its distribution to be right.

Everything is simulated on the real design: the models, benchmarks, coverage, trial counts and
chance floors and ceilings of the real data, plus (optionally) ten ELO-type benchmarks covering
15-60 models released in 18-month windows. The truth is the bounded-only beta-binomial fit to the
real data. Three data-generating processes for the bounded scores:

    (a) beta-binomial: pi ~ Beta(p phi, (1-p) phi), count ~ Binomial(N, pi)
    (b) not beta-binomial, same mean and about the same variance: pi = (1 - lambda) p +
        lambda Bernoulli(p) with lambda = sqrt(rho), a two-point mixing distribution; then on
        benchmarks with repeated runs each question's outcome is the same across runs with
        probability 0.8 and redrawn otherwise; on partial-credit benchmarks each task scores
        Beta(2 pi, 2 (1 - pi)); elsewhere count ~ Binomial(N, pi)
    (c) as (a), but the mean is not a 2PL: the index of model m on benchmark b gains a fixed
        model-by-family term u_mf, drawn once with SD 0.15 (3 ECI points) and centred within each
        model, so theta_m is the model's average over the families it is scored on. The ELO-type
        benchmarks are a family of their own.

The ELO scores are y = (theta_m + u_m,ELO + beta_b)/sigma_b + e, e ~ N(0, 25 ELO points), in
logits (400/ln 10 ELO points each). Standard errors are reported four ways: HC0, HC2 and
HC3 sandwich, and inverse Hessian. Leverages are capped at 0.99.
"""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker process
    os.environ.setdefault(v, "1")

import importlib.util
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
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


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, src / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


myeci = load("myeci", "My ECI.py")
bbmod = load("bbmod", "My ECI betabinom.py")

REPS = 200
CONFIGS = [(dgp, elo) for dgp in "abc" for elo in (False, True)]   # (DGP, with ELO-type benchmarks)   # (DGP, with ELO-type benchmarks)
N_ELO = 10
LOGIT = np.log(10) / 400           # logits per ELO point
OMEGA = 25 * LOGIT
KAPPA = 0.8                        # DGP (b): probability a question's outcome carries over to another run
U_SD = 0.15                        # DGP (c): SD of the model-by-family terms, in theta units
FIXED = {"model_Claude 3.5 Sonnet": 1.0, "model_GPT-5": 2.0}
TO_ECI = 20.0                      # ECI points per unit of theta, given the two fixed models
PARTIAL = {"DTBench", "LMCA", "WeirdML", "METR Time Horizons", "Balrog", "DeepResearch Bench", "ARC-AGI", "ARC-AGI-2",
           "FrontierCode", "Lech Mazur Writing", "APEX-Agents", "GDPval", "PostTrainBench", "MirrorCode", "GSO-Bench", "WeirdML v3"}
FAMILY = {
    "math": ["FrontierMath-2025-02-28-Private", "FrontierMath-Tier-4-2025-07-01-Private", "FrontierMath-Tier-4-v2-Private",
             "FrontierMath-Tiers-1-3-v2-Private", "MATH level 5", "OTIS Mock AIME 2024-2025", "GSM8K", "ProofBench"],
    "knowledge": ["GPQA diamond", "MMLU", "HLE", "SimpleQA Verified", "TriviaQA", "ScienceQA", "ARC AI2", "OpenBookQA",
                  "CL-bench", "CL-bench Life", "Surface Evolver Bench"],
    "agentic": ["SWE-Bench verified", "Aider polyglot", "Cybench", "Terminal Bench", "The Agent Company", "OSWorld",
                "OSWorld 2.0", "GSO-Bench", "DeepSWE", "MirrorCode", "FrontierCode", "FrontierSWE", "APEX-Agents",
                "Remote Labor Index", "GDPval", "PostTrainBench", "METR Time Horizons", "ExploitBench", "WeirdML",
                "DeepResearch Bench", "DTBench", "CadEval", "Balrog", "EBR-bench", "WeirdML v3", "SpireClimb"],
    "reasoning": ["ARC-AGI", "ARC-AGI-2", "Chess Puzzles", "Mystery Game Puzzles", "SimpleBench", "VPCT", "GeoBench",
                  "Fiction.LiveBench", "BBH", "ANLI", "LMCA", "Furniture Assembly"],
    "language": ["HellaSwag", "LAMBADA", "PIQA", "Winogrande", "Lech Mazur Writing"],
}
FAMILY_OF = {b: f for f, bs in FAMILY.items() for b in bs}


def design(d):
    X = pd.get_dummies(d[["model", "benchmark"]], columns=["model", "benchmark"], dtype=float)
    Z = pd.get_dummies(d["benchmark"], prefix="benchmark", dtype=float)
    offset = sum(value * X.pop(name) for name, value in FIXED.items())
    return X, Z, offset


def build():
    """The truth (bounded-only beta-binomial fit to the real data) and the designs."""
    rng = np.random.default_rng(20261027)
    df = eci_data.load()   # raw scores from benchmark_data.zip, cells as in eci_benchmarks.csv
    counts = pd.read_csv(here / "data" / "benchmark_counts.csv").set_index("benchmark")
    benchmarks = sorted(df["benchmark"].unique())
    assert set(benchmarks) <= set(FAMILY_OF), set(benchmarks) - set(FAMILY_OF)
    X, Z, offset = design(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fl = myeci.HetFracLogit(df["performance"], X, Z, offset=offset).fit(disp=False)
        flf = myeci.HetFracLogit(df["raw"], X, Z, offset=offset, floor=df["floor"], ceiling=df["ceiling"]).fit(start_params=fl.params, disp=False)
        # trial counts as in "My ECI betabinom.py"
        p_fl = flf.model._mean(flf.params)[2]
        g = pd.DataFrame({"benchmark": df["benchmark"], "e2": (df["raw"] - p_fl) ** 2, "pq": p_fl * (1 - p_fl)}).groupby("benchmark")
        N_resid = (g["pq"].sum() / g["e2"].sum()).reindex(benchmarks)
        N_table = (counts["questions"] * counts["runs"]).reindex(benchmarks)
        N_used = N_table.where(N_table >= N_resid, N_resid).round()
        rho0 = ((N_used / N_resid - 1) / (N_used - 1)).clip(1e-4, 0.5)
        lnphi0 = np.log((1 - rho0) / rho0)
        start = np.concatenate([flf.params, lnphi0.values, [lnphi0.mean(), np.log(lnphi0.std())]])
        bb = bbmod.BetaBinomialIRT(df["raw"], X, Z, df["benchmark"].map(N_used), df["floor"], df["ceiling"], offset=offset).fit(start_params=start, disp=False)
    truth = pd.Series(bb.params, index=bb.model.exog_names)
    eta_true, _, _, p_true, phi_true, _ = bb.model._pieces(bb.params)
    models = sorted(df["model"].unique())
    theta = pd.concat([truth[[f"model_{m}" for m in models if f"model_{m}" not in FIXED]], pd.Series(FIXED)])
    theta.index = theta.index.str.removeprefix("model_")

    # ELO-type benchmarks
    release = pd.to_datetime(df.groupby("model")["date"].first())
    rows, elo = [], {}
    for k in range(N_ELO):
        name = f"ELO-sim {k + 1:02d}"
        start_date = pd.Timestamp("2023-01-01") + pd.Timedelta(int(rng.integers(0, 3 * 365)), unit="D")
        pool = release.index[(release >= start_date) & (release < start_date + pd.Timedelta(548, unit="D"))]
        covered = rng.choice(pool, size=min(len(pool), int(rng.integers(15, 61))), replace=False)
        a = rng.uniform(100, 250) * LOGIT                      # logits per unit of theta
        elo[name] = dict(a=a, beta=-theta[covered].mean(), lnsigma=-np.log(a), n=len(covered))
        rows += [dict(model=m, benchmark=name) for m in covered]
    elo = pd.DataFrame(elo).T
    sim = pd.DataFrame(rows)
    sim["mean"] = (sim["model"].map(theta) + sim["benchmark"].map(elo["beta"])) * sim["benchmark"].map(elo["a"])

    bnd = df[["model", "benchmark", "floor", "ceiling"]].assign(unbounded=False, trials=df["benchmark"].map(N_used).values,
                                                                p=p_true, phi=phi_true, mean=np.nan)
    runs = bnd["benchmark"].map(counts["runs"]).fillna(1).astype(int)
    bnd["kind"] = np.where(runs > 1, "runs", np.where(bnd["benchmark"].isin(PARTIAL), "partial", "plain"))
    bnd["runs"] = runs.values
    bnd["nq"] = np.where(bnd["kind"] == "runs", bnd["benchmark"].map(counts["questions"]), bnd["trials"]).astype(int)
    both = pd.concat([bnd, sim.assign(floor=0.0, ceiling=1.0, unbounded=True, trials=1.0, p=np.nan, phi=np.nan,
                                      kind="elo", runs=1, nq=1)], ignore_index=True)
    both["family"] = both["benchmark"].map(FAMILY_OF).fillna("elo")

    # DGP (c): fixed model-by-family terms, centred within each model over its families
    mf = both[["model", "family"]].drop_duplicates()
    mf["u"] = rng.normal(0.0, U_SD, len(mf))
    mf["u"] -= mf.groupby("model")["u"].transform("mean")
    u_mf = both.merge(mf, on=["model", "family"], how="left")["u"].values
    sigma_true = np.exp(both["benchmark"].map(truth.filter(like="lnsigma_benchmark_").rename(lambda s: s.removeprefix("lnsigma_benchmark_")))
                        .fillna(both["benchmark"].map(elo["lnsigma"])).astype(float).values)
    u_rows = both["unbounded"].values
    eta_c = np.where(u_rows, 0.0, np.concatenate([eta_true, np.zeros(len(sim))]) + u_mf / sigma_true)
    q_c = np.clip(1 / (1 + np.exp(-eta_c)), 1e-15, 1 - 1e-15)
    both["p_c"] = np.where(u_rows, np.nan, both["floor"] + (both["ceiling"] - both["floor"]) * q_c)
    both["mean_c"] = np.where(u_rows, both["mean"] + u_mf / sigma_true, np.nan)

    def designs(bd):
        Xa, Za, off = design(bd)
        Zd = Za[[f"benchmark_{b}" for b in benchmarks]]      # dispersion equation: bounded benchmarks only
        k_omega = int(bd["unbounded"].any())
        fl_names = list(Xa.columns) + [f"lnsigma_{c}" for c in Za.columns] + ["lnomega"] * k_omega
        true_fl = pd.Series(np.nan, index=fl_names)
        true_fl.update(truth)
        if k_omega:
            for b, r in elo.iterrows():
                true_fl[f"benchmark_{b}"], true_fl[f"lnsigma_benchmark_{b}"] = r["beta"], r["lnsigma"]
            true_fl["lnomega"] = np.log(OMEGA)
        bb_names = fl_names[: len(fl_names) - k_omega] + [f"lnphi_{c}" for c in Zd.columns] + ["lnphi_mu", "lnphi_lntau"] + ["lnomega"] * k_omega
        true_bb = pd.Series(np.nan, index=bb_names)
        true_bb.update(true_fl)
        true_bb.update(truth)
        assert not true_fl.isna().any() and not true_bb.isna().any()
        return dict(both=bd.reset_index(drop=True), Xa=Xa.reset_index(drop=True), Za=Za.reset_index(drop=True),
                    Zd=Zd.reset_index(drop=True), offset=np.asarray(off), true_fl=true_fl, true_bb=true_bb)

    free = [m for m in models if f"model_{m}" not in FIXED]
    return dict(designs={True: designs(both), False: designs(both[~both["unbounded"]])}, elo=elo,
                theta=theta[free], covered=sorted(set(sim["model"]) & set(free)), free=free)


S = None


def init(setup):
    global S
    S = setup
    warnings.simplefilter("ignore")


def draw_bounded(d, dgp, rng):
    p = d["p_c" if dgp == "c" else "p"].values
    phi, N = d["phi"].values, d["trials"].values
    if dgp in ("a", "c"):
        pi = rng.beta(p * phi, (1 - p) * phi)
        return rng.binomial(N.astype(int), pi) / N
    lam = np.sqrt(1.0 / (1.0 + phi))
    pi = (1 - lam) * p + lam * (rng.random(len(p)) < p)
    y = rng.binomial(N.astype(int), pi) / N                      # "plain"
    for i in np.flatnonzero(d["kind"].values != "plain"):
        nq, R = d["nq"].values[i], d["runs"].values[i]
        if d["kind"].values[i] == "runs":
            t = rng.random(nq) < pi[i]
            K = rng.binomial(R, KAPPA, nq)
            y[i] = (np.sum(K * t) + rng.binomial(R - K, pi[i]).sum()) / (nq * R)
        else:
            y[i] = rng.beta(2 * pi[i], 2 * (1 - pi[i]), nq).mean()
    return y


def leverage(model, params, Hinv):
    """h_i = -l2_i d_i' (-H)^-1 d_i, with d_i = d eta_i / d params and l2_i the expected second derivative
    of observation i's log-likelihood in eta_i; for a GLM, the diagonal of the hat matrix."""
    k, m = model.k_mean, model.k_scale
    if isinstance(model, bbmod.BetaBinomialIRT):
        eta, sigma, q, p, phi, _ = model._pieces(params)
        dp = (model.ceiling - model.floor) * q * (1 - q)
        N, rho = model.trials, 1 / (1 + phi)
        l2 = -dp ** 2 * N / (p * (1 - p) * (1 + (N - 1) * rho))
    else:
        eta, sigma, p, dp, _ = model._mean(params)
        l2 = -model.weights * dp ** 2 / (p * (1 - p))
    l2 = np.where(model.unbounded, -1.0 / model._omega2(params), l2)
    D = np.zeros((len(eta), params.size))
    D[:, :k] = model.exog / sigma[:, None]
    D[:, k : k + m] = -eta[:, None] * model.exog_scale
    return np.clip(-l2 * np.einsum("ij,jk,ik->i", D, Hinv, D), 0.0, 0.99)


def summarize_fit(model, res, names):
    p = pd.Series(res.params, index=names)
    se = pd.Series(np.sqrt(np.diag(res.cov_params())), index=names)
    Hinv = res.normalized_cov_params          # inverse negative Hessian, from set_statsmodels_cov
    s, h = model.score_obs(res.params), leverage(model, res.params, Hinv)
    G2, G3 = s / np.sqrt(1 - h)[:, None], s / (1 - h)[:, None]              # HC2, HC3
    with np.errstate(invalid="ignore"):
        se_model = pd.Series(np.sqrt(np.diag(Hinv)), index=names)
        se_hc2 = pd.Series(np.sqrt(np.diag(Hinv @ (G2.T @ G2) @ Hinv)), index=names)
        se_hc3 = pd.Series(np.sqrt(np.diag(Hinv @ (G3.T @ G3) @ Hinv)), index=names)
    keys = [f"model_{m}" for m in S["free"]]
    lns = [f"lnsigma_benchmark_{b}" for b in S["elo"].index if f"lnsigma_benchmark_{b}" in p.index]
    return dict(theta=p[keys].values, se=se[keys].values, se_model=se_model[keys].values, se_hc2=se_hc2[keys].values, se_hc3=se_hc3[keys].values, max_leverage=h.max(), n_high_leverage=int((h > 0.9).sum()),
                lnsigma=p[lns].values, omega=np.exp(p["lnomega"]) if "lnomega" in p.index else np.nan,
                max_score=np.abs(model.score(res.params)).max())


def one_rep(task):
    dgp, with_elo, seed = task
    rng = np.random.default_rng(seed)
    D = S["designs"][with_elo]
    both, Xa, Za, Zd, off = D["both"], D["Xa"], D["Za"], D["Zd"], D["offset"]
    u = both["unbounded"].values
    unb = u if with_elo else None
    y = np.empty(len(both))
    y[~u] = draw_bounded(both[~u], dgp, rng)
    if with_elo:
        y[u] = both["mean_c" if dgp == "c" else "mean"].values[u] + rng.normal(0.0, OMEGA, u.sum())
    fl_names, bb_names = list(D["true_fl"].index), list(D["true_bb"].index)
    out = {}

    def fl_fit(yy, weights, start):
        m = myeci.HetFracLogit(yy, Xa, Za, offset=off, floor=both["floor"], ceiling=both["ceiling"], unbounded=unb, weights=weights)
        return m, m.fit(start_params=start, disp=False)

    m1, r1 = fl_fit(y, None, D["true_fl"].values)
    out["FL"] = summarize_fit(m1, r1, fl_names)
    p1 = m1._mean(r1.params)[2]
    g = pd.DataFrame({"b": both["benchmark"], "e2": (y - p1) ** 2, "pq": p1 * (1 - p1)})[~u]
    w_b = g.groupby("b")["pq"].sum() / g.groupby("b")["e2"].sum()
    m2, r2 = fl_fit(y, np.where(u, 1.0, both["benchmark"].map(w_b).fillna(1.0)), r1.params)
    out["FL-2s"] = summarize_fit(m2, r2, fl_names)
    if with_elo:
        m3, r3 = fl_fit(y, np.where(u, 1.0, g["pq"].sum() / g["e2"].sum()), r1.params)
        out["FL-2s-com"] = summarize_fit(m3, r3, fl_names)
    N = both["trials"].values
    m4, r4 = fl_fit(np.where(u, y, np.round(y * N) / N), np.where(u, 1.0, N), D["true_fl"].values)
    out["Binomial"] = summarize_fit(m4, r4, fl_names)
    m5 = bbmod.BetaBinomialIRT(y, Xa, Za, both["trials"], both["floor"], both["ceiling"], offset=off, unbounded=unb, exog_disp=Zd)
    r5 = m5.fit(start_params=D["true_bb"].values, disp=False)
    out["BetaBin"] = summarize_fit(m5, r5, bb_names)
    return (dgp, with_elo), out


if __name__ == "__main__":
    t0 = time.perf_counter()
    setup = build()
    print(f"setup {time.perf_counter() - t0:.0f} s: {len(setup['free'])} free models, {len(setup['covered'])} covered by the "
          f"{N_ELO} ELO benchmarks ({int(setup['elo']['n'].sum())} scores)")
    tasks = [(dgp, e, 10000 * i + r) for i, (dgp, e) in enumerate(CONFIGS) for r in range(REPS)]
    t0 = time.perf_counter()
    # The workers get init and one_rep from the module elo_compare, not from __main__: on Windows each worker is
    # a new process that imports the defining module to find them, and an interactive session's __main__ has no
    # file to import. (Run as a script, this imports the file a second time, which costs a few seconds.)
    import elo_compare as worker
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1), initializer=worker.init, initargs=(setup,)) as ex:
        results = list(ex.map(worker.one_rep, tasks, chunksize=4))
    print(f"{len(tasks)} replications in {time.perf_counter() - t0:.0f} s")

    theta = setup["theta"].values
    cov = np.isin(setup["free"], setup["covered"])
    true_lns = setup["elo"]["lnsigma"].values.astype(float)
    rows, per_model, per_rep = [], [], {}
    for cfg in CONFIGS:
        res = [r for c, r in results if c == cfg]
        means = {}
        for est in res[0]:
            T = np.array([r[est]["theta"] for r in res])
            means[est] = T.mean(axis=0)
            err = (T - theta) * TO_ECI
            sd = err.std(axis=0)
            se, se2, se3, sem = (np.nanmean(np.array([r[est][k] for r in res]), axis=0) * TO_ECI for k in ("se", "se_hc2", "se_hc3", "se_model"))
            rmse, bias = np.sqrt((err ** 2).mean(axis=0)), err.mean(axis=0)
            row = {"DGP": cfg[0], "ELO": cfg[1], "estimator": est,
                   "RMSE all": np.median(rmse), "RMSE covered": np.median(rmse[cov]), "RMSE others": np.median(rmse[~cov]),
                   "|bias|": np.median(np.abs(bias)),   # medians: a few weak models with all scores at chance run off to -inf
                   "sd/SE HC0": np.median(sd / se), "sd/SE HC2": np.median(sd / se2), "sd/SE HC3": np.median(sd / se3), "sd/SE model": np.median(sd / sem),
                   "RMSE/SE HC0": np.median(rmse / se), "RMSE/SE HC2": np.median(rmse / se2), "RMSE/SE HC3": np.median(rmse / se3), "RMSE/SE model": np.median(rmse / sem),
                   "obs with h>0.9": np.mean([r[est]["n_high_leverage"] for r in res]),
                   "max|score|>1e-4": int((np.array([r[est]["max_score"] for r in res]) > 1e-4).sum())}
            if cfg[1]:
                L = np.array([r[est]["lnsigma"] for r in res])
                row["ELO slope RMSE"] = np.sqrt(((L - true_lns) ** 2).mean())
                row["omega (ELO)"] = np.mean([r[est]["omega"] for r in res]) / LOGIT
            rows.append(row)
            per_model.append(pd.DataFrame({"DGP": cfg[0], "ELO": cfg[1], "estimator": est, "model": setup["free"], "covered": cov,
                                           "bias": bias, "rmse": rmse, "mc_sd": sd, "se_hc0": se, "se_hc2": se2, "se_hc3": se3, "se_model": sem}))
            tag = f"{cfg[0]}_{'elo' if cfg[1] else 'bounded'}_{est}"
            per_rep[f"{tag}_theta"] = T
            per_rep[f"{tag}_max_score"] = np.array([r[est]["max_score"] for r in res])
        # how far apart the estimators' limits are: median |difference| from FL-2s of the Monte Carlo means, in ECI points
        for row in rows[-len(means):]:
            row["|diff| vs FL-2s"] = np.median(np.abs(means[row["estimator"]] - means["FL-2s"])) * TO_ECI
    tbl = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\nECI errors in ECI points. RMSE, |bias|, |diff|: medians over models. "
          "sd/SE: median over models of Monte Carlo SD / mean SE.")
    labels = {"a": "(a) beta-binomial", "b": "(b) not beta-binomial", "c": "(c) beta-binomial, mean not a 2PL (model x family terms)"}
    for cfg in CONFIGS:
        t = tbl[(tbl["DGP"] == cfg[0]) & (tbl["ELO"] == cfg[1])].drop(columns=["DGP", "ELO"]).set_index("estimator")
        if not cfg[1]:
            t = t.drop(columns=["RMSE covered", "RMSE others"])
        print(f"\n{labels[cfg[0]]}, {'with' if cfg[1] else 'without'} ELO-type benchmarks")
        print(t.dropna(axis=1, how="all").round(3).to_string())
    pd.concat(per_model).to_csv(outdir / "elo_compare_results.csv", index=False)
    np.savez_compressed(outdir / "elo_compare_reps.npz", theta_true=theta, models=np.array(setup["free"]), **per_rep)
