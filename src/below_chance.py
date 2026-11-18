"""How often is a raw benchmark score improbably far below the chance floor?

Raw scores come from Epoch's public benchmark_data.zip (https://epoch.ai/data/benchmark_data.zip),
one file per benchmark, before the chance correction. For each ECI benchmark with a positive chance
floor g (random_baseline in data/benchmark_data/benchmark_metadata.csv), the null hypothesis is that the model is no
worse than a pure guesser: each question is answered correctly with probability g. The score is then a
mean of Bernoulli(g) draws, and the one-sided p-value is P(score <= observed | g).

The number of independent draws N is bracketed:
  N_lo = Q        runs fully correlated (averaging runs adds no information): conservative p
  N_hi = Q * R    runs independent: liberal p
with Q questions and R runs from data/benchmark_counts.csv. Exact binomial tails, with k = round(score * N).
For scores below the floor, p_lo is eci_data.floor_p, and p_lo < 0.01 is the exclusion rule
eci_data.floor_violation applies in the estimation.

Usage: python src/below_chance.py [folder with the unzipped benchmark_data.zip; default data/benchmark_data]
Writes output/below_chance/below_chance.csv (every scored row on a floored benchmark).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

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

outdir = here / "output" / "below_chance"   # tables and arrays this script writes
outdir.mkdir(parents=True, exist_ok=True)
raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else eci_data.DATA / "benchmark_data"
counts = pd.read_csv(here / "data" / "benchmark_counts.csv").set_index("benchmark")
# a score enters ECI if its model is in ECI on that benchmark and it is that model's best version there
eci = eci_data.load(raw_dir)
used = set(zip(eci["benchmark"], eci["model"], eci["raw"]))

scores = eci_data.raw_scores(raw_dir)
scores = scores[scores["floor"] > 0]
rows = []
for bench, d in scores.groupby("benchmark"):
    Q = counts.loc[bench, "questions"]
    R = counts.loc[bench, "runs"]
    R = 1 if pd.isna(R) else int(R)
    for name, model, s, g in zip(d["model_version"], d["model"], d["raw"], d["floor"]):
        r = {"benchmark": bench, "model_version": name, "model": model, "score": s, "floor": g,
             "questions": Q, "runs": R, "in_eci": (bench, model, s) in used}
        for tag, N in (("lo", Q), ("hi", Q * R)):
            N = int(round(N))
            r[f"p_{tag}"] = binom.cdf(int(round(s * N)), N, g)
        r["z_lo"] = (s - g) / np.sqrt(g * (1 - g) / Q)
        rows.append(r)

out = pd.DataFrame(rows).sort_values(["benchmark", "p_lo"])
out.to_csv(outdir / "below_chance.csv", index=False)

# ---------------------------------------------------------------- summary by benchmark
pd.set_option("display.width", 200)
summ = out.groupby("benchmark").agg(
    floor=("floor", "first"), Q=("questions", "first"), R=("runs", "first"), scores=("score", "size"),
    below_floor=("score", lambda s: (s < out.loc[s.index, "floor"]).sum()),
    p_lo_lt_01=("p_lo", lambda p: (p < 0.01).sum()), p_lo_lt_1e6=("p_lo", lambda p: (p < 1e-6).sum()),
    p_hi_lt_01=("p_hi", lambda p: (p < 0.01).sum()),
    in_eci_p_lo_lt_01=("p_lo", lambda p: ((p < 0.01) & out.loc[p.index, "in_eci"]).sum()),
)
print(summ.to_string())
print("\ntotals:", summ[["scores", "below_floor", "p_lo_lt_01", "p_lo_lt_1e6", "p_hi_lt_01", "in_eci_p_lo_lt_01"]].sum().to_dict())

flag = out[out["p_lo"] < 0.01].sort_values("p_lo")
print(f"\n{len(flag)} scores with conservative p < 0.01:")
print(flag[["benchmark", "model_version", "score", "floor", "z_lo", "p_lo", "p_hi", "in_eci"]].to_string(index=False))
