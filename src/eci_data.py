"""ECI estimation data built from Epoch's raw benchmark scores.

Sources, both stored under data/:
  benchmark_data/      unzipped https://epoch.ai/data/benchmark_data.zip: one raw-score file per benchmark,
                       benchmark_metadata.csv (file, score column, scale, chance floor, ceiling, release
                       date, superseded_by) and model_metadata.csv (model_version -> model_group, the ECI
                       model, and release date)
  eci_benchmarks.csv   https://epoch.ai/data/eci_benchmarks.csv: Epoch's processed data, used only as a
                       cross-check

Epoch's processing, as reproduced here (changelog: https://epoch.ai/data/eci-documentation/changelog):
  1. raw = score column x scale; drop model versions released before 2023 (keep undated ones)
  2. for each (model, benchmark) keep the best-scoring version (ties: the later-released version)
  3. drop a superseded benchmark (FrontierMath v1) for models that have its successor
  4. performance = clip((raw - floor) / (ceiling - floor), 0, 1)
  5. keep a model only if at least 4 of its performance values lie in [0.1, 0.9]
Where several versions clip to the same performance, Epoch's choice among them is arbitrary; this
module keeps the one with the highest raw score, so `raw` is the most informative of them.

load_all() returns every raw score row (all model versions, all dates) on the benchmarks Epoch marks
in_eci, with sample markers recording steps 1-5 instead of applying them:
  pre2023           the version was released before 2023 (step 1; no model has versions on both sides)
  not_best          another version of the model scores higher on the benchmark, or ties and is later (step 2)
  superseded        FrontierMath v1 row of a model that also has the v2 benchmark (step 3)
  fails_inclusion   the model has fewer than 4 best-version, non-superseded scores in [0.1, 0.9] (step 5);
                    computed for every model, including pre-2023 ones
  in_eci            none of the above: the cells of eci_benchmarks.csv, one row per (model, benchmark)
The markers describe the data; they are not regressors.

load() returns the in_eci rows: one row per (model, benchmark) with columns model, benchmark,
model_version, raw (unclipped, on the 0-1 scale), floor, ceiling, performance, date (release of the
chosen version) and benchmark_release_date. With check=True it stops unless the cells and performance
values match eci_benchmarks.csv exactly.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"   # project root/data; this file is in src/
MIN_DATE = "2023-01-01"
MIN_INFORMATIVE = 4            # benchmarks per model with performance in [LO, HI]
LO, HI = 0.1, 0.9


def raw_scores(raw_dir=DATA / "benchmark_data"):
    """Every scored row of every ECI benchmark, with its model, release date, floor and ceiling."""
    meta = pd.read_csv(raw_dir / "benchmark_metadata.csv")
    meta = meta[meta["in_eci"]]
    versions = (pd.read_csv(raw_dir / "model_metadata.csv").dropna(subset=["model_version"])
                .drop_duplicates("model_version").set_index("model_version"))
    frames = []
    for _, b in meta.iterrows():
        d = pd.read_csv(raw_dir / b["source_file"])
        frames.append(pd.DataFrame({
            "benchmark": b["benchmark"], "model_version": d["Model version"],
            "raw": pd.to_numeric(d[b["score_column"]], errors="coerce") * b["scale"],
            "floor": b["random_baseline"], "ceiling": b["score_ceiling"],
            "benchmark_release_date": b["release_date"], "superseded_by": b["superseded_by"]}))
    r = pd.concat(frames, ignore_index=True).dropna(subset=["model_version", "raw"])
    r["model"] = r["model_version"].map(versions["model_group"])
    r["date"] = r["model_version"].map(versions["date"])
    return r.dropna(subset=["model"])


COLUMNS = ["model", "benchmark", "model_version", "raw", "floor", "ceiling", "performance", "date", "benchmark_release_date"]
MARKERS = ["pre2023", "not_best", "superseded", "fails_inclusion", "in_eci"]


def load_all(raw_dir=DATA / "benchmark_data"):
    r = raw_scores(raw_dir).reset_index(drop=True)
    r["performance"] = ((r["raw"] - r["floor"]) / (r["ceiling"] - r["floor"])).clip(0, 1)
    r["pre2023"] = pd.to_datetime(r["date"]) < MIN_DATE            # NaT compares False: undated rows are kept
    best = (r.sort_values(["raw", "date"], ascending=False, kind="stable")
            .drop_duplicates(["model", "benchmark"]).index)
    r["not_best"] = ~r.index.isin(best)
    has = set(zip(r["model"], r["benchmark"]))
    r["superseded"] = [isinstance(s, str) and (m, s) in has for m, s in zip(r["model"], r["superseded_by"])]
    cells = r[~r["not_best"] & ~r["superseded"]]
    informative = cells[cells["performance"].between(LO, HI)].groupby("model").size()
    r["fails_inclusion"] = r["model"].map(informative).fillna(0) < MIN_INFORMATIVE
    r["in_eci"] = ~(r["pre2023"] | r["not_best"] | r["superseded"] | r["fails_inclusion"])
    return r.sort_values(["model", "benchmark", "raw"], ascending=[True, True, False]).reset_index(drop=True)[COLUMNS + MARKERS]


def load(raw_dir=DATA / "benchmark_data", check=True, eci_file=DATA / "eci_benchmarks.csv"):
    df = load_all(raw_dir)
    df = df[df["in_eci"]].reset_index(drop=True)[COLUMNS]
    if check:
        eci = pd.read_csv(eci_file)
        m = df.merge(eci, on=["model", "benchmark"], how="outer", indicator=True, suffixes=("", "_epoch"))
        if (m["_merge"] != "both").any():
            raise ValueError(f"cell sets differ from {eci_file.name}:\n{m[m['_merge'] != 'both'][['model', 'benchmark', '_merge']]}")
        bad = ~np.isclose(m["performance"], m["performance_epoch"], rtol=0, atol=1e-9)
        if bad.any():
            raise ValueError(f"{bad.sum()} performance values differ from {eci_file.name}:\n{m[bad].head()}")
    return df


if __name__ == "__main__":
    a = load_all()
    print(f"all raw rows: {len(a)}, {a['model'].nunique()} models, {a['benchmark'].nunique()} benchmarks; flagged: "
          + ", ".join(f"{k} {a[k].sum()}" for k in MARKERS))
    df = load()
    print(f"{len(df)} cells, {df['model'].nunique()} models, {df['benchmark'].nunique()} benchmarks: "
          f"cells and performance identical to eci_benchmarks.csv; "
          f"raw below floor {(df['raw'] < df['floor']).sum()}, above ceiling {(df['raw'] > df['ceiling']).sum()}")
