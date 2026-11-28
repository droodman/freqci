"""Write Epoch's sample and fraclogit.py's floored fit of it to src/fraclogit_jl/testdata/, for compare.jl, and time the
Python fit. Run from freqci/:  python src/fraclogit_jl/export_testdata.py"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

src = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(src))
import eci_data
import fraclogit as F

out = Path(__file__).resolve().parent / "testdata"
out.mkdir(exist_ok=True)
df = eci_data.load()
df[["model", "benchmark", "raw", "floor", "ceiling"]].to_csv(out / "data.csv", index=False)
m = F.FracLogit(df["raw"], df["model"], df["benchmark"], df["floor"], df["ceiling"])
res = m.fit()
print(f"n {len(df)}, k {m.k}, iterations {res.nit}, log likelihood {res.llf:.10f}, max |gradient| {res.max_grad:.1e}, converged {res.converged}")
pd.DataFrame({"name": m.names, "start": m.start()}).to_csv(out / "py_start.csv", index=False)
pd.DataFrame({"name": m.names, "est": res.params.values, "se": res.bse.values,
              "se_nonrobust": np.sqrt(np.diag(res.Hinv))}).to_csv(out / "py_est.csv", index=False)

def best(f, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return min(ts)

fit = lambda: F.FracLogit(df["raw"], df["model"], df["benchmark"], df["floor"], df["ceiling"]).fit()
p = res.params.values
print(f"construct + start + fit + HC0 covariance: {1e3 * best(fit, 20):.1f} ms")
print(f"one negll + gradient + Hessian:           {1e6 * best(lambda: (m.negll(p), m.grad(p), m.hessian_ll(p)), 200):.0f} us")
print(f"one value only:                           {1e6 * best(lambda: m.negll(p), 200):.0f} us")
