"""The same comparison of sources written a second time from the text of the task, with plain tables and no line of fuse.py or measures.py; compares both.   python check_fuse.py DIRECTORY RESULTS.csv [OUT.csv]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

D = Path(sys.argv[1]); I = pd.DataFrame(json.loads((D / "items.json").read_text(encoding="utf8"))); I = I[I.part == "main"].set_index("id"); y = pd.read_csv(D / "gauges.csv").set_index("id").mm.reindex(I.index); rows = []
for m in ("gemma", "llama", "gptoss"):
    A = pd.DataFrame(map(json.loads, (D / f"answers-{m}.jsonl").open(encoding="utf8"))); A = A[A.rep == 1].pivot(index="id", columns="arm", values="mm").reindex(I.index)
    for k in "NCU":
        for s, g in (("mm", lambda p: (p - y).abs()), ("log", lambda p: (np.log1p(p) - np.log1p(y)) ** 2)):
            rows.append(pd.DataFrame(dict(model=m, number=k, scale=s, F=(g(A[k + "a"]) + g(A[k + "b"])) / 2, z=g(I[k]), f0=g(A[k + "0"]), T=g(A["T"]), cell=I.cell, block=I.block, place=I.place)))
X = pd.concat(rows).reset_index(names="id")
def cells(d): return d.groupby(["scale", "number", "model", "cell"])[["F", "z", "f0", "T"]].mean()
def summary(d):
    q = cells(d); r = {}
    for a, b in (("F", "z"), ("F", "f0"), ("F", "T"), ("T", "z"), ("f0", "z")):
        for n, v in (("dif", q[a] - q[b]), ("pct", 100 * (q[a] / q[b] - 1))):
            v = v.groupby(["scale", "number", "model"]).mean(); r.update({(n, *i[:2], f"{a}-{b}", i[2]): x for i, x in v.items()}); r.update({(n, *i, f"{a}-{b}", "mean"): x for i, x in v.groupby(["scale", "number"]).mean().items()})
    u = q.unstack("number"); w = dict(A=u["F"]["N"] - u["F"]["C"], B=u["z"]["C"] - u["z"]["N"], D=(u["F"]["N"] - u["z"]["N"]) - (u["F"]["C"] - u["z"]["C"]), D0=(u["F"]["N"] - u["f0"]["N"]) - (u["F"]["C"] - u["f0"]["C"]))
    for n, v in w.items():
        v = v.groupby(["scale", "model"]).mean(); r.update({("turn", i[0], "", n, i[1]): x for i, x in v.items()}); r.update({("turn", i, "", n, "mean"): x for i, x in v.groupby("scale").mean().items()})
    return pd.Series(r)
full = summary(X); se = {}
for by in ("block", "place"):
    u = X[by].unique(); R = pd.DataFrame([summary(X[X[by] != g]) for g in u]); se[by] = np.sqrt((len(u) - 1) / len(u) * ((R - R.mean()) ** 2).sum()); n = len(u) if by == "block" else n
s = np.maximum(se["block"], se["place"]); h = stats.t.ppf(.975, n - 1) * s; mine = pd.DataFrame(dict(estimate=full, low=full - h, high=full + h)); mine.index.names = ["result", "scale", "number", "comparison", "model"]
P = pd.read_csv(sys.argv[2], keep_default_na=False).set_index(["result", "scale", "number", "comparison", "model"]); J = mine.join(P[["estimate", "low 95", "high 95"]].astype(float).rename(columns=dict(estimate="other")), how="left")
gap = np.abs(np.c_[J.estimate - J.other, J.low - J["low 95"], J.high - J["high 95"]]); assert np.isfinite(gap).all(), J[~np.isfinite(gap).all(1)]; print(f"{len(J)} results with their intervals, largest difference {gap.max():.2e}; larger error comes from places in {int((se['place'] > se['block']).sum())} of them; state-months {n}")
if len(sys.argv) > 3: mine.round(6).to_csv(sys.argv[3])
