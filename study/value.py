"""What a report is worth beside each number.  Uses gauges, numbers and the reports; the models enter only in the last level, with what they read from the text alone.
Files with answers may be missing: then this level is left out and everything else is the same.

    python value.py DIRECTORY [OUT.csv]     DIRECTORY as for analyse.py, with two more tables without any report in them
        random.csv      random weeks of 2014-2018 on which the numbers were calibrated: N, C, mm
        ordinary.csv    weeks without a report from the states and months of the reports: block, N, C, mm

1. strength         One constant for one kind of report: the chance that it is sent falls by the factor exp(-lam) with every unit of ln(1 + mm).  lam is the value at which the number, changed by the report, has no error left in the group.
                    The same lam beside C and N: the report is worth the same, only the numbers differ in how uncertain they are.  Smaller beside N: report and instruments share more than the rain itself.  redundancy = 1 - lam(N) / lam(C)
2. ordinary weeks   J of the reports minus J of the weeks without a report, every state and month with the weight it has among the reports
3. rule in code     the test of the spare study: number U, in which the code used the report once with a constant fixed before the study, against the number N in the main group.  Passed when the upper limit of the change of the squared error lies below zero
4. levels           squared error when one piece of information at a time is added: number; place and time; the fact that a report was sent; the rating chosen by the author; what the text says.  Learned in nine groups of state-months, judged in the tenth
5. text beside C, N    the same reports and groups: change of the squared error by the text beside C minus the change beside N
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import analyse, classes, measures as M

L, E = np.log1p, np.expm1
GRID = np.round(np.arange(-2.4, 4.01, 0.1), 1)
WIDTH = 0.1                                              # window on ln(1 + number).  0.2 gives strengths that are too small beside N (0.51 instead of 0.60 in the invented world)
STEP = {"severely dry": -3, "moderately dry": -2, "mildly dry": -1, "near normal": 0, "mildly wet": 1, "moderately wet": 2, "severely wet": 3}
PENALTY = (0.3, 3, 30, 300)


def table(path):
    r = list(csv.DictReader(open(path, encoding="utf8")))
    return {k: L(np.array([float(x[k]) for x in r])) if k in ("N", "C", "mm") else np.array([x[k] for x in r]) for k in r[0]}


# ---------------------------------------------------------------- 1. strength

def tilted(ry, rz, z):
    """mean of the gauge in random weeks with about the same number z, every week weighted by exp(-lam y), centred so that lam = 0 gives back z: rows reports, columns GRID"""
    out, t = np.empty((len(z), len(GRID))), np.exp(-np.outer(ry, GRID))
    for i in range(0, len(z), 100):
        k = np.exp(-0.5 * ((z[i:i + 100, None] - rz[None]) / WIDTH) ** 2)
        out[i:i + 100] = (k * ry) @ t / (k @ t)
    return out - out[:, [int(np.argmin(np.abs(GRID)))]] + z[:, None]


def root(o):
    """lam at which the error o, one row for every value of GRID, passes zero from below; one value for every column"""
    out = np.full(o.shape[1], np.nan)
    for c in range(o.shape[1]):
        i = np.where((o[:-1, c] <= 0) & (o[1:, c] > 0))[0]
        if len(i):
            i = i[0]
            out[c] = GRID[i] - o[i, c] * (GRID[i + 1] - GRID[i]) / (o[i + 1, c] - o[i, c])
    return out


def strength(F, R, point=False):
    """lam beside C and N, their difference, redundancy, and J beside N foretold from lam beside C.  point: estimates without intervals"""
    P = {k: tilted(R["mm"], R[k], F["z"][k]) for k in "CN"}
    def after(lam):
        """the number of the week after a report of strength lam"""
        i = int(np.clip((lam - GRID[0]) // 0.1, 0, len(GRID) - 2))
        t = (lam - GRID[i]) / (GRID[i + 1] - GRID[i])
        return (1 - t) * P["N"][:, i] + t * P["N"][:, i + 1]
    def fun(w):
        two = w if w.ndim == 2 else w[:, None]
        lam = {k: root(np.array([np.atleast_1d(M.A(F["z"][k], F["y"] - P[k][:, j], two, F["cells"])) for j in range(len(GRID))])) for k in "CN"}
        z = F["z"]["N"]
        told = np.array([M.A(z, z - after(l), two[:, i], F["cells"]) if np.isfinite(l) else np.nan for i, l in enumerate(lam["C"])])
        need = np.atleast_1d(M.A(z, z - F["y"], two, F["cells"]))
        r = {"strength beside C": lam["C"], "strength beside N": lam["N"], "strength, N minus C": lam["N"] - lam["C"], "redundancy, 1 - N/C": 1 - lam["N"] / lam["C"], "J beside N foretold from C": told, "J beside N, foretold minus observed": told - need}
        return r if w.ndim == 2 else {k: float(v[0]) for k, v in r.items()}
    return fun(F["w"]) if point else analyse.real(F, fun)


# ---------------------------------------------------------------- 2. ordinary weeks

def ordinary(F, W):
    """J beside every number: reports, weeks without a report, difference.  State-months are left out together with their ordinary weeks"""
    names = np.array(sorted(set(F["block"]) & set(W["block"])))
    of = np.array([[b == n for n in names] for b in F["block"]], float)
    s = {k: np.array([[np.mean(W[k][i] * (W[k][i] - W["mm"][i])), np.mean(W[k][i] ** 2)] for i in (W["block"] == n for n in names)]) for k in "NC"}
    def fun(w):
        r = {}
        for k in "NC":
            z = F["z"][k]
            j = M.A(z, z - F["y"], w, F["cells"])
            t = M.middle([M.ratio((of[c].T @ w[c]).T @ s[k][:, 0], (of[c].T @ w[c]).T @ s[k][:, 1]) for c in F["cells"]])
            r.update({f"J beside {k}, reports": j, f"J beside {k}, weeks without a report": t, f"J beside {k}, reports minus weeks without a report": j - t})
        return r
    return M.intervals(*M.leave_out(fun, F["w"], dict(block=F["block"])), main="block")


# ---------------------------------------------------------------- 3. rule in code

CHANGE = "rule in code against the number, change of the squared error, %"
def once(F):
    """number U against number N, no model: the change is counted as every loss of the study, inside a cell first (measures.loss_change); J beside C minus J beside N on the same reports"""
    y, z, cells = F["y"], F["z"], F["cells"]
    miss = {k: np.abs(E(z[k]) - E(y)) for k in "NU"}
    def fun(w):
        return {CHANGE: M.loss_change(y, [z["U"]], z["N"], w, cells),
                "rule in code against the number, change of the mean error in mm, %": M.middle([100 * (M.ratio(w[c].T @ miss["U"][c], w[c].T @ miss["N"][c]) - 1) for c in cells]),
                "J beside C minus J beside N": M.A(z["C"], z["C"] - y, w, cells) - M.A(z["N"], z["N"] - y, w, cells)}
    return analyse.real(F, fun)


# ---------------------------------------------------------------- 4. levels

def ridge(X, r, w, Z, lam):
    m, s = np.average(X, axis=0, weights=w), np.sqrt(np.average((X - np.average(X, axis=0, weights=w)) ** 2, axis=0, weights=w)) + 1e-9
    a, b, c = (X - m) / s, (Z - m) / s, np.average(r, weights=w)
    return c + b @ np.linalg.solve((a * w[:, None]).T @ a + lam * w.sum() / 100 * np.eye(a.shape[1]), (a * w[:, None]).T @ (r - c))


def outside(X, r, w, group):
    """prediction of r for every report from the other groups; the penalty is chosen inside them"""
    out = np.zeros(len(r))
    for g in np.unique(group):
        a, b = group != g, group == g
        inner = group[a]
        def miss(l):
            return sum((w[a][inner == h] * (r[a][inner == h] - ridge(X[a][inner != h], r[a][inner != h], w[a][inner != h], X[a][inner == h], l)) ** 2).sum() for h in np.unique(inner)[:5])
        out[b] = ridge(X[a], r[a], w[a], X[b], min(PENALTY, key=miss))
    return out


def told(F, W, k, read=None, seed=1):
    """F with rating and kind (lists of words); read: matrix of the answers to the text alone, or None.  -> held-out prediction of every level beside number k"""
    z, y, w = F["z"][k], F["y"], F["w"]
    e = W["mm"] - W[k]
    mean = {b: e[W["block"] == b].sum() / ((W["block"] == b).sum() + 20) for b in set(F["block"])}      # drawn to zero as if by 20 weeks
    q = np.array([mean[b] for b in F["block"]])
    blocks = np.array(sorted(set(F["block"])))
    np.random.default_rng(seed).shuffle(blocks)
    group = np.array([{b: i % 10 for i, b in enumerate(blocks)}[b] for b in F["block"]])
    rate = np.array([STEP[r.lower()] for r in F["rating"]], float)
    text = np.array([[t == c for c in ("dry", "none", "other")] for t in F["kind"]], float)             # "wet" is what is left
    if read is not None:
        text = np.c_[text, read]
    fact = np.c_[z, q, q * z]
    rated = np.c_[fact, rate, rate * z]
    rest = y - z - q
    return {"number": z, "place and time": z + q, "fact of the report": z + q + outside(fact, rest, w, group), "rating of the author": z + q + outside(rated, rest, w, group), "what the text says": z + q + outside(np.c_[rated, text], rest, w, group),
         "what the text says, without the rating": z + q + outside(np.c_[fact, text], rest, w, group)}


def levels(F, W, k, read=None, seed=1):
    """squared error of every level and the difference from the level before"""
    y, P = F["y"], told(F, W, k, read, seed)
    before = {"place and time": "number", "fact of the report": "place and time", "rating of the author": "fact of the report", "what the text says": "rating of the author", "what the text says, without the rating": "fact of the report"}
    def fun(v):
        s = {n: M.middle([M.ratio(v[c].T @ (p - y)[c] ** 2, v[c].sum(0)) for c in F["cells"]]) for n, p in P.items()}
        return {**{f"beside {k}, squared error: {n}": x for n, x in s.items()}, **{f"beside {k}, {n} minus {b}": s[n] - s[b] for n, b in before.items()}}
    return analyse.real(F, fun)


def paired(F, W, read=None, seed=1):
    """does the text help more beside C than beside N?  Change of the squared error when the text is added to the rating, beside both numbers, on the same reports and the same groups, and the difference of the two changes.  Negative: the text helps more beside C"""
    y, P = F["y"], {k: told(F, W, k, read, seed) for k in "CN"}
    a, b = "rating of the author", "what the text says"
    def fun(v):
        s = {(k, n): M.middle([M.ratio(v[c].T @ (P[k][n] - y)[c] ** 2, v[c].sum(0)) for c in F["cells"]]) for k in "CN" for n in (a, b)}
        d = {k: s[k, b] - s[k, a] for k in "CN"}; p = {k: 100 * (s[k, b] / s[k, a] - 1) for k in "CN"}
        return {"text added, squared error: beside C minus beside N": d["C"] - d["N"], "text added, per cent: beside C": p["C"], "text added, per cent: beside N": p["N"], "text added, per cent: beside C minus beside N": p["C"] - p["N"]}
    return analyse.real(F, fun)


def prepare(folder, main=True):
    """reports as arrays: the main group in its cells, or all reports with two systems of equal weight"""
    items, _, mm, ans = analyse.load(folder)
    o = [x for x in items if x["part"] == "main" or not main]
    sys_ = np.array([x["cell"] if main else x["cell"].split()[0] for x in o])
    F = dict(y=L(np.array([mm[x["id"]] for x in o])), w=np.ones(len(o)), cells=[sys_ == c for c in sorted(set(sys_))], z={k: L(np.array([x[k] for x in o], float)) for k in ("NCU" if main else "NC")}, block=np.array([x["block"] for x in o]), place=np.array([x["place"] for x in o]),
             rating=[x["rating"] for x in o], kind=[classes.kind(x["text"], x["date"]) for x in o])
    read = np.array([[analyse.value(ans, m, x["id"], "T") for m in M.MODELS] for x in o])
    return F, L(read) if np.isfinite(read).all() else None


def main(folder, out=None):
    folder = Path(folder)
    R, W = table(folder / "random.csv"), table(folder / "ordinary.csv")
    (F, read), (G, read_all) = prepare(folder), prepare(folder, main=False)
    rows = [("strength, main group", k, *v) for k, v in strength(F, R).items()] + [("ordinary weeks, main group", k, *v) for k, v in ordinary(F, W).items()] + [("rule in code, main group", k, *v) for k, v in once(F).items()]
    for k in "NC":
        rows += [("levels, all reports", n, *v) for n, v in levels(G, W, k, read_all).items()] + [("levels, main group", n, *v) for n, v in levels(F, W, k, read).items()]
    for name, a, b in (("kind of statement only, no model", None, None), ("text beside C and N", read_all, read)):          # first as in the pilot, then with the answers to the text alone if every model gave them
        rows += [(name + ", all reports", n, *v) for n, v in paired(G, W, a).items()] + [(name + ", main group", n, *v) for n, v in paired(F, W, b).items()]
    if out:
        with open(out, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow(("part", "result", "estimate", "standard error", "low 95", "high 95")); w.writerows([[a, b, *[round(x, 5) for x in r]] for a, b, *r in rows])
    return rows


if __name__ == "__main__":
    part, rows = "", main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    for a, k, *v in rows:
        if a != part:
            part = a; print(a)
        print(f"  {k:76} {v[0]:+.3f} ({v[1]:.3f}) [{v[2]:+.3f}; {v[3]:+.3f}]")
    print("test of the spare study (no question to a model): " + ("passed" if next(v[3] for _, k, *v in rows if k == CHANGE) < 0 else "not passed"))
