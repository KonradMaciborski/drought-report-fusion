"""Answers to questions raised after the stage with old reports.  Old reports only, all chosen after the answers were known: exploratory.  Nothing is asked.

    python explore.py DIRECTORY [OUT.csv]
"""
import csv, sys
import numpy as np
import amounts, analyse, measures as M, sources, texts as T

L, E = np.log1p, np.expm1
MS, WHO = M.MODELS, M.MODELS + ("mean",)
BANDS = {"N = 0": lambda n: n < .05, "0 < N < 1": lambda n: (n >= .05) & (n < .95), "N >= 1": lambda n: n >= .95}


def with_mean(r):
    for q in dict.fromkeys(k.rsplit("|", 1)[0] for k in r if k.endswith("|gemma") and all(k[:-5] + m in r for m in MS)): r[f"{q}|mean"] = M.middle([r[f"{q}|{m}"] for m in MS])
    return r


def share(w, c, num, den): return M.ratio(w[c].T @ num[c], w[c].T @ den[c])


def bands(F, w):
    """losses beside N by the size of N.  part: points of the whole change that come from these reports, the parts add up; inside: the change inside the band, sums over all cells, because some cells have few such reports"""
    y, z, f, n, r = F["y"], F["z"]["N"], F["f"], E(F["z"]["N"]), {}
    for m in MS:
        for s, g in (("log", lambda p: (p - y) ** 2), ("mm", lambda p: np.abs(E(p) - E(y)))):
            lf = (g(f[m, "Na"]) + g(f[m, "Nb"])) / 2
            for ref, lr in (("z", g(z)), ("f0", g(f[m, "N0"]))):
                for b, on in BANDS.items():
                    k = on(n)
                    r[f"part|{s}|F-{ref}|{b}|{m}"] = M.middle([100 * share(w, c, (lf - lr) * k, lr) for c in F["cells"]])
                    r[f"inside|{s}|F-{ref}|{b}|{m}"] = M.middle([100 * share(w, k, lf - lr, lr)]) if b != "N = 0" else np.nan * M.middle([w[k].sum(0)])       # with zero numbers the base is almost zero and a percentage says nothing
                    r[f"mean loss difference|{s}|F-{ref}|{b}|{m}"] = M.middle([M.ratio(w[k].T @ (lf - lr)[k], w[k].sum(0))])
                nz = [c & ~BANDS["N = 0"](n) for c in F["cells"]]
                r[f"without zeros|{s}|F-{ref}|N > 0|{m}"] = M.middle([100 * share(w, c, lf - lr, lr) for c in nz])
                r[f"without zeros|{s}|F-{ref}|N >= 1|{m}"] = M.middle([100 * share(w, c & BANDS["N >= 1"](n), lf - lr, lr) for c in F["cells"]])
    return with_mean(r)


def direction(F, w):
    """O and M beside each number: weights z z (as in the tests), equal weights in log units, and equal weights without zero numbers; Q in its three forms"""
    y, f, r = F["y"], F["f"], {}
    for k in "NCU":
        z = F["z"][k]
        for m in MS:
            a = (f[m, k + "a"] + f[m, k + "b"]) / 2
            for q, v in (("O", y - a), ("M", f[m, k + "0"] - a)):
                r[f"{q} weighted|{k}|{m}"] = M.A(z, v, w, F["cells"])
                r[f"{q} equal weights, log units|{k}|{m}"] = M.middle([M.ratio(w[c].T @ v[c], w[c].sum(0)) for c in F["cells"]])
                r[f"{q} equal weights, log units, number above 0|{k}|{m}"] = M.middle([M.ratio(w[c & (z > 0)].T @ v[c & (z > 0)], w[c & (z > 0)].sum(0)) for c in F["cells"]])
    return with_mean(r)


def by_class(F, w):
    """parts of the change of the squared error beside N from every class of answers, in points, for four tolerances and with and without zero numbers"""
    r = {}
    for name, keep in (("all", np.ones(len(w), bool)), ("N > 0", F["z"]["N"] > 0)):
        G = dict(F, cells=[c & keep for c in F["cells"]])
        for m in MS:
            for t, tol in (("0.00", 0.0), ("0.05", .05), ("0.10", .10), ("0.20", .20)):
                for q, v in sources.split(G, m, "N", w, tol).items():
                    if q.split(" from")[0] in ("Rz", "R0", "M") and " from " in q or q.startswith("share"): r[f"{q}|{t}|{name}|{m}"] = v
    return with_mean(r)


def wet(F, w):
    """reports with a gauge of at least 5 mm (all cells together, every report counts once): how many answers lie below 1 mm; both orders classified alone, then averaged; and the same for other limits"""
    y, r = E(F["y"]), {}
    for lo in (3, 5, 10):
        for hi in (.5, 1, 2):
            k = y >= lo; pc = lambda v: M.middle([100 * M.ratio(w[k].T @ (1.0 * (v[k] < hi - 1e-9)), w[k].sum(0))])
            for m in MS: r[f"gauge >= {lo}, answer < {hi}|{m}"] = (pc(E(F["f"][m, "Na"])) + pc(E(F["f"][m, "Nb"]))) / 2; r[f"gauge >= {lo}, answer to the text alone < {hi}|{m}"] = pc(E(F["f"][m, "T"]))
            r[f"gauge >= {lo}, number N < {hi}|number"] = pc(E(F["z"]["N"]))
    return r


def guards(items, mm, ans):
    """five safeguards and V6a done by the code on the reading R that the model wrote itself; the same reports for all (those with every safeguard), main group and the reports that say that no rain fell, six cells"""
    use = [dict(o, cell=o["part"] + " " + o["cell"]) for o in items if o.get("guard")]
    y = L(np.array([mm[o["id"]] for o in use])); n = np.array([o["N"] for o in use], float); cell = np.array([o["cell"] for o in use]); get = lambda m, a, key="mm": np.array([analyse.value(ans, m, o["id"], a, key=key) for o in use])
    P, right = {}, {}
    for m in MS:
        R = get(m, "V6a", "report")
        for g in ("V6a", "V7", "V8", "V9"): P[g, m] = get(m, g)
        P["V6b", m] = amounts.merge(n, get(m, "V6b", "report"), get(m, "V6b", "weight")); P["V6a by code, own R", m] = amounts.merge(n, R, T.WEIGHT); P["V6c by code, answer T", m] = amounts.merge(n, get(m, "T"), T.WEIGHT)
        right[m] = np.abs(P["V6a", m] - P["V6a by code, own R", m]) <= .2001
    ok = np.all([np.isfinite(v) for v in P.values()], 0); cells = {c: (cell == c) & ok for c in np.unique(cell)}
    G = dict(w=np.ones(len(use)), block=np.array([o["block"] for o in use]), place=np.array([o["place"] for o in use]))
    def fun(w):
        r = {}
        for s, g in (("log", lambda p: (L(p) - y) ** 2), ("mm", lambda p: np.abs(p - E(y)))):
            for sc, cs in (("six cells", list(cells.values())), ("main group", [c for k, c in cells.items() if k.startswith("main")])):
                for (a, m), p in P.items(): r[f"{a}, change against N, %|{s}|{sc}|{m}"] = M.middle([100 * share(w, c, g(p) - g(n), g(n)) for c in cs]); r[f"{a}, difference from N|{s}|{sc}|{m}"] = M.middle([M.ratio(w[c].T @ (g(p) - g(n))[c], w[c].sum(0)) for c in cs])
                for m in MS:
                    d = g(P["V6a", m]) - g(P["V6a by code, own R", m])
                    r[f"V6a by the model minus V6a by code|{s}|{sc}|{m}"] = M.middle([M.ratio(w[c].T @ d[c], w[c].sum(0)) for c in cs])
        for m in MS: r[f"V6a done as told within 0.2 mm, %|-|six cells|{m}"] = M.middle([100 * M.ratio(w[ok].T @ (1.0 * right[m][ok]), w[ok].sum(0))])
        for m in MS:                         # accuracy where the rule was followed and where it was not
            for nm, k in (("followed", ok & right[m]), ("not followed", ok & ~right[m])):
                if k.sum() >= 20: r[f"V6a {nm}: error of the answer minus error of N, mm|-|pooled|{m}"] = M.middle([M.ratio(w[k].T @ (np.abs(P["V6a", m] - E(y)) - np.abs(n - E(y)))[k], w[k].sum(0))])
        return with_mean(r)
    return M.intervals(*M.leave_out(fun, G["w"], dict(block=G["block"], place=G["place"])), main="block"), {k: int(c.sum()) for k, c in cells.items()}, {m: int(right[m][ok].sum()) for m in MS}


def facts(F, items, mm, ans):
    """plain counts, no interval"""
    n, y, r = E(F["z"]["N"]), E(F["y"]), {}
    for b, on in BANDS.items():
        k = on(n); r[f"reports|{b}"] = int(k.sum()); r[f"gauge median, mm|{b}"] = float(np.median(y[k])); r[f"gauge 0 mm, %|{b}"] = 100 * float((y[k] == 0).mean())
        for m in MS:
            v = E(F["f"][m, "N0"])[k]; q = np.percentile(v, (25, 50, 75)); r[f"answer to N alone, quartiles|{b}|{m}"] = " / ".join(f"{x:.1f}" for x in q); r[f"answer to N alone more than 1 mm from N, %|{b}|{m}"] = 100 * float((np.abs(v - n[k]) > 1).mean())
            r[f"answer to both, median of both orders|{b}|{m}"] = float(np.median(np.r_[E(F["f"][m, "Na"])[k], E(F["f"][m, "Nb"])[k]]))
        for c, i in zip(F["names"], F["cells"]): r[f"reports|{b}|{c}"] = int((k & i).sum())
    return r


def main(folder, out=None):
    items, weeks, mm, ans = analyse.load(folder); F = analyse.field_data(items, mm, ans); rows = []
    for part, fun in (("size of N", bands), ("direction", direction), ("classes", by_class), ("wet weeks", wet)):
        rows += [(part, k, *v) for k, v in analyse.real(F, lambda w: fun(F, w)).items()]
    G, count, right = guards(items, mm, ans); rows += [("safeguards", k, *v) for k, v in G.items()] + [("safeguards", f"reports|{k}", v, "", "", "") for k, v in count.items()] + [("safeguards", f"V6a done as told, reports|{m}", v, "", "", "") for m, v in right.items()]
    k = E(F["y"]) >= 5; rows += [("wet weeks", "reports with a gauge of at least 5 mm", int(k.sum()), "", "", "")] + [("wet weeks", f"reports with a gauge of at least 5 mm|{c}", int((k & i).sum()), "", "", "") for c, i in zip(F["names"], F["cells"])]
    rows += [("facts", k, v, "", "", "") for k, v in facts(F, items, mm, ans).items()]
    if out:
        with open(out, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow(("part", "result", "estimate", "standard error", "low 95", "high 95")); w.writerows([[x if isinstance(x, str) else round(x, 5) for x in r] for r in rows])
    return rows


if __name__ == "__main__":
    for p, k, v, s, a, b in main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None): print(f"{p:10} {k:74} " + (f"{v:9.3f} [{a:8.3f}; {b:8.3f}]" if s != "" else str(v if isinstance(v, str) else round(v, 2))))
