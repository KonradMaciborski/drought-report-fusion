"""Chances of the planned secondary tests and of the comparison with the text alone, with their own covariance.  A forecast from old reports, on which the thesis was chosen; it holds only if the new sample behaves like the old one.

    python chances.py DIRECTORY [OUT.csv]

Per cell: O and J0 beside N and U, Rz and R0 (the main tests), and in mm and log units F-z beside C and N for every model and F-T beside C.  Joint covariance from leaving out one state-month, or one place, in turn; both are used and the smaller chance is given.
Reports in the cells grow to the plan, 2% missing.  Effects: as observed, two thirds, one half.  Errors vary as with 200 degrees of freedom, as in power.py.
"""
import csv, sys
import numpy as np
import analyse, config, fuse, measures as M, power, repower

SIM = 100000


def inputs(F, keep=None):
    F = dict(F, cells=[c & (True if keep is None else keep) for c in F["cells"]]); y, z, f, X = F["y"], F["z"], F["f"], fuse.table(F)
    def fun(w):
        r = {}
        for i, c in enumerate(F["cells"]):
            for k in "NU":
                p = [M.parts(z[k], y, M.mean_of(f[m, k + "a"], f[m, k + "b"]), f[m, k + "0"], w, [c]) for m in M.MODELS]
                for q in ("O", "J0"): r[f"{q}_{k}", i] = M.middle([x[q] for x in p])
            for q, base in (("Rz", lambda m: z["N"]), ("R0", lambda m: f[m, "N0"])): r[q, i] = M.middle([M.loss_change(y, [f[m, "Na"], f[m, "Nb"]], base(m), w, [c]) for m in M.MODELS])
            for s in fuse.LOSS:
                for m in M.MODELS:
                    for k, b in (("C", "z"), ("N", "z"), ("C", "T"), ("N", "T"), ("C", "f0")): r[f"{s} {k} F-{b} {m}", i] = M.middle([M.ratio(w[c].T @ (X[s, k, "F", m] - X[s, k, b, m])[c], w[c].sum(0))])
        return r
    names, est, rep, size = M.leave_out(fun, F["w"], dict(block=F["block"], place=F["place"]))
    return names, est, {g: (len(v) - 1) / len(v) * (v - v.mean(0)).T @ (v - v.mean(0)) for g, v in rep.items()}, np.array([c.sum() for c in F["cells"]], float)


def sample(I, plan, missing=.02):
    """means over the cells and their covariance in the new sample"""
    names, est, C, n0 = I; d = np.array([np.sqrt(n0[i] / (plan[i] * (1 - missing))) for _, i in names]); what = list(dict.fromkeys(k for k, _ in names))
    T = np.array([[(a == q) / len(n0) for a, _ in names] for q in what]); return what, T @ est, {g: T @ (v * np.outer(d, d)) @ T.T for g, v in C.items()}


def chances(I, plan, part, seed=1):
    what, mu, C = sample(I, plan); at = {k: i for i, k in enumerate(what)}; mu = mu.copy()
    J0 = {k: mu[at["J0_" + k]] for k in "NU"}
    mu = mu * np.array([1 if k.startswith("J0") else part for k in what]); out = {}
    for g, V in C.items():
        r = np.random.default_rng(seed); T = np.eye(len(what)); T[at["J0_N"], at["O_N"]] = T[at["J0_U"], at["O_U"]] = 1          # M = O + J0
        m, W = T @ mu, T @ V @ T.T; sd = power.checked_sd(W); e = r.multivariate_normal(m, W, SIM, method="eigh"); h = power.tc(200) * sd * np.sqrt(r.chisquare(200, (SIM, 1)) / 200); lo, hi = e - h, e + h; q = lambda k: at[k]
        mean = lambda k: np.array([(w.rsplit(" ", 1)[0] == k and w.rsplit(" ", 1)[1] in M.MODELS) / 3 for w in what]); se = np.sqrt(r.chisquare(200, SIM) / 200) * power.tc(200)
        def side(k): v = mean(k); return e @ v, se * np.sqrt(v @ W @ v)
        o = {"over": (lo[:, q("O_N")] > .1) & (lo[:, q("J0_N")] > .1), "again": (lo[:, q("O_U")] > .1) & (lo[:, q("J0_U")] > .1), "loss": (lo[:, q("Rz")] > 0) & (lo[:, q("R0")] > 0)}; seq = np.all([o[k] for k in o], 0)
        o["over, again, loss in order"] = seq
        for s in fuse.LOSS:
            (c, hc), (n, hn), (t, ht) = side(f"{s} C F-z"), side(f"{s} N F-z"), side(f"{s} C F-T"); a, b = c + hc < 0, n - hn > 0
            o[f"{s}: mean better than C"], o[f"{s}: mean worse than N"], o[f"{s}: direction, mean"] = a, b, a & b
            each = {x: (hi[:, q(f"{s} C F-z {x}")] < 0) & (lo[:, q(f"{s} N F-z {x}")] > 0) for x in M.MODELS}
            for x in M.MODELS: o[f"{s}: direction, {x}"] = each[x]; o[f"{s}: beside C better than the text alone, {x}"] = hi[:, q(f"{s} C F-T {x}")] < 0; o[f"{s}: beside N better than the text alone, {x}"] = hi[:, q(f"{s} N F-T {x}")] < 0
            al = np.all(list(each.values()), 0); o[f"{s}: direction, all three"] = al; o[f"{s}: whole chain up to direction, mean"] = seq & a & b; o[f"{s}: whole chain up to direction, all three"] = seq & a & b & al
            o[f"{s}: beside C better than the text alone, mean"] = t + ht < 0
        for k, v in o.items(): out[k] = min(out.get(k, 1), float(v.mean()))
    return out


def main(folder, out=None):
    items, weeks, mm, ans = analyse.load(folder); F = analyse.field_data(items, mm, ans); plan = [config.STUDY["main"][c] for c in F["names"]]; rows = []
    for who, keep in (("all reports", None), ("without N = 0", F["z"]["N"] > 0)):
        I = inputs(F, keep); share = np.array([np.mean(keep[c]) if keep is not None else 1 for c in F["cells"]]); p = [a * b for a, b in zip(plan, share)]
        for name, part in (("as observed", 1), ("two thirds", 2 / 3), ("one half", .5)): rows += [(who, name, k, v) for k, v in chances(I, p, part).items()]
    if out:
        with open(out, "w", newline="", encoding="utf8") as f: w = csv.writer(f); w.writerow(("reports", "size of the effects", "condition", "chance")); w.writerows([[a, b, c, round(d, 4)] for a, b, c, d in rows])
    return rows


if __name__ == "__main__":
    R = main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None); D = {(a, b, c): d for a, b, c, d in R}
    for a in ("all reports", "without N = 0"):
        print("\n" + a + f"{'':50} observed  2/3   1/2")
        for c in dict.fromkeys(c for x, _, c, _ in R if x == a): print(f"  {c:62} " + "  ".join(f"{D[a, b, c]:.3f}" for b in ("as observed", "two thirds", "one half")))
