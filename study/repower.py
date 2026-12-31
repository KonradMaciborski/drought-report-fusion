"""After the stage with old reports: the chances of the tests once more, now with the real behaviour of the models beside N, C and U.

    python repower.py DIRECTORY [OUT.csv]        DIRECTORY as for analyse.py

Real reports, plans of 784 and 944: error of O(N), chance of every test alone and in the fixed order, if the effect in the new sample is as large as in the old one and if it is two thirds of it.
Rule of the protocol: the smallest plan in which test 1 has a chance of at least 0.80 at two thirds of the observed effect; if even the largest one is not enough, the study is run as a measurement, without tests.
Texts written for the study: spread of an effect between the eight sets and inside them, and the error to be expected with 240 weeks.
"""
import csv, sys
import numpy as np
from scipy import stats
import analyse, measures as M, power

ONE = ("O_N", "J0_N", "O_C", "J0_C", "O_U", "J0_U", "Rz", "R0")
PARTS, FLOOR = ("O(N)", "M(N)", "O(U)", "M(U)", "Q", "Rz", "R0"), np.array([.1] * 5 + [0, 0])
TESTS = dict(over=(0, 1), again=(2, 3), adjust=(4,), loss=(5, 6))
WANTED = 0.80


def inputs(F):
    """estimates of eight results in each of the four cells and their joint covariance; one state-month or one place left out, the grouping with the larger error of O(N)"""
    y, z, f = F["y"], F["z"], F["f"]
    ms = [m for m in M.MODELS if (m, "Na") in f]
    def fun(w):
        r = {}
        for i, c in enumerate(F["cells"]):
            for k in "NCU":
                p = [M.parts(z[k], y, M.mean_of(f[m, k + "a"], f[m, k + "b"]), f[m, k + "0"], w, [c]) for m in ms]
                r[f"O_{k}|{i}"], r[f"J0_{k}|{i}"] = (M.middle([x[q] for x in p]) for q in ("O", "J0"))
            for q, base in (("Rz", lambda m: z["N"]), ("R0", lambda m: f[m, "N0"])):
                r[f"{q}|{i}"] = M.middle([M.loss_change(y, [f[m, "Na"], f[m, "Nb"]], base(m), w, [c]) for m in ms])
        return r
    names, est, rep, size = M.leave_out(fun, F["w"], dict(block=F["block"], place=F["place"]))
    order = [names.index(f"{q}|{i}") for i in range(len(F["cells"])) for q in ONE]
    cov = [(len(r) - 1) / len(r) * (r - r.mean(0)).T @ (r - r.mean(0)) for r in (v[:, order] for v in rep.values())]
    main = np.array([(q == "O_N") / len(F["cells"]) for _ in F["cells"] for q in ONE])
    return est[order], max(cov, key=lambda C: main @ C @ main), np.array([c.sum() for c in F["cells"]], float), size["block"]


def new_sample(I, plan, missing=0.02):
    """means and covariance of the seven parts of the tests with other numbers of reports in the cells"""
    est, C, n0, _ = I
    d = np.repeat(np.sqrt(n0 / (np.array(plan, float) * (1 - missing))), len(ONE))
    row = lambda **k: np.array([k.get(q, 0) / len(n0) for _ in n0 for q in ONE])
    T = np.array([row(O_N=1), row(O_N=1, J0_N=1), row(O_U=1), row(O_U=1, J0_U=1), row(O_N=1, O_C=-1), row(Rz=1), row(R0=1)])
    return T @ est, T @ (C * np.outer(d, d)) @ T.T


def weaker(mu):
    """every overshoot and every loss at two thirds; what the gauges support stays as it is"""
    m = mu * np.array([2 / 3, 1, 2 / 3, 1, 2 / 3, 2 / 3, 2 / 3])
    m[1], m[3] = mu[1] - (mu[0] - m[0]), mu[3] - (mu[2] - m[2])
    return m


def simulate(mu, C, active=M.ORDER, df=power.DF, n=60000, seed=1):
    """-> chance of every active test alone and of the active tests in their order, both as {identifier: chance}"""
    if not np.isfinite(mu).all():
        raise ValueError("expected results that are not finite")
    r, sd, ids = np.random.default_rng(seed), power.checked_sd(C), [i for i in M.ORDER if i in active]
    if not ids:
        return {}, {}
    e = r.multivariate_normal(mu, C, n, method="eigh")
    low = e - power.tc(df) * sd * np.sqrt(r.chisquare(df, (n, 1)) / df)
    t = np.array([(low[:, i] > FLOOR[list(i)]).all(1) for i in (list(TESTS[k]) for k in ids)]).T
    return dict(zip(ids, t.mean(0))), dict(zip(ids, np.cumprod(t, 1).mean(0)))


def advice(I, active=M.ORDER, plans=(("784", power.PLANS["chosen, 784"]), ("944", power.PLANS["larger, 944"]))):
    """-> rows (plan, size of the effect, seven true values, error of O(N), chances alone, chances in order), decision.  Without the test `over` there is no confirming study of the models, whatever the chances of the others"""
    if "over" not in active:
        return [], "no test of the models: spare study"
    rows, best = [], None
    for name, plan in plans:
        mu, C = new_sample(I, plan)
        for what, m in (("as observed", mu), ("two thirds", weaker(mu))):
            t, s = simulate(m, C, active)
            rows.append((name, what, m, float(power.checked_sd(C)[0]), t, s))
        if best is None and t["over"] >= WANTED:
            best = name
    return rows, f"plan of {best} reports" if best else "measurement only, no tests"


def sets(B, name, weeks=240):
    """one contrast of the written texts, mean of the models -> spread between the sets, spread inside them, error to be expected with this number of weeks"""
    ms = sorted({m for m, _ in B["f"]})
    c, one = M.CONTRAST[name], []
    for s in np.unique(B["set"]):
        k = B["set"] == s
        val = lambda w: M.middle([M.A(B["z"], -sum(q * B["f"][m, a] for a, q in c.items()), w, [k]) for m in ms])
        w = B["w"]
        r = val(np.where(np.eye(len(w), dtype=bool)[:, k], 0.0, w[:, None]))        # one week of the set left out in turn
        one.append((val(w), (k.sum() - 1) / k.sum() * ((r - r.mean()) ** 2).sum(), k.sum()))
    e, v, n = np.array(one).T
    between, inside = max(0.0, e.var(ddof=1) - v.mean()), float(np.mean(v * n))
    return float(np.sqrt(between)), float(np.sqrt(inside)), float(np.sqrt(between / len(e) + inside / weeks))


def main(folder, out=None):
    items, weeks, mm, ans = analyse.load(folder)
    I = inputs(analyse.field_data(items, mm, ans))
    active = analyse.settings(folder)["active"]                 # an empty list from the protocol stays empty: it means no test, not a missing decision
    if active is None: active = analyse.active_after(analyse.results(folder)["decisions"])
    rows, decision = advice(I, active)
    B = analyse.written_data(weeks, ans)
    written = {k: sets(B, k) for k in M.CONTRAST if all((m, a) in B["f"] for m in {m for m, _ in B["f"]} for a in M.CONTRAST[k])}
    if out:
        with open(out, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow(("plan", "effect", *PARTS, "error of O(N)", *([f"{i} alone" for i in rows[0][4]] if rows else []), *([f"up to {i} in order" for i in rows[0][5]] if rows else [])))
            w.writerows([[a, b, *np.round(m, 4), round(s, 5), *np.round(list(t.values()), 4), *np.round(list(o.values()), 4)] for a, b, m, s, t, o in rows])
            w.writerow(("contrast", "between the sets", "inside the sets", "error with 240 weeks")); w.writerows([[k, *np.round(v, 4)] for k, v in written.items()])
    return rows, decision, written, active


if __name__ == "__main__":
    rows, decision, written, active = main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print("plan, effect      | " + "  ".join(f"{p:>6}" for p in PARTS) + " | error | alone | in order; active tests: " + ", ".join(active))
    for a, b, m, s, t, o in rows:
        print(f"{a} {b:13} | " + "  ".join(f"{x:6.2f}" for x in m) + f" | {s:.3f} | " + "  ".join(f"{x:.2f}" for x in t.values()) + "  | " + "  ".join(f"{x:.2f}" for x in o.values()))
    print("decision by the rule of the protocol:", decision)
    print("texts written for the study: contrast, spread between the sets, inside them, error with 240 weeks")
    for k, v in written.items():
        print(f"  {k:32} {v[0]:.3f}  {v[1]:.3f}  {v[2]:.3f}")
