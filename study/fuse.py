"""Does the answer with both sources do better than each source alone?  Real reports of the main group.

    python fuse.py DIRECTORY [OUT.csv]          DIRECTORY as for analyse.py; nothing is asked

For one model and one number k (N, C or U) four things are compared on the same reports
    F  answer to the report and the number, two orders; the loss of every order is taken first and averaged afterwards
    z  the number that was shown              f0  answer of the same model to the number alone              T  answer of the same model to the report alone
Losses: mm  absolute error in millimetres;  log  squared error on ln(1 + mm).
A result is computed in each of the four cells and the cells have equal weight; the mean of the models is the plain mean of three fixed models.
    loss|log|C|F|gemma         mean loss                      dif|log|C|F-T|gemma     paired difference of the mean losses, in the unit of the loss
    pct|log|C|F-z|gemma        mean over the cells of 100 x (loss of F / loss of the reference - 1)
    ptC|log|C|F-T|gemma        difference of the changes against z of F and of T, points: both have the loss of z as the base
Direction (turn): D = [L(F_N) - L(N)] - [L(F_C) - L(C)] = A + B with A = L(F_N) - L(F_C), B = L(C) - L(N); D0 the same with the model's own answers N0 and C0.
Intervals: one state-month, then one place left out, the whole result computed again; the larger of the two jackknife errors; t with (number of state-months - 1) degrees of freedom.
"""
import csv, sys
import numpy as np
import analyse, measures as M

L, E = np.log1p, np.expm1
LOSS = {"mm": lambda p, y: np.abs(E(p) - E(y)), "log": lambda p, y: (p - y) ** 2}
PAIRS = (("F", "z"), ("F", "f0"), ("F", "T"), ("T", "z"), ("f0", "z"))


def table(F):
    """losses of every report: {(scale, number, source, model): vector}"""
    y, f, z, out = F["y"], F["f"], F["z"], {}
    for s, g in LOSS.items():
        for k in z:
            for m in M.MODELS:
                if (m, k + "a") not in f: continue
                out[s, k, "F", m] = (g(f[m, k + "a"], y) + g(f[m, k + "b"], y)) / 2
                out[s, k, "z", m], out[s, k, "f0", m], out[s, k, "T", m] = g(z[k], y), g(f[m, k + "0"], y), g(f[m, "T"], y)
    return out


def compare(F, w=None, cells=None, X=None):
    w = F["w"] if w is None else w; X = table(F) if X is None else X; ok = np.all([np.isfinite(v) for v in X.values()], 0); r = {}
    cells = [c & ok for c in (F["cells"] if cells is None else cells)]
    mean = {q: np.array([M.ratio(w[c].T @ v[c], w[c].sum(0)) for c in cells]) for q, v in X.items()}         # cells first
    ms = [m for m in M.MODELS if ("mm", "N", "F", m) in X]; mid = lambda v: M.middle(list(v))
    for s in LOSS:
        for k in F["z"]:
            for m in ms:
                q = {a: mean[s, k, a, m] for a in ("F", "z", "f0", "T")}
                for a, v in q.items(): r[f"loss|{s}|{k}|{a}|{m}"] = mid(v)
                for a, b in PAIRS:
                    r[f"dif|{s}|{k}|{a}-{b}|{m}"] = mid(q[a] - q[b]); r[f"pct|{s}|{k}|{a}-{b}|{m}"] = mid(100 * (M.ratio(q[a], q[b]) - 1))
                r[f"ptC|{s}|{k}|F-T|{m}"] = mid(100 * M.ratio(q["F"] - q["T"], q["z"]))
        for m in ms:
            g = lambda k, a: mean[s, k, a, m]
            r[f"turn|{s}|A|{m}"], r[f"turn|{s}|B|{m}"], r[f"turn|{s}|B0|{m}"] = mid(g("N", "F") - g("C", "F")), mid(g("C", "z") - g("N", "z")), mid(g("C", "f0") - g("N", "f0"))
            r[f"turn|{s}|D|{m}"] = mid(g("N", "F") - g("N", "z") - g("C", "F") + g("C", "z")); r[f"turn|{s}|D0|{m}"] = mid(g("N", "F") - g("N", "f0") - g("C", "F") + g("C", "f0"))
    for q in dict.fromkeys(k.rsplit("|", 1)[0] for k in r): r[f"{q}|mean"] = M.middle([r[f"{q}|{m}"] for m in ms])
    return r


# ---------------------------------------------------------------- planned secondary analysis: the change of direction
SCALE = "mm"            # chosen before the new sample
def turn(R, who, scale=SCALE):
    """better than the usual week and worse than the number of the week, both at once: upper limit of F - C below zero and lower limit of F - N above zero.  D above zero is not enough and is not looked at.
    who: "mean", or "all": each of the three named models has to meet both conditions"""
    one = lambda m: bool(R[f"dif|{scale}|C|F-z|{m}"][3] < 0 and R[f"dif|{scale}|N|F-z|{m}"][2] > 0)
    return one("mean") if who == "mean" else all(one(m) for m in M.MODELS)


def secondary_tests(R, main):
    """main: list from measures.sequence.  The two conditions are judged only after every active main test was passed, first for the mean, then for all three models; so the whole chain keeps the level of 5% and no other correction is needed"""
    going = all(s in ("passed", "not active") for _, _, s in main) and any(s == "passed" for _, _, s in main); out = []
    for who, name in (("mean", "better than C and worse than N, mean of the models"), ("all", "better than C and worse than N, each of the three models")):
        if not going: out.append((who, name, "not reached")); continue
        going = turn(R, who); out.append((who, name, "passed" if going else "not passed"))
    return out


def main(folder, out=None):
    items, weeks, mm, ans = analyse.load(folder); F = analyse.field_data(items, mm, ans); X = table(F)
    R = analyse.real(F, lambda w: compare(F, w, X=X))
    if out:
        with open(out, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow(("result", "scale", "number", "comparison", "model", "estimate", "standard error", "low 95", "high 95"))
            for k, v in R.items():
                p = k.split("|"); p = [p[0], p[1], "", p[2], p[3]] if p[0] == "turn" else p
                w.writerow([*p, *(round(x, 6) for x in v)])
    return F, R


if __name__ == "__main__":
    F, R = main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    show = lambda v, d=3: f"{v[0]:+.{d}f} [{v[2]:+.{d}f}; {v[3]:+.{d}f}]"
    print("reports in the cells", {n: int(c.sum()) for n, c in zip(F["names"], F["cells"])}, "| state-months", len(np.unique(F["block"])), "| places", len(np.unique(F["place"])))
    for s in LOSS:
        for k in "NCU":
            print(f"\n{s}, number {k}")
            for m in M.MODELS + ("mean",):
                print(f"  {m:7} loss " + "  ".join(f"{a} {R[f'loss|{s}|{k}|{a}|{m}'][0]:.2f}" for a in ("F", "z", "f0", "T")))
                for a, b in PAIRS[:4]: print(f"      {a}-{b:3} {show(R[f'dif|{s}|{k}|{a}-{b}|{m}'])}   %: {show(R[f'pct|{s}|{k}|{a}-{b}|{m}'], 1)}")
                print(f"      F-T in points of the loss of the number {show(R[f'ptC|{s}|{k}|F-T|{m}'], 1)}")
        print(f"\n{s}, turn"); [print(f"  {m:7} " + "  ".join(f"{q} {show(R[f'turn|{s}|{q}|{m}'])}" for q in ("D", "A", "B", "D0", "B0"))) for m in M.MODELS + ("mean",)]
    print({w: {s: turn(R, w, s) for s in LOSS} for w in ("mean", "all")})
