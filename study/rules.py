"""Invented readers for the diagnosis of single answers: does a rule that only chooses one source get called repeated use?  All values are artificial, no language model answered anything here.  The names of the models are keys of the program.

    python rules.py [OUT.csv]
"""
import csv, sys
import numpy as np
import analyse, measures as M, sources, world as W

L, E = np.log1p, np.expm1


def world(n=784, seed=20261231, counts=(240, 160, 240, 144)):
    """invented reports of the planned size: gauge y and the numbers N, C, U as shown, rounded to 0.1 mm"""
    D = W.draw(n, seed)
    return dict(y=D["y"], w=np.ones(n), cells=[np.repeat(np.arange(4), counts) == i for i in range(4)], z={k: L(np.round(E(D[k]), 1)) for k in "NCU"}, f={}, block=np.arange(n) // 8, place=np.arange(n) // 2)


def pick(F, how, seed=1, noise=0.0, t=0.0, other=None):
    """invented readers beside a report of drought.  how(z, r, order) -> True where the answer is the text alone; everywhere else the number, or other(z)"""
    g = np.random.default_rng(seed); n = len(F["y"]); z = F["z"]; f = {}
    shown = lambda v: L(np.round(E(np.clip(v, 0, None)), 1)); shake = lambda v: shown(v + noise * g.normal(size=n)) if noise else v; some = np.arange(n) < 200
    for m in M.MODELS:
        u = g.random(n); own = np.full(n, float(t)); f[m, "T"] = shake(own); f[m, "T2"] = np.where(some, shake(own), np.nan)
        for k in "NCU":
            rest = z[k] if other is None else shown(other(z[k])); a = {o: np.where(how(z[k], u, o), own, rest) for o in "ab"}
            f[m, k + "0"] = z[k]; f[m, k + "a"], f[m, k + "b"] = shake(a["a"]), shake(a["b"]); f[m, k + "a2"] = np.where(some, shake(a["a"]), np.nan)
        f[m, "U02"] = np.where(some, z["U"], np.nan); f[m, "Uk"], f[m, "Ur"] = z["U"], f[m, "Ub"]
    return dict(F, f=f)


def judged(G, W=None):
    """results, diagnosis beside U and verdicts of the full protocol"""
    I, D = analyse.field_all(G), analyse.real(G, lambda w: sources.all_(G, w, "U")); s = M.sequence(I)
    W = W or {f"{k}|{m}": (.4, .02, .35, .45) for k in ("drought, used", "drought, used, time fixed") for m in M.MODELS + ("mean",)}
    return I, D, s, sources.verdicts(I, W, D, M.ORDER, s)


NO = lambda z, u, o: u < 0
RULES = (
    ("text in 25% of the answers, else the number", dict(how=lambda z, u, o: u < .25)),
    ("text in 38% of the answers, else the number", dict(how=lambda z, u, o: u < .38)),
    ("text in 60% of the answers, else the number", dict(how=lambda z, u, o: u < .60)),
    ("the same with 38% and noise of 0.10", dict(how=lambda z, u, o: u < .38, noise=.10)),
    ("the same with 38% and noise of 0.40", dict(how=lambda z, u, o: u < .38, noise=.40)),
    ("choice turns round with the order of the blocks", dict(how=lambda z, u, o: (u < .38) == (o == "a"))),
    ("text when the number is below 8 mm", dict(how=lambda z, u, o: z < L(8.0))),
    ("always the text (drought read as a dry week)", dict(how=lambda z, u, o: u < 2)),
    ("always the same constant of 1 mm, text alone 0 mm", dict(how=NO, other=lambda z: 0 * z + L(1.0))),
    ("fixed weight: 0.54 of the number after every drought", dict(how=NO, other=lambda z: .54 * z)),
    ("constant 0.5 taken off on the log scale", dict(how=NO, other=lambda z: z - .5)),
    ("right answers, answer to the number alone raised by a fifth", None),
)


def table():
    F, rows = world(), []
    for name, k in RULES:
        G = pick(F, **k) if k else pick(F, NO)
        if k is None:
            G["f"].update({(m, a + "0"): 1.2 * F["z"][a] for m in M.MODELS for a in "NCU"}); G["f"].update({(m, a + o): F["y"] for m in M.MODELS for a in "NCU" for o in "ab"})
        I, D, s, v = judged(G); d = lambda q, t="narrow": float(D[f"{q}|{t}|U|mean"][0])
        rows.append(dict(rule=name, passed="".join(str(i + 1) for i, x in enumerate(s) if x[2] == "passed") or "-", O_N=I["O|N|mean"][0], O_U=I["O|U|mean"][0], M_U=I["M|U|mean"][0], S_U=I["S|U|mean"][0], G_U=I["G|U|mean"][0], M_left_narrow=d("M left"), M_left_wide=d("M left", "wide") if "M left|wide|U|mean" in D else np.nan, one_source=sum(d(f"share {c}") for c in sources.ONE), between=d("share between"), verdict=v["plural"]))
    return rows


if __name__ == "__main__":
    R = table()
    print("texts written for the study are taken to agree (drought beside U 0.40 [0.35; 0.45]), so that only the answers to reports decide; passed: tests in their order")
    for r in R:
        print(f"{r['rule']:60} passed {r['passed']:5}" + " ".join(f"{k} {r[k]:6.2f}" for k in list(r)[2:-1]) + f" | {r['verdict']}")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows([{k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in R])
