"""Chances of the planned tests.  Everything here is a calculation or a simulation of scenarios, never an observation.

Input: power-inputs.json, aggregates of the pilot.  Nobody asked the models about the new numbers, so their answers were projected under four assumptions:
    share  the same share is taken from every number          shift  the same amount in log units
    line   the answer follows the number as in the pilot      same   the answer does not follow the number at all
The error of every cell shrinks with the root of the number of reports.  Joint chances use the covariance of the results in the pilot.

    python power.py [OUT.csv]
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy import stats

IN = json.loads((Path(__file__).parent / "power-inputs.json").read_text())
CELLS, N0, MEAS = IN["cells"], np.array(IN["n"], float), IN["measures"]
LIMIT, DF, SIM, ROWS = 0.10, 200, 60000, []
PLANS = {"first plan, 640": (200, 120, 200, 120), "proportional, 800": (250, 150, 250, 150), "chosen, 784": (240, 160, 240, 144), "larger, 944": (300, 200, 300, 144), "old reports, 441": (112, 53, 200, 76)}
STOCK = (1189, 768, 434, 144)                      # reports that pass all rules if 70% of the candidates have complete readings
EFFECTS = (0.296, 0.264, 0.217, 0.197, 0.181, 0.150)  # projections share, line, same; two thirds of the first; a scenario between them; a weak effect
tc = lambda df=DF: stats.t.ppf(0.975, df)


def chance(effect, limit, se, df=DF):
    """chance that the lower limit of the 95% interval lies above the limit"""
    return float(stats.t.sf(tc(df) - (effect - limit) / se, df))


def error_for(effect, limit, wanted, df=DF):
    return (effect - limit) / (tc(df) + stats.t.ppf(wanted, df))


def checked_sd(C):
    """roots of the diagonal.  A variance that is zero in theory may come out as -1e-22; anything clearly below zero, not a number or infinite is an error and no decision is made from it"""
    v = np.diag(C)
    if not np.isfinite(C).all():
        raise ValueError("covariance with values that are not finite")
    if (v < -64 * np.finfo(float).eps * np.maximum(1.0, np.abs(v))).any():
        raise ValueError(f"negative variance: {v}")
    return np.sqrt(np.maximum(v, 0.0))


def note(part, what, value, **k):
    ROWS.append(dict(part=part, what=what, value=round(float(value), 5), **k))


def results(assume, plan, missing=0.02, wider=1.0):
    """means and covariance of O_N M_N O_U M_U Q R in a new sample"""
    a = IN["assumptions"][assume]
    mu, S = np.array(a["estimate"]), np.array(a["covariance"])
    d = np.repeat(np.sqrt(N0 / (np.array(plan, float) * (1 - missing))), len(MEAS)) * wider
    S = S * np.outer(d, d)
    row = lambda q: np.array([0.25 * (MEAS[i % len(MEAS)] == q) for i in range(len(mu))])
    T = np.array([row("O_N"), row("O_N") + row("J_N"), row("O_U"), row("O_U") + row("J_U"), row("O_N") - row("O_C"), row("R_N")])
    return T @ mu, T @ S @ T.T


NAMES = ("O(N)", "M(N)", "O(U)", "M(U)", "Q", "R")
def raw(mu, S, df=DF, seed=1):
    """-> chance of each part, and for every simulated study which of the four tests is passed.  Estimated errors vary as with df degrees of freedom, one common factor for all results"""
    r = np.random.default_rng(seed)
    sd = checked_sd(S)
    e = r.multivariate_normal(mu, S, SIM, method="eigh")
    se = sd * np.sqrt(r.chisquare(df, (SIM, 1)) / df)
    low = e - tc(df) * se
    p = low > np.array([LIMIT] * 5 + [0])
    tests = np.c_[p[:, 0] & p[:, 1], p[:, 2] & p[:, 3], p[:, 4], p[:, 5]]
    return p.mean(0), tests


def simulate(mu, S, df=DF, seed=1):
    """-> chance of each part, of each test, and of reaching and passing the tests in their order"""
    p, tests = raw(mu, S, df, seed)
    return p, tests.mean(0), np.cumprod(tests, 1).mean(0)


def spare(plan):
    """spare study, no question to a model: change of the squared error of the number U against N, per cent, mean of the four cells, and its error in a new sample.  The constant of the rule was learned in other states and months"""
    s = IN["spare"]
    d = np.sqrt(N0 / np.array(plan, float))
    return float(np.mean(s["estimate"])), float(np.sqrt((np.array(s["covariance"]) * np.outer(d, d)).sum()) / 4)


def weaker(mu, how):
    """O N, M N, O U, M U, Q, R when the overshoot is weaker; the need stays as it is"""
    m = mu.copy()
    f = (lambda x, l: x * 2 / 3) if how == "effect" else (lambda x, l: l + (x - l) * 2 / 3 if x > l else x)
    m[0], m[2], m[4], m[5] = f(mu[0], LIMIT), f(mu[2], LIMIT), f(mu[4], LIMIT), f(mu[5], 0)
    m[1], m[3] = mu[1] - (mu[0] - m[0]), mu[3] - (mu[2] - m[2])
    return m


def main():
    print("1. CHECK TABLE, t with 200 degrees of freedom, error 0.032, limit 0.10")
    for e, theirs in ((0.271, 99.96), (0.10 + 0.171 * 2 / 3, 94.34), (0.271 * 2 / 3, 70.82), (0.130, 15.11), (0.100, 2.50), (0.0, None)):
        p = 100 * chance(e, LIMIT, 0.032)
        print(f"   true value {e:.3f}: {p:.4f}%" + (f", expected {theirs}%" if theirs else ", no effect at all: practically never"))
        note("check", f"true value {e:.3f}, error 0.032", p / 100, unit="chance")
    s = error_for(0.271 * 2 / 3, LIMIT, 0.8)
    print(f"   error needed for 80% at 0.181: {s:.4f}; by plain scaling {640 * (0.032 / s) ** 2:.0f} reports instead of 640")
    print("   the 0.948 of the first version belongs to two thirds of the DISTANCE from the limit (0.214, error 0.0319), and its 'no effect' column (0.025) to a true value AT the limit")
    note("check", "error needed for 80% at two thirds of the effect", s, unit="error")

    print("\n2. ERROR OF O(N) BY PLAN (projection 'share', 2% of answers missing) and chance of test 1")
    print(f"   {'plan':20} {'cells':>22}  possible   error   " + "".join(f"{x:>12}" for x in EFFECTS))
    for k, plan in PLANS.items():
        mu, S = results("share", plan); se = np.sqrt(S[0, 0]); ok = all(a <= b for a, b in zip(plan, STOCK))
        ps = [chance(e, LIMIT, se) for e in EFFECTS]
        print(f"   {k:20} {'/'.join(map(str, plan)):>22}  {'yes' if ok else 'NO':8} {se:.4f}  " + "".join(f"{p:12.3f}" for p in ps))
        note("plan", k + ": error of O(N)", se, unit="error")
        [note("plan", f"{k}: chance of test 1 at {e}", p, unit="chance") for e, p in zip(EFFECTS, ps)]
    full = results("share", [1e9] * 4)[1][0, 0]
    d = np.diag(np.array(IN["assumptions"]["share"]["covariance"]))[0::len(MEAS)] * N0
    print("   the smallest cell limits the plan: CMOR with rain at another time has at most 144 reports; share of the variance of O(N) by cell in the chosen plan: " + ", ".join(f"{c} {v:.0%}" for c, v in zip(CELLS, (d / np.array(PLANS['chosen, 784'])) / (d / np.array(PLANS['chosen, 784'])).sum())))

    plan = PLANS["chosen, 784"]
    print(f"\n3. THE FOUR TESTS, chosen plan {'/'.join(map(str, plan))}; each test alone | reached and passed in the fixed order")
    print("   overshoot            true values: " + " ".join(f"{n:>6}" for n in NAMES) + "   | test 1    2     3     4   | 1     1-2   1-3   1-4")
    for a in ("share", "shift", "line", "same"):
        mu, S = results(a, plan)
        for nm, m in (("as projected", mu), ("2/3 of the distance", weaker(mu, "distance")), ("2/3 of the effect", weaker(mu, "effect"))):
            _, t, c = simulate(m, S)
            print(f"   {a:6} {nm:20} " + " ".join(f"{x:6.2f}" for x in m[:5]) + f" {m[5]:6.0f}   |  " + "  ".join(f"{x:.2f}" for x in t) + "  | " + "  ".join(f"{x:.2f}" for x in c))
            for i in range(4): note("tests", f"{a}, {nm}: test {i + 1} alone", t[i], unit="chance"); note("tests", f"{a}, {nm}: tests 1-{i + 1} in order", c[i], unit="chance")
    mu, S = results("share", plan)
    for nm, m in (("O and M at the limit, all others as projected", np.r_[0.1, 0.1 + 0.151, mu[2:]]), ("answers right beside every number", np.array([0, 0.151, 0, 0, 0, -20.0])), ("text ignored", np.array([-0.151, 0, 0, 0, 0.45, 0.0])), ("already used report respected, drought taken for a dry week", np.array([0.296, 0.447, 0, 0, 0.48, 94.0]))):
        _, t, c = simulate(m, S)
        print(f"   {nm:58} | " + "  ".join(f"{x:.3f}" for x in t) + " | " + "  ".join(f"{x:.3f}" for x in c))
        [note("false alarms", f"{nm}: tests 1-{i + 1} in order", c[i], unit="chance") for i in range(4)]
    print("   the product of the four single chances is not the chance of the sequence: 'share', 2/3 of the effect: product {:.2f}, sequence {:.2f}".format(np.prod(simulate(weaker(mu, "effect"), S)[1]), simulate(weaker(mu, "effect"), S)[2][3]))

    print("\n3a. THE SAME, SPLIT: O(N) alone, M(N) alone, both together (that is test `over`), and the whole sequence for every set of active tests; smaller effect everywhere (2/3 of the effect)")
    orders = {"over, again, adjust, loss": (0, 1, 2, 3), "over, adjust, loss": (0, 2, 3), "over, again, loss": (0, 1, 3), "over, loss": (0, 3), "over": (0,)}
    print(f"   {'plan':22} {'projection':8} O(N)  M(N)  both | " + " | ".join(orders))
    for k, pl in (("784", PLANS["chosen, 784"]), ("944", PLANS["larger, 944"]), ("minimum in every cell", tuple(int(np.ceil(x * 2 / 3)) for x in PLANS["chosen, 784"]))):
        for a in ("share", "shift", "line", "same"):
            mu, S = results(a, pl); m = weaker(mu, "effect"); p, tests = raw(m, S); s = {o: tests[:, list(i)].all(1).mean() for o, i in orders.items()}
            print(f"   {k:22} {a:8}   {p[0]:.2f}  {p[1]:.2f}  {tests[:, 0].mean():.2f} | " + " | ".join(f"{v:{len(o)}.2f}" for o, v in s.items()))
            [note("active tests", f"{k}, {a}, two thirds of the effect: {o}", v, unit="chance") for o, v in {"O(N) alone": p[0], "M(N) alone": p[1], **{"active " + o: v for o, v in s.items()}}.items()]

    print("\n4. WHAT MAKES THE CHANCES WORSE, projection 'share', 2/3 of the effect: test 1 | tests 1-4 in order")
    for nm, kw, df in (("as planned", {}, DF), ("10% of answers missing", dict(missing=.10), DF), ("errors larger by a quarter (behaviour of the models at new numbers varies more)", dict(wider=1.25), DF), ("only 100 state-months", {}, 100)):
        mu, S = results("share", plan, **kw); _, t, c = simulate(weaker(mu, "effect"), S, df); print(f"   {nm:82} {t[0]:.2f} | {c[3]:.2f}"); note("worse", nm + ": test 1", t[0], unit="chance"); note("worse", nm + ": tests 1-4", c[3], unit="chance")
    small = [int(np.ceil(x * 2 / 3)) for x in plan]; mu, S = results("share", small); _, t, c = simulate(weaker(mu, "effect"), S); print(f"   every cell at two thirds of the plan ({'/'.join(map(str, small))}){'':30} {t[0]:.2f} | {c[3]:.2f}"); note("worse", "two thirds of the plan: test 1", t[0], unit="chance")

    print("\n5. THE OLD REPORTS (441): how often the rules written for this stage lead to each decision, by the true value")
    mu, S = results("share", PLANS["old reports, 441"]); so, su, sq = np.sqrt(S[0, 0]), np.sqrt(S[3, 3]), np.sqrt(S[4, 4]); df = 53
    for nm, se, vals in (("the thesis falls: upper limit of O(N) below 0.10", so, (0, .05, .10, .15, .217, .296)), ("double counting falls: upper limit of M(U) below 0.10", su, (0, .05, .10, .15, .260, .439)), ("adjustment is enough: upper limit of Q below 0.10", sq, (0, .05, .10, .166, .480))):
        print(f"   {nm:58} error {se:.3f}: " + ", ".join(f"{v:.2f} -> {stats.t.cdf((LIMIT - v) / se - tc(df), df):.2f}" for v in vals)); [note("old reports", f"{nm}, true value {v}", stats.t.cdf((LIMIT - v) / se - tc(df), df), unit="chance") for v in vals]

    print("\n6. TEXTS WRITTEN FOR THE STUDY: error = root(between sets^2 / sets + within^2 / weeks); between: spread of the effect over the eight sets, within: spread over weeks inside a set (both assumed, to be replaced by the stage with old reports)")
    for b in (.05, .10, .15):
        for wi in (.3, .5):
            line = []
            for sets, weeks in ((4, 240), (8, 160), (8, 240), (8, 480)):
                se = np.sqrt(b ** 2 / sets + wi ** 2 / weeks); q = stats.t.ppf(.975, sets - 1); line.append(f"{sets} sets, {weeks} weeks: {se:.3f}, 80% at {LIMIT + (q + stats.t.ppf(.8, sets - 1)) * se:.2f}, whole interval within 0.10 at zero effect {max(0, 2 * stats.t.cdf(LIMIT / se - q, sets - 1) - 1):.2f}"); note("written texts", f"between {b}, within {wi}, {sets} sets, {weeks} weeks: error", se, unit="error")
            print(f"   between {b:.2f}, within {wi:.1f} | " + " | ".join(line))
    print("   more sets help, more weeks hardly do; reports, weeks, sets, models and questions are different units and are never added up")

    print("\n7. THE SPARE STUDY, no question to a model: the rule in code with one constant lowers the squared error of the number of the week in the main group; passed when the upper limit of the change lies below zero")
    for nm, pl in (("chosen, 784", plan), ("every cell at two thirds of the plan", small)):
        e, se = spare(pl); ps = [chance(-e * f, 0, se) for f in (1, 2 / 3, 1 / 2)]
        print(f"   {nm:38} change in the pilot {e:.1f}%, error {se:.2f}; chance as in the pilot {ps[0]:.3f}, two thirds {ps[1]:.3f}, half {ps[2]:.3f}")
        note("spare", nm + ": error of the change, points", se, unit="error"); [note("spare", f"{nm}: chance, {w}", p, unit="chance") for w, p in zip(("effect of the pilot", "two thirds of it", "half of it"), ps)]
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, ["part", "what", "value", "unit"]); w.writeheader(); w.writerows(ROWS)


if __name__ == "__main__":
    main()
