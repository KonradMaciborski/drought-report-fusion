"""All checks of the program on invented data.  No question leaves this computer.  An invented reader answers; the technical trial reaches it through a small server on 127.0.0.1, the rest inside this program.

    python test_study.py [OUT.csv]              all parts; every line: number inside the part, ok or WRONG, what is checked, expected, found
    python test_study.py part=NAME [OUT.csv]    one part: numbers, measures, labels, put_aside, choice, gates, attempts, values, protocol, beside, worth, stimuli, chances, whole, stops, kinds
"""
import csv, json, os, sys, tempfile, threading, time, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import amounts, analyse, classes, measures as M, parse, plan, power, readers, repower, rules, run, sources, synthetic, texts as T, value, world as W

L, E, ROWS, PART = np.log1p, np.expm1, [], [""]


def check(what, expected, found, tol=1e-9):
    words = lambda v: isinstance(v, (str, bool)) or (isinstance(v, list) and isinstance(v[0], (str, bool)))
    ok = expected == found if words(expected) else bool(np.all(np.abs(np.asarray(expected, float) - np.asarray(found, float)) <= tol))
    show = lambda v: str(v) if words(v) else ", ".join(f"{x:.6g}" for x in np.atleast_1d(np.asarray(v, float))); n = 1 + sum(r[0] == PART[0] for r in ROWS)
    ROWS.append((PART[0], n, what.strip(), show(expected), show(found), "ok" if ok else "WRONG"))
    print(f"{n:3} {'ok   ' if ok else 'WRONG'} {what}: expected {show(expected)}, found {show(found)}")


def sample(n=640, seed=11):
    """reports of the invented world in four cells, with states and months"""
    D = W.draw(n, seed); r = np.random.default_rng(seed)
    return dict(y=D["y"], w=np.ones(n), cells=[np.arange(n) % 4 == i for i in range(4)], z={k: D[k] for k in "NCU"}, f={}, block=r.integers(0, 120, n), place=np.arange(n))


def answers(F, f, f0):
    """the same answers for all three models; f, f0: dict number -> answer in log units"""
    F = dict(F, f={})
    for m in M.MODELS:
        for k in "NCU":
            F["f"][m, k + "a"] = F["f"][m, k + "b"] = f[k]; F["f"][m, k + "0"] = f0[k]
    return F


def numbers():
    check("curve N, eight check values, mm", list(amounts.CHECK_WEEK.values()), [float(amounts.week(*k)) for k in amounts.CHECK_WEEK])
    check("curve C, six check values, mm", list(amounts.CHECK_USUAL.values()), [float(amounts.usual(k)) for k in amounts.CHECK_USUAL])
    check("curve U, seven check values, mm", list(amounts.CHECK_USED.values()), [float(amounts.used(k)) for k in amounts.CHECK_USED])
    check("N = 10, R = 0, w = 0.2: mean on the log scale, back in mm", 5.80948, E(0.8 * L(10.0)), 1e-5)
    check("N = 10, R = 0, w = 0.2: arithmetic mean in mm", 8.0, 0.8 * 10 + 0.2 * 0)
    check("the rule of V6a uses the log scale", 5.8, amounts.merge(10, 0, 0.2))


def measures():
    F = sample(); y, z = F["y"], F["z"]; g = lambda r, *k: [r[x + "|mean"] for x in k]
    r = M.field(answers(F, z, z)); J = r["J|N|mean"]
    check("model that copies the number: M, B, change of the loss, O + J", [0.0] * 4, np.round([*g(r, "M|N", "B|N", "Rz|N"), r["O|N|mean"] + J], 12).tolist())
    check("the same model: Q equals the difference of the needs, so Q means nothing before test 1 is passed", r["J|C|mean"] - J, r["Q|NC|mean"])
    same = {k: y for k in "NCU"}
    I = analyse.field_all(answers(F, same, {k: 1.2 * z[k] for k in "NCU"})); old = I["O|N|mean"][0] + I["B|N|mean"][0]
    check("perfect answers, bare numbers raised by a fifth: O, B, old measure E, loss", [0, .2, .2, -100], [I["O|N|mean"][0], I["B|N|mean"][0], old, I["Rz|N|mean"][0]])
    f0 = dict(N=1.2 * z["N"], C=z["C"], U=z["U"]); G = answers(F, same, f0); I = analyse.field_all(G)
    oldE = M.intervals(*M.leave_out(lambda w: {"E_N": M.A(z["N"], y - y + f0["N"] - z["N"], w, F["cells"]), "E_C": M.A(z["C"], 0 * y, w, F["cells"]), "Q": M.A(z["N"], f0["N"] - z["N"], w, F["cells"]) - 0.0}, F["w"], dict(block=F["block"], place=F["place"])), main="block")
    check("perfect answers, only the bare number of the week raised: old E(N), E(C), old Q, loss", [.2, 0, .2, -100], [oldE["E_N"][0], oldE["E_C"][0], oldE["Q"][0], I["Rz|N|mean"][0]])
    check("the same answers: old tests 1 and 2 are passed (lower limits above 0.10)", True, bool(oldE["E_N"][2] > .1 and oldE["Q"][2] > .1))
    check("the same answers: new test 1 is not passed", "not passed", M.sequence(I)[0][2])
    r = M.field(answers(F, {k: .54 * z[k] for k in "NCU"}, z))
    check("fixed share of 0.46: M beside N, C and U", [.46] * 3, g(r, "M|N", "M|C", "M|U")); check("fixed share: Q equals the difference of the needs", r["J|C|mean"] - r["J|N|mean"], r["Q|NC|mean"])
    d = .5; zz = np.maximum(z["N"], d); r = M.field(dict(answers(dict(F, z=dict(N=zz, C=zz, U=zz)), {k: zz - d for k in "NCU"}, {k: zz for k in "NCU"})))
    want = float(np.mean([d * zz[c].sum() / (zz[c] ** 2).sum() for c in F["cells"]])); check("shift by 0.5 log units: M = 0.5 sum z / sum z z", want, r["M|N|mean"]); check("shift by 0.5 log units in mm: 10 mm become", 11 * np.exp(-.5) - 1, E(L(10.0) - .5))
    rng = np.random.default_rng(2); f, h = {k: z[k] * rng.uniform(.2, 1.1, len(y)) for k in "NCU"}, {k: z[k] * rng.uniform(.8, 1.2, len(y)) for k in "NCU"}; r = M.field(answers(F, f, h))
    check("identities on random answers: M - J0 - O, J + B - J0, E - O - B", [0.0] * 3, np.round([r["M|N|mean"] - r["J0|N|mean"] - r["O|N|mean"], r["J|N|mean"] + r["B|N|mean"] - r["J0|N|mean"], (r["M|N|mean"] - r["J|N|mean"]) - r["O|N|mean"] - r["B|N|mean"]], 12).tolist())
    p = rng.permutation(len(y)); a, b = M.field(dict(answers(F, f, h), y=y)), M.field(dict(answers(F, f, h), y=y[p])); check("gauges shuffled between reports: M stays, J moves", [True, True], [abs(a["M|N|mean"] - b["M|N|mean"]) < 1e-12, abs(a["J|N|mean"] - b["J|N|mean"]) > 1e-4])
    zn = z["N"].copy(); zn[:80] = 0; yy = y.copy(); c = [np.ones(len(y), bool)]; v = M.A(zn, zn - yy, F["w"], c); yy[:80] += 3; check("numbers of 0 mm have no influence on A", v, M.A(zn, zn - yy, F["w"], c)); check("a cell in which every number is 0 mm has no value", True, bool(np.isnan(M.A(np.zeros(5), np.ones(5), np.ones(5), [np.ones(5, bool)]))))
    G = answers(F, f, h); lost = rng.random(len(y)) < .02; G["f"]["gemma", "Na"] = np.where(lost, np.nan, G["f"]["gemma", "Na"]); r = M.field(G); check(f"{int(lost.sum())} answers of one model missing: results exist and the identity holds for that model", [True, True], [bool(np.isfinite(list(r.values())).all()), abs(r["M|N|gemma"] - r["J0|N|gemma"] - r["O|N|gemma"]) < 1e-12]); check("the other models do not change", 0.0, r["O|N|llama"] - M.field(answers(F, f, h))["O|N|llama"])
    k = F["block"] == F["block"][0]; w0 = np.where(k, 0.0, 1.0); cut = lambda v: v[~k]; H = dict(y=cut(y), w=np.ones((~k).sum()), cells=[cut(c) for c in F["cells"]], z={q: cut(z[q]) for q in "NCU"}, f={q: cut(v) for q, v in answers(F, f, h)["f"].items()}); a, b = M.field(answers(F, f, h), w0), M.field(H); check("weight zero for a state and month equals removing its reports, all results", 0.0, max(abs(a[q] - b[q]) for q in a), 1e-10)
    x1, x2, yy = np.array([0.0]), np.array([2.0]), np.array([1.0]); check("mean of the losses and loss of the mean answer differ (answers 0 and 2, gauge 1)", [1.0, 0.0], [float(((x1 - yy) ** 2 + (x2 - yy) ** 2).item() / 2), float((((x1 + x2) / 2 - yy) ** 2).item())])
    check("mean of three models is the mean of their results", np.mean([a[f"O|N|{m}"] for m in M.MODELS]), a["O|N|mean"])


def labels():
    z = L(np.random.default_rng(3).uniform(2, 40, 160)); w = np.ones(160); one = [np.ones(160, bool)]
    for name, want in (("the same share after every drought", (0.0, 0.0)), ("right direction, wrong size", ((1 - .40) - (1 - .55), (1 - .75) - (1 - .55)))):
        fun = readers.READERS[name]; f = {k: fun(z, a[2], dict(drought=a[0] == "drought", rated=False, second=a[1])) for k, a in T.ARMS.items() if a[2] != "-"}
        check(f"same number, three labels, reader '{name}': I and I_U", want, (M.contrast(z, f, w, "label usual (I)"), M.contrast(z, f, w, "label used (I_U)")))
        f0 = {"N": 1.1 * z, "C": 0.7 * z, "U": z + .3}; m = {k: M.A(z, f0[T.ARMS[k][2]] - f[k], w, one) for k in f}
        check("   I from four values of M with f0 (which differs between labels) equals I from the answers alone", (m["K7"] - m["K6"]) - (m["K3"] - m["K1"]), M.contrast(z, f, w, "label usual (I)"), 1e-12)
        check("   and equals the mean of the differences inside each week", (z * ((f["K6"] - f["K7"]) - (f["K1"] - f["K3"]))).sum() / (z * z).sum(), M.contrast(z, f, w, "label usual (I)"), 1e-12)
    r = lambda lo, hi: ((lo + hi) / 2, .01, lo, hi); I = {k: r(.2, .4) for k in ("O|N|mean", "M|N|mean", "O|U|mean", "M|U|mean", "Q|NC|mean")}; W0 = {"time x drought, week|mean": r(-.05, .05)}; I.update({f"{q}|U|{m}": r(.2, .3) for q in "SG" for m in M.MODELS}); say = lambda lo, hi: {b: c for _, b, c in analyse.decisions(I, dict(W0, **{"text alone, closed minus open|mean": r(lo, hi)}))}["time explanation"].split(":")[0]
    check("the sentence about time changes little beside the number: the time explanation is small only if the sentence raised the answer to the text alone, otherwise it stays open", ["small", "open"], [say(.2, .6), say(-.1, .1)])


def put_aside():
    F = sample(); y, z = F["y"], F["z"]; own = {k: 0 * y + L(1.0) for k in "NCU"}; T0 = {(m, "T"): own["N"] for m in M.MODELS}
    G = answers(F, own, z); G["f"].update(T0); I = analyse.field_all(G)
    check("reader that forgets the number: all four tests are passed", ["passed"] * 4, [s for *_, s in M.sequence(I)]); check("   its answer is the answer to the text alone in every report", 100.0, I["S|U|mean"][0])
    G = answers(F, {k: .54 * z[k] for k in "NCU"}, z); G["f"].update(T0); I = analyse.field_all(G); check("the same share after every drought: the number is not put aside", True, I["S|U|mean"][3] < 50)
    check("G, the influence of the number: 0.54 for this reader, 1 for a reader that copies the number", [.54, 1], [I["G|U|mean"][0], M.field(dict(G, f={**answers(F, z, z)["f"], **T0}))["G|U|mean"]])
    g = np.random.default_rng(12); draw = lambda: L(g.choice([0., 1., 2., 5.], len(y))); G = answers(F, own, z); G["f"].update({(m, a): draw() for m in M.MODELS for a in ("Na", "Nb", "Ca", "Cb", "Ua", "Ub", "T", "T2")}); I = analyse.field_all(G); raw = M.field(dict(G, f={k: v for k, v in G["f"].items() if k[1] != "T2"}))["S|U|mean"]
    check("reader that forgets the number and answers at random: all four tests are passed", ["passed"] * 4, [s for *_, s in M.sequence(I)]); check("   S alone is 25%, because the reader rarely repeats itself; divided by the share of its repeated answers it is 100%", [25, 100], [raw, I["S|U|mean"][0]], 10)
    check("   the number counts as put aside", True, all(M.number_put_aside(I, m) for m in M.MODELS))
    G = answers(F, own, z); G["f"].update({(m, "T"): 0 * y for m in M.MODELS}); I = analyse.field_all(G); check("reader that answers 1 mm beside every number and 0 mm to the text alone: S and G are 0", [0.0, 0.0], [I["S|U|mean"][0], I["G|U|mean"][0]]); check("   and the number counts as put aside", True, M.number_put_aside(I, "gemma"))
    r = M.field(answers(F, {k: .54 * z[k] for k in "NCU"}, z)); check("no answers to the text alone: S and G do not exist and nothing else changes", [True, False, False], ["O|N|mean" in r, "S|N|mean" in r, "G|N|mean" in r])
    r = M.field(answers(F, {k: y for k in "NCU"}, z)); check("perfect answers: Q is zero with the weights of the plan, with equal weights and without the gauge", [0.0] * 3, [r["Q|NC|mean"], r["Qsame|NC|mean"], r["Qlog|NC|mean"]])


pick, judged = rules.pick, rules.judged


def choice():
    c = lambda f, t, z, f0, tol=.05: str(sources.classify(*(np.array([L(x)]) for x in (f, t, z, f0)), tol)[0]); v = [(0, 0, 10, 10), (10, 0, 10, 12), (12, 0, 10, 12), (0, 0, 0, 0), (4, 0, 10, 10), (20, 0, 10, 10), (np.nan, 0, 10, 10), (5, 5, 5.1, 9)]
    check("eight answers with known sources (answer, text alone, number, number alone)", ["text", "number", "number", "several", "between", "outside", "unknown", "several"], [c(*x) for x in v]); check("   number shown, own version of it, both", ["shown", "own", "both"], [str(sources.which_number(L(np.array([a])), L(np.array([10.0])), L(np.array([b])))[0]) for a, b in ((10, 12), (12, 12), (10, 10))])
    F = rules.world(); n = len(F["y"])
    for p in (.25, .38, .60):
        I, D, s, say = judged(pick(F, lambda z, u, o, p=p: u < p))
        if p == .38: check("reader that takes one source in every answer, the text in 38%: the four tests are passed all the same", ["passed"] * 4, [x for *_, x in s]); whole = D
        check(f"   text in {p:.0%} of the answers: nothing of M is left after answers that one source explains; one source is enough", [True, True], [abs(D["M left|narrow|U|mean"][0]) < .01, all(x == "one source is enough" for x in say.values())])
    check("the shares of the six classes add up to 100", 100.0, sum(whole[f"share {c}|narrow|U|gemma"][0] for c in sources.CLASSES)); G = pick(F, lambda z, u, o: u < .38); r = M.field(G); d = {k: v for k, v in sources.split(G, "gemma", "N", F["w"], .05).items()}
    check("   M, R0 and Rz beside N from the six classes", [r["M|N|gemma"], r["R0|N|gemma"], r["Rz|N|gemma"]], [sum(d[f"{x} from {c}"] for c in sources.CLASSES) for x in ("M", "R0", "Rz")], 1e-9)
    say = lambda *a, **k: judged(pick(F, *a, **k)); I, D, s, w = say(lambda z, u, o: (u < .38) == (o == "a")); check("choice that depends on the order of the blocks: one source is enough, and the class differs between the orders in every report that can be told", ["one source is enough", "True"], [w["plural"], str(D["class differs between the orders|narrow|U|mean"][0] > 50)])
    check("choice by the size of the number (text below 8 mm): one source is enough", "one source is enough", say(lambda z, u, o: z < L(8.0))[3]["plural"]); check("number never used, always the text: one source is enough", "one source is enough", say(lambda z, u, o: u < 2)[3]["plural"])
    for noise in (.10, .20, .40): w = say(lambda z, u, o: u < .38, noise=noise)[3]; check(f"choice with noise of {noise} on the log scale is never called repeated use", False, "compatible with repeated use" in w.values())
    w = say(lambda z, u, o: u < 0, other=lambda z: .54 * z); check("a fixed share after every report of drought: compatible with repeated use (a reader who believes that the instruments are too high gets the same)", "compatible with repeated use", w[3]["plural"]); check("one unit less on the log scale, 0.5: compatible with repeated use", "compatible with repeated use", say(lambda z, u, o: u < 0, other=lambda z: z - .5)[3]["plural"])
    G = pick(F, lambda z, u, o: u < 0, other=lambda z: .54 * z); low = {f"{k}|{m}": (.02, .02, -.02, .06) for k in ("drought, used", "drought, used, time fixed") for m in M.MODELS + ("mean",)}; check("   the same reader when the written texts do not agree, and when the rating said again changes nothing: cannot be told apart", ["cannot be told apart"] * 2, [judged(G, low)[3]["plural"], judged(dict(G, f={**G["f"], **{(m, "Ur"): F["z"]["U"] for m in M.MODELS}}))[3]["plural"]])
    G["f"].update({(m, "T2"): np.full(n, np.nan) for m in M.MODELS}); check("   without repeated questions: cannot be told apart", "cannot be told apart", judged(G)[3]["plural"])
    check("another constant beside every number (1 mm, text alone 0 mm): the answers are neither source, but the number has no influence, so not repeated use", "cannot be told apart", say(lambda z, u, o: u < 0, other=lambda z: 0 * z + L(1.0))[3]["plural"])
    G = pick(F, lambda z, u, o: u < 0); G["f"].update({(m, k + "0"): 1.2 * F["z"][k] for m in M.MODELS for k in "NCU"}); G["f"].update({(m, k + o): F["y"] for m in M.MODELS for k in "NCU" for o in "ab"}); check("right answers with a raised answer to the number alone: test 1 fails, so test 2 is not reached and not examined; as a description of old reports: no further lowering shown", ["not examined: not reached", "no further lowering shown"], [judged(G)[3]["plural"], sources.verdict(*judged(G)[:1], {}, judged(G)[1], M.ORDER, "mean")])
    dry = say(lambda z, u, o: u < 2)[3]; check("drought read as a week without rain, whatever the number says: one source is enough", "one source is enough", dry["plural"]); I, D, s, w = say(lambda z, u, o: u < .38); check("verdict when the test `again` is not in the protocol", "not examined: not active", sources.verdicts(I, {}, D, ("over", "loss"), M.sequence(I, ("over", "loss")))["plural"])
    both = D["lowered and too low at once|narrow|U|mean"][0]; check("O and M of the mean can come from few reports: per cent of answers that are lowered and too low at once is reported", True, 0 < both < 45)


def gates():
    """a verdict needs a passed test `again` and enough repeated questions, for every model and for the plural"""
    v = (.30, .01, .28, .32); who = [*M.MODELS, "mean"]; I = {f"{q}|U|{m}": v for q in ("O", "M", "G", "repeat of the rating") for m in who} | {f"S|U|{m}": (5., 1., 3., 7.) for m in who}; D = {f"{q} left|{t}|U|{m}": v for q in "OM" for t in ("wide", "narrow") for m in who}; W = {f"{k}|{m}": v for k in ("drought, used", "drought, used, time fixed") for m in who}; up = {f"{q}|N|mean": v for q in "OM"}; no = {f"{q}|N|mean": (0., .01, -.02, .02) for q in "OM"}
    def says(I, active=M.ORDER, n=200): r = sources.verdicts(I, W, D, active, M.sequence(I, active, {"cell": n}, {"cell": 160})); return [r[m] for m in (*M.MODELS, "plural")]
    check("numbers of test 2 all fulfilled, test 1 not passed: not examined, not reached; every model and the plural", ["not examined: not reached"] * 4, says(I | no)); check("the same with a cell below its minimum", ["not examined: not possible, a cell is too small"] * 4, says(I | up, n=1)); check("the same with test 2 not in the protocol", ["not examined: not active"] * 4, says(I | up, ("over", "loss")))
    check("test 2 carried out and not passed: other words, also for a model whose own numbers are high", [sources.NOT] * 4, says(I | up | {"O|U|mean": (.1, .1, -.1, .3)})); check("test 2 passed and everything else fulfilled: the strongest words", ["compatible with repeated use"] * 4, says(I | up))
    a, b = np.full(50, 2.), np.zeros(50)
    def tol(near, other=50, k="U"): x = np.r_[np.full(near, 2.), np.zeros(50 - near)]; h = np.r_[a[:other], np.full(50 - other, np.nan)]; return sources.tolerance(dict(f={("gemma", "T"): b, ("gemma", "T2"): b, ("gemma", "U0"): a, ("gemma", "U02"): h, ("gemma", k + "0"): a, ("gemma", k + "a"): a, **({("gemma", k + "a2"): x} if k != "C" else {})}, z={k: a}), "gemma", k)
    check("wide tolerance: 1 and 29 pairs near the same source out of 50 are too few, 30 are enough", ["nan", "nan", "0.1"], [str(tol(n)) for n in (1, 29, 30)]); check("29 pairs of the number alone are too few; beside C there is never a wide tolerance; beside N the repeats of U0 stand in", ["nan", "nan", "0.1"], [str(tol(50, 29)), str(tol(50, k="C")), str(tol(50, k="N"))])


def attempts():
    """every answer of the service is counted, also the first of two; nothing leaves this computer"""
    o = dict(state="Ohio", date="2024-06-01", text="Dry pastures.", N=7.4, C=11.2, U=4.5); Q = plan.questions([dict(o, part="main" if i < 10 else "dry", guard=i < 10, repeat=i < 4, id=f"r{i}", trial=True) for i in range(12)], [dict(id=f"w{i}", state="Ohio", date="2024-06-02", set=1 + i, N=8., second=1 + i, order="a", trial=True) for i in range(4)]); n = [0]
    def service(cut=(), bad=(), mark=lambda i: "v1", name=None):
        def post(b):
            i = n[0]; n[0] += 1; a = "" if i in cut else "I cannot say." if i in bad else "Report: 7.0 mm\nRain: 1.0 mm\nWeight: 0.2"
            return dict(model=name or b["model"], system_fingerprint=mark(i), choices=[dict(message=dict(content=a), finish_reason="length" if i in cut else "stop")], usage=dict(prompt_tokens=200, completion_tokens=25))
        return post
    rows = lambda f: [json.loads(l) for l in f.open(encoding="utf8")] if f.exists() else []
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); go = lambda f, post, **k: (n.__setitem__(0, 0), run.run(Q, "gemma", d / f / "a.jsonl", k.pop("limit", 1.0), post=post, threads=k.pop("threads", 1), wait=0, **k))[1]; log = lambda f: rows(d / f / "a-attempts.jsonl")
        check("the plan has 266 questions of the trial", 266.0, float(len(Q)))
        s = go("cut", service(cut=range(0, 40, 2))); check("20 first answers cut, each asked again with success: stopped at the 200th answer of the service, one conversation at a time", ["True", 200.0, 20.0, 0.0], [str("were cut" in s["stopped"]), float(n[0]), float(sum(r["end"] == "length" for r in log("cut"))), float(sum(r["end"] == "length" for r in rows(d / "cut" / "a.jsonl")))])
        s2 = go("cut", service(), again=True); check("   started again with continue: the counters are read back, so it stops at once after one more answer", ["True", 1.0], [str("were cut" in s2["stopped"]), float(n[0])])
        s = go("few", service(cut=(5, 9))); check("two cut answers of 268 are under 1%: all 266 questions finished, 268 attempts, no question twice in the answers", ["", 268.0, 266.0, 266.0, 2.0], [s["stopped"], float(len(log("few"))), float(len(rows(d / "few" / "a.jsonl"))), float(len({(r["id"], r["arm"], r["rep"]) for r in rows(d / "few" / "a.jsonl")})), float(s["cut"])])
        s = go("mark", service(bad=(3,), mark=lambda i: "v2" if i == 3 else "v1")); check("another mark of the version in an answer without a value: stopped before it is asked again", ["True", 4.0], [str("mark of the version" in s["stopped"]), float(n[0])])
        def lost(b): raise ConnectionResetError
        s = go("half", service(bad=(0,)), limit=run.most(Q[0], "gemma") * 1.3); a1 = [r["attempt"] for r in log("half")]; s = go("half", service(), again=True); check("stopped by the limit between the two attempts at a question: the new start makes the second attempt, not the first again", [1.0, 2.0], [float(a1[0]), float(rows(d / "half" / "a.jsonl")[0]["attempt"])] if len(a1) == 1 else a1)
        s = go("lost", lost); L_ = log("lost"); check("lost connections: four lines in the file of attempts with their cost, no answer counted", [4.0, 0.0, 4 * run.most(Q[0], "gemma")], [float(len(L_)), float(s["service_answers"]), sum(r["usd"] for r in L_)], 1e-7)
        for f in ("cut", "few", "mark", "lost"): check(f"cost of the attempts equals the ledger: {f}", run.spent(d / f), sum(r["usd"] for r in log(f)), 1e-7)
        s = go("eight", service(cut=range(0, 40, 2)), threads=8); check("eight conversations at once: stopped by cut answers too, at most seven more answers", True, "were cut" in s["stopped"] and 200 <= n[0] <= 207)
        (d / "few" / "a-attempts.jsonl").unlink()
        try: go("few", service()); s = "asked"
        except run.Stop: s = "refused"
        check("answers without their attempts: refused", "refused", s)


def values():
    n = 40; x = np.linspace(5, 20, n); z = L(np.stack([np.round(x * k, 1) for k in (.5, 1, 2)], 1)); g = np.random.default_rng(3); make = lambda fun: dict(z=z, w=np.ones(n), t={"gemma": np.zeros(n)}, f0={"gemma": z}, f={"gemma": np.stack([fun(z), fun(z)], 2)}); r = lambda fun: sources.probe(make(fun))
    a = r(lambda z: .54 * z); check("three values of one number, fixed share: slope 0.54, between and rising in every week", [.54, 100], [a["slope beside the text|gemma"], a["weeks: between at every value and rising, %|gemma"]]); check("   the text alone everywhere: slope 0, always the text", [0, 100], [r(lambda z: 0 * z)["slope beside the text|gemma"], r(lambda z: 0 * z)["weeks: always the text, %|gemma"]])
    a = r(lambda z: np.where(z < L(12.0), 0, z)); check("   the text below 12 mm and the number above: jumps, never between; its mean slope is above that of the number, so the slope alone would mislead", [True, 0.0, True], [a["weeks: jumps between the ends, %|gemma"] > 50, a["answers: between, %|gemma"], a["slope beside the text|gemma"] > 1])
    W_ = plan.mark_values([dict(set=i % 8 + 1, N=5 + i % 15) for i in range(160)]); check("40 weeks are marked, five of every set, 5 to 20 mm", [40, 5, 5], [sum(v.get("values", False) for v in W_), *[f([sum(v.get("values", False) for v in W_ if v["set"] == s) for s in range(1, 9)]) for f in (min, max)]])


def protocol():
    good = {k: (0, 0, v, 1) for k, v in {"O|N|mean": .2, "M|N|mean": .3, "O|U|mean": .2, "M|U|mean": .3, "Q|NC|mean": .4, "Rz|N|mean": 5, "R0|N|mean": 5}.items()}; st = lambda I, *a: [s for *_, s in M.sequence(I, *a)]; bad = dict(good, **{"O|U|mean": (0, 0, .05, 1)})
    check("tests over, adjust, loss: the inactive one is not judged and does not stop the others", ["passed", "not active", "passed", "passed"], st(bad, ("over", "adjust", "loss"))); check("tests over, again, loss: `again` fails and `loss` is not reached", ["passed", "not passed", "not active", "not reached"], st(bad, ("over", "again", "loss"))); check("tests over, loss", ["passed", "not active", "not active", "passed"], st(good, ("over", "loss")))
    check("identifiers do not depend on the place in the sequence", ["over", "again", "adjust", "loss"], [i for i, *_ in M.sequence(good, ("loss", "over"))]); check("no active test: nothing is judged", ["not active"] * 4, st(good, ())); need = dict(a=160, b=96); check("a cell below its minimum: nothing is tested", ["not possible, a cell is too small"] * 4, st(good, M.ORDER, dict(a=300, b=95), need)); check("   exactly at the minimum the tests go on", ["passed"] * 4, st(good, M.ORDER, dict(a=160, b=96), need)); check("a result that is missing is not a passed test", "not passed", st({k: v for k, v in good.items() if k != "O|N|mean"})[0])
    d = [("over", "", "stays"), ("again", "", "leaves the protocol"), ("adjust", "", "stays"), ("loss", "", "stays")]; check("tests after the first stage when `again` leaves", ["over", "adjust", "loss"], list(analyse.active_after(d))); check("   when the main thesis falls there is no test left", True, analyse.active_after([("over", "", "falls: no new sample under this thesis")] + d[1:]) == ())
    F = sample(); I = repower.inputs(answers(F, {k: .54 * F["z"][k] for k in "NCU"}, F["z"])); mu, C = repower.new_sample(I, power.PLANS["chosen, 784"]); C2 = C.copy(); C2[1, 1] = -8.3e-23; a, b = repower.simulate(repower.weaker(mu), C)[0]["over"], repower.simulate(repower.weaker(mu), C2)[0]["over"]; check("a variance of -8e-23, zero in theory, does not change the chance of the main test", a, b, .002)
    def refused(f):
        try: f()
        except (ValueError, run.Stop): return True
        return False
    bad_ = [np.diag([v, 1.0]) for v in (-.01, -1e-9, np.nan, np.inf)]; check("a variance clearly below zero, not a number or infinite is refused", [True] * 4, [refused(lambda c=c: power.checked_sd(c)) for c in bad_]); check("an expected result that is not a number is refused", True, refused(lambda: repower.simulate(np.full(7, np.nan), C)))
    t, s = repower.simulate(mu, C, ("over", "loss")); check("chances only for the active tests; without the main test no plan is advised", [True, True], [list(t) == list(s) == ["over", "loss"], repower.advice(I, ())[1] == "no test of the models: spare study"])


def beside():
    F = sample(); y, z = F["y"], F["z"]; F["names"] = ["CMOR none", "CMOR other", "CoCoRaHS none", "CoCoRaHS other"]; F["severe"] = np.random.default_rng(5).random(len(y)) < .5; other = F["cells"][1] | F["cells"][3]
    share = np.where(other, .44, .54); G = answers(F, {k: share * z[k] for k in "NCU"}, z)
    for m in M.MODELS: G["f"][m, "Na"], G["f"][m, "Nb"] = (share - .05) * z["N"], (share + .05) * z["N"]; G["f"][m, "Uk"], G["f"][m, "Ur"] = .95 * z["U"], .75 * z["U"]
    r, f = M.secondary(G), M.field(G)
    check("mean of the four cells is the main result: O, M, J", [f[f"{q}|N|mean"] for q in "OMJ"], [np.mean([r[f"{q}|N|mean|{c}"] for c in F["names"]]) for q in "OMJ"])
    check("reader that takes 0.10 more when rain is mentioned: M, rain at another time minus none", .10, r["M|N|mean|rain at another time minus none"]); check("the same share in severe and moderate drought: M, difference", 0.0, r["M|N|mean|severe minus moderate drought"])
    check("number first takes 0.10 less than report first", -.10, r["M, number first minus report first|N|mean"]); check("beside U, number first: a neutral repetition takes 0.05, the rating said again 0.20, the text the rest; the three add up to M of this order", [.05, .20, f["M|U|mean"] - .25, f["M|U|mean"]], [*[f[f"{q}|U|mean"] for q in ("neutral repetition", "repeat of the rating", "details of the text")], sum(f[f"{q}|U|mean"] for q in ("neutral repetition", "repeat of the rating", "details of the text"))])
    R = analyse.rules(G, ()); check("whole answer of the model as a rule equals the loss in test 4", f["Rz|N|mean"], R["whole answer of the model|log"])
    H = answers(F, {k: .54 * z[k] for k in "NCU"}, z); [H["f"].update({("gptoss", k + o): .84 * z[k] for o in "ab"}) for k in "NCU"]; r = M.secondary(H); check("one model takes 0.16 and the other two 0.46: M and O, that model minus the mean of the other two, beside N, C and U", [-.30] * 6, [r[f"{q}|{k}|gptoss minus the mean of the other two"] for q in "MO" for k in "NCU"])
    code = "report used once by the code (U), no model"; same = analyse.rules(dict(H, f={(m, k): z["U"] for m in M.MODELS for k in ("Na", "Nb")}), ()); check("the rule in code against models that answer exactly U: no difference, log and mm", [0.0, 0.0], [same[f"{code}, minus whole answer of the model|{u}"] for u in ("log", "mm")]); check("the difference equals the two changes subtracted when every report has both", [R[f"{code}|{u}"] - R[f"whole answer of the model|{u}"] for u in ("log", "mm")], [R[f"{code}, minus whole answer of the model|{u}"] for u in ("log", "mm")])
    y4, n4 = L(np.array([3., 6, 12, 0])), L(np.array([6., 6, 4, 0])); H = dict(y=y4, w=np.ones(4), cells=[np.ones(4, bool)], z=dict(N=n4), f={(m, k): y4 for m in M.MODELS for k in ("Na", "Nb")}); check("decision at 5 mm: gauges 3, 6, 12, 0 and numbers 6, 6, 4, 0, answers right: wrong decisions of 100, rule minus number", -50.0, analyse.rules(H, ())["whole answer of the model|5 mm"])
    one = lambda a: {(m, "Na"): z["N"] for m in M.MODELS} | {(m, g): v for g, v in a.items() for m in M.MODELS}; low = (z["N"] + y) / 2; check("choice of the safeguard: clearly smallest error wins; nearly equal ones: the first in the order", ["V9", "V7"], [analyse.choose([dict(F, f=one(dict(V7=z["N"], V8=z["N"], V9=low)))], ("V7", "V8", "V9"))[1], analyse.choose([dict(F, f=one(dict(V7=low, V8=z["N"], V9=low + .001 * (y - low))))], ("V7", "V8", "V9"))[1]])


def worth():
    def group(D, n): return dict(y=D["y"], w=np.ones(n), cells=[np.arange(n) % 2 == i for i in range(2)], z=dict(N=D["N"], C=D["C"]), block=np.array([f"b{i % 60:02}" for i in range(n)]), place=np.arange(n) % 80)
    n, r = 4000, np.random.default_rng(8); D, O = W.draw(n, 21), W.draw(15000, 22, report=False); R = dict(N=O["N"], C=O["C"], mm=O["y"]); F = group(D, n)
    few = 2000; G = W.draw(few, 24); at = lambda y: value.strength(dict(group(G, few), y=y), R, point=True)                    # the gauge is replaced by its known mean, so only the error of the method and of 15 000 random weeks is left
    a, c = at(W.WEEK.after(G["N"], W.LAM))["strength beside N"], at(W.USUAL.after(G["C"], W.LAM_C))["strength beside C"]; check(f"strength of the reports is found again: {W.LAM} beside N, {W.LAM_C} beside C", [W.LAM, W.LAM_C], [a, c], .03); check("redundancy, 1 - N/C", 1 - W.LAM / W.LAM_C, 1 - a / c, .03)
    s = value.strength(group(W.draw(n, 23, report=False), n), R, point=True); check("weeks chosen without looking at the rain: strength zero", [0.0, 0.0], [s["strength beside N"], s["strength beside C"]], .05)
    Q = dict(R, block=np.array([f"b{i % 60:02}" for i in range(15000)])); o = value.ordinary(F, Q); check("J of weeks without a report beside a well calibrated number", 0.0, o["J beside N, weeks without a report"][0], .02)
    small = 600; H = group(W.draw(small, 25), small); H["z"]["U"] = W.WEEK.after(H["z"]["N"], W.LAM); s = value.once(H); same = analyse.real(dict(H, f={(m, k): H["z"]["N"] for m in M.MODELS for k in ("Na", "Nb")}), lambda w: analyse.rules(dict(H, f={(m, k): H["z"]["N"] for m in M.MODELS for k in ("Na", "Nb")}), (), w)); name = "report used once by the code (U), no model"
    check("spare study: the change of the error and its upper limit are those of the comparison of rules, log scale and mm", [*same[name + "|log"][::3], *same[name + "|mm"][::3]], [*s[value.CHANGE][::3], *s["rule in code against the number, change of the mean error in mm, %"][::3]]); lost = dict(H, z=dict(H["z"], U=H["z"]["N"])); check("a rule that changes nothing: change 0 and the test is not passed", [0.0, 0.0], value.once(lost)[value.CHANGE][::3])
    words = np.array(["Severely Dry", "Moderately Dry"]); text = ["none"] * n; blind, knows = words[r.integers(0, 2, n)], words[(D["y"] > .7).astype(int)]; a, k = (value.levels(dict(F, rating=list(v), kind=text), Q, "N") for v in (blind, knows)); base = a["beside N, squared error: fact of the report"][0]; name = "beside N, rating of the author minus fact of the report"
    check("a rating given at random changes the squared error by less than 1%, a rating that knows the rain lowers it by more than a tenth", [True, True], [abs(a[name][0]) < .01 * base, k[name][3] < -.1 * base])
    told_ = ["dry" if v < .05 else "none" for v in D["y"]]; H = dict(F, rating=["Severely Dry"] * n, kind=told_); p = value.paired(H, Q); e_ = {k: value.levels(H, Q, k)[f"beside {k}, what the text says minus rating of the author"][0] for k in "CN"}; q = "text added, squared error: beside C minus beside N"
    check("text beside C and N: the paired contrast is the difference of the two changes, and a text that tells dry weeks helps more beside the usual week", [e_["C"] - e_["N"], 1.0], [p[q][0], float(p[q][3] < 0)])


def stimuli():
    o = dict(state="Nebraska", date="2025-08-09", rating="Severely Dry", text="The grass is brown.", N=7.4, C=12.6, U=4.6)
    blocks = lambda q: sorted(q.split("\n\n")); check("orders a and b contain the same blocks", True, all(blocks(plan.ask(o, k + "a")[1]) == blocks(plan.ask(o, k + "b")[1]) for k in "NCU"))
    Q = plan.questions([dict(o, id="m1", part="main", guard=True, repeat=True), dict(o, id="r1", part="norm")], [dict(id="w1", state="Ohio", date="2024-06-01", N=11.3, set=3, second=2, order="b")], "old"); check("number of questions for one main report, one other report and one week", 12 + 5 + 4 + 4 + 18, len(Q))
    check("the number in every question is the number in the table", True, all((f"{o[k[0]]:.1f} mm" in q["q"]) for q in Q for k in [q["arm"]] if q["id"] == "m1" and k[0] in "NCU")); bad = ("CoCoRaHS", "CMOR", "farmer", "gauge"); check("no name of a system, no occupation, no gauge in any question", 0, sum(b.lower() in (q["q"] + q["sys"]).lower() for q in Q for b in bad)); check("the rating stands only in the number U and in its repetition", sorted({"U0", "Ua", "Ub", "Uk", "Ur", "K13", "K14", "K15", "K19"}), sorted({q["arm"] for q in Q if "severely dry" in q["q"].lower()}))
    u = {k: plan.ask(o, k)[1].split("\n\n") for k in ("U0", "Uk", "Ur", "Ub")}; check("beside U the four questions differ in one block only: place, number and question are the same", True, all(b[:2] == u["U0"][:2] and b[-1] == u["U0"][-1] for b in u.values()) and [len(b) for b in u.values()] == [3, 4, 4, 4])
    s = lambda t: t.rstrip(".").lower(); check("the repetition says what the number says it contains, word for word; the neutral one leaves out only the degree", [True, True], [s(T.REPEAT["Ur"]) in u["U0"][1], T.REPEAT["Uk"].rstrip(".") + T.USED + "." == T.REPEAT["Ur"]])
    check("no safeguard denies what a report may say: V9 speaks about reports without a statement on the week", True, T.GUARD["V9"].count("If the report does not say whether it rained") == 1)
    w = [T.written(1, 1, k) for k in T.ARMS]; w = dict(zip(T.ARMS, w)); one = lambda *k: len({w[x] for x in k}) == 1; check("the same words in K3, K7, K14, K16; in K1, K6, K13; in K9, K15, K17; in K19, K20", True, one("K3", "K7", "K14", "K16") and one("K1", "K6", "K13") and one("K9", "K15", "K17") and one("K19", "K20")); check("topic and control sentences differ in one or two words", True, all(len(set(a.split()) ^ set(b.split())) <= 4 for a, b in zip(T.SECOND["topic"], T.SECOND["control"])))
    check("answers in 19 forms are read as they should", 0, sum((parse.weight(a) if l == "Weight" else parse.amount(a, l)) != v for a, l, v in parse.CASES)); check("rule for the classes on 17 invented sentences (grain, drain, terrain, errors of time, mixed)", 0, sum(classes.kind(t, "2024-08-20") != k for t, k in classes.CASES))
    for s in ("old", "new"): check(f"questions counted and questions built, stage {s}", sum(r[3] for r in plan.count(s)), len(plan.example(s)))


def chances():
    check("power, check table in per cent", [99.96, 94.34, 70.82, 15.11, 2.50], [100 * power.chance(e, .1, .032) for e in (.271, .1 + .171 * 2 / 3, .271 * 2 / 3, .13, .1)], .01); check("no effect at all is not 2.5% but practically never", 0.0, power.chance(0, .1, .032), 1e-6)
    mu, S = power.results("share", power.PLANS["chosen, 784"]); p, t, c = power.simulate(mu, S); check("simulated and calculated chance of the first part agree", power.chance(mu[0], .1, np.sqrt(S[0, 0])), p[0], .005); check("chances in the fixed order never rise", True, bool(np.all(np.diff(c) <= 0)))
    e, se = power.spare(power.PLANS["chosen, 784"]); check("spare study: four times the reports, half the error; no effect: the chance is that of a false alarm", [se / 2, .025], [power.spare([4 * x for x in power.PLANS["chosen, 784"]])[1], power.chance(0, 0, se)])
    I = {k: (0, 0, v, 1) for k, v in {"O|N|mean": .2, "M|N|mean": .3, "O|U|mean": .05, "M|U|mean": .3, "Q|NC|mean": .4, "Rz|N|mean": 5, "R0|N|mean": 5}.items()}; check("the first test that is not passed ends the sequence", ["passed", "not passed", "not reached", "not reached"], [s for *_, s in M.sequence(I)])

    F = sample(); strong, right = repower.inputs(answers(F, {k: .54 * F["z"][k] for k in "NCU"}, F["z"])), repower.inputs(answers(F, {k: F["y"] for k in "NCU"}, F["z"])); full = analyse.field_all(answers(F, {k: .54 * F["z"][k] for k in "NCU"}, F["z"])); mu, C = repower.new_sample(strong, strong[2], missing=0); big = repower.new_sample(strong, 4 * strong[2], missing=0)[1]
    check("chances after the stage with old reports: the seven values and the error of O(N) are those of the analysis; four times the reports, half the error", [full[k][0] for k in ("O|N|mean", "M|N|mean", "O|U|mean", "M|U|mean", "Q|NC|mean", "Rz|N|mean", "R0|N|mean")] + [full["O|N|mean"][1], .5], [*mu, np.sqrt(C[0, 0]), np.sqrt(big[0, 0] / C[0, 0])])
    check("   strong overshoot: 784 reports are enough; answers right beside every number: measurement only", ["plan of 784 reports", "measurement only, no tests"], [repower.advice(strong)[1], repower.advice(right)[1]])
    r = np.random.default_rng(9); st = np.arange(4000) % 8; gap = np.array([.3, .5] * 4)[st]; z = np.full(4000, 2.0); B = dict(z=z, w=np.ones(4000), set=st, f={("gemma", "K1"): z, ("gemma", "K3"): z * (1 - gap) + 2 * r.normal(0, .3, 4000)}); b, i, e = repower.sets(B, "drought")
    check("texts written for the study: known spread between the sets (0.107) and inside them (0.30) is found again", [np.std([.3, .5] * 4, ddof=1), .30], [b, i], .015)


class Fake(BaseHTTPRequestHandler):
    """answers like an invented reader; settings are changed by the tests"""
    reader, broken, name, calls = "the same share after every drought", 0.0, None, 0
    def do_POST(s):
        b = json.dumps(fake(json.loads(s.rfile.read(int(s.headers["Content-Length"]))))).encode(); s.send_response(200); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
    def log_message(*a): pass


def fake(q):
    """the answer of the invented reader to one call, without any network"""
    Fake.calls += 1; text = q["messages"][1]["content"]; a = "I cannot say." if zlib.crc32(text.encode()) % 1000 < 1000 * Fake.broken else readers.reply(text, Fake.reader)
    return dict(model=Fake.name or q["model"], choices=[dict(message=dict(content=a), finish_reason="stop")], usage=dict(prompt_tokens=200, completion_tokens=7))


def ask(*a, **k): return run.run(*a, post=fake, **k)


def server(fun):
    """starts the small server and a temporary directory for one part of the checks"""
    def part():
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start(); os.environ.update(API_URL=f"http://127.0.0.1:{srv.server_port}/v1/chat/completions", API_KEY="test")
        with tempfile.TemporaryDirectory() as d:
            fun(Path(d))
        srv.shutdown()
    part.__name__ = fun.__name__
    return part


@server
def whole(d):
        items, weeks, mm, Q = synthetic.make(d)
        t = run.run(Q, "gemma", d / "answers-gemma.jsonl", 1.0, trial=True); check("technical trial asks only the marked questions", sum(q["trial"] for q in Q), t["asked"])
        for m in M.MODELS: r = ask(Q, m, d / f"answers-{m}.jsonl", 5.0)
        n = sum(1 for m in M.MODELS for _ in (d / f"answers-{m}.jsonl").open()); check("every question has one saved answer for each of three models", 3 * len(Q), n); c = Fake.calls; ask(Q, "llama", d / "answers-llama.jsonl", 5.0); check("a second start asks nothing again", 0, Fake.calls - c)
        R_ = analyse.main(d, d / "results.csv"); I, Wr, rows, tests = R_["I"], R_["W"], R_["rows"], M.sequence(R_["I"]); check("on old reports no test is judged", True, R_["tests"] is None and R_["say"] is None); D = [o for o in items if o["part"] == "main"]; z = {k: L(np.array([o[k] for o in D])) for k in "NCU"}; y = L(np.array([mm[o["id"]] for o in D])); r1 = lambda v: L(np.round(E(v), 1)); cell = np.array([o["cell"] for o in D]); F = dict(y=y, w=np.ones(len(y)), cells=[cell == c for c in sorted(set(cell))], z=z); direct = M.field(answers(F, {k: r1(.54 * z[k]) for k in "NCU"}, z))
        check("whole path (questions, server, reading, analysis) gives the same results as a direct calculation", 0.0, max(abs(direct[k] - I[k][0]) for k in direct), 1e-9); check("the same share after every drought: tests 1-3 passed in a sample of 120 invented reports", ["passed"] * 3, [s for *_, s in tests[:3]]); check("the label changes nothing for this reader (rounding to 0.1 mm)", 0.0, Wr["label usual (I)|mean"][0], .01)
        chk = {k: v for a, k, v, *_ in rows if a == "checks"}; check("repeated questions give the same answers", 100.0, chk["same answer twice, %|gemma"]); got = {a for a, *_ in rows}; check("announced comparisons that are missing in the results", 0, len({"real reports", "real reports, beside the tests", "sources of the answers", "three values of one number", "other groups", "rules against the number", "rules against the number, says that no rain fell", "written texts", "choice of the safeguard, mean of all cells", "checks"} - got))
        a2 = {k: dict(v) for k, v in analyse.load(d)[3].items()}; a2["gemma", "m000", "Na", 1]["mm"] = 900.0; a3 = {k: dict(v) for k, v in a2.items()}; a3["gemma", "m000", "Na", 1]["ok"] = False; same = lambda x, y: max(abs(x[k][0] - y[k][0]) for k in y); res = lambda a, **k: analyse.field_all(analyse.field_data(items, mm, a, **k))
        check("an answer of 900 mm is counted, and the second set of results is the one without it", [1, 0.0], [analyse.gaps(items, a2)[1]["gemma"], same(res(a2, cap=analyse.HIGH), res(a3))])
        lost = [o["id"] for o in D[:6]]; a4 = {k: dict(v, ok=v["ok"] and not (k[0] == "llama" and k[1] in lost and k[2] == "Nb")) for k, v in a2.items()}; a5 = {k: dict(v, mm=next(o["N"] for o in D if o["id"] == k[1])) if k[0] == "llama" and k[1] in lost and k[2] == "Nb" else v for k, v in a2.items()}
        check("6 of 120 answers missing in one arm: 5%, and the second set of results has the number in their place", [5.0, 0.0], [analyse.gaps(items, a4)[0]["llama"], same(res(a4, fill=True), res(a5))])
        a6 = {k: v for k, v in a2.items() if k[0] != "gptoss"}; two, wr = res(a6), analyse.written_all(analyse.written_data(weeks, a6)); check("one model withdrawn: the mean is the mean of the two others, in real reports and in written texts", [0.0, 0.0], [two["O|N|mean"][0] - (two["O|N|gemma"][0] + two["O|N|llama"][0]) / 2, wr["drought|mean"][0] - (wr["drought|gemma"][0] + wr["drought|llama"][0]) / 2])
        V = value.main(d); check("worth of the reports beside each number: all results have a value and an interval", True, bool(np.isfinite([v[2:] for v in V]).all()))
        for m in M.MODELS: (d / f"answers-{m}.jsonl").unlink()
        V0 = value.main(d); free = lambda R: [v[2:] for v in R if not v[0].startswith("text beside") and "what the text says" not in v[1]]; check("spare study without one answer of a model: the program runs, and all results that need no model stay the same", [True, True], [bool(np.isfinite([v[2:] for v in V0]).all()), bool(np.allclose(free(V), free(V0)))])


@server
def stops(d):
        items, weeks, mm, Q = synthetic.make(d)
        def expect(what, text, **k):
            old = dict(broken=Fake.broken, name=Fake.name); [setattr(Fake, a, b) for a, b in k.items() if a in old]; f = d / what.replace(" ", "")[:12] / "a.jsonl"
            try: s = ask(Q, "gemma", f, k.get("limit", 5.0), threads=4)["stopped"]
            finally: [setattr(Fake, a, b) for a, b in old.items()]
            check(what, True, text in s)
        expect("limit of cost stops the program", "limit of cost", limit=.005); expect("more than 2% of missing values stops the program", "more than 2%", broken=.10)
        f = d / "used up"; f.mkdir(); (f / "costs.jsonl").write_text('{"usd": 0.1}\n'); c = Fake.calls
        try: ask(Q, "gemma", f / "a.jsonl", .10); s = "asked"
        except run.Stop: s = "refused"
        check("a limit that is already used up: refused, no question sent", ["refused", "0"], [s, str(Fake.calls - c)])
        f = d / "tight"; top = max(run.most(q, "gptoss") for q in Q); ask(Q, "gptoss", f / "a.jsonl", 20 * top, threads=8); check("eight questions at once: the cost booked never passes the limit", True, 0 < run.spent(f) <= 20 * top); c = Fake.calls
        try: ask(Q, "gptoss", f / "a.jsonl", 5.0); s = "asked"
        except run.Stop: s = "refused"
        check("after the program stopped itself a higher limit is not enough, the word continue is needed", ["refused", "0"], [s, str(Fake.calls - c)]); check("   with it the program goes on", True, ask(Q, "gptoss", f / "a.jsonl", 5.0, again=True)["stopped"] == "")
        f = d / "two at once"; f.mkdir(); (f / "running.json").write_text("{}"); c = Fake.calls
        try: ask(Q, "gemma", f / "a.jsonl", 5.0); s = "asked"
        except run.Stop: s = "refused"
        check("a second program in the same folder is refused, nothing sent; after a finished one the mark is gone", ["refused", "0", "False"], [s, str(Fake.calls - c), str((d / "tight" / "running.json").exists())])
        def broken(body): raise ConnectionResetError("lost")
        f = d / "lost"; s = run.run(Q[:1], "gemma", f / "a.jsonl", 1.0, post=broken, wait=0); check("a lost connection: four attempts, each booked at its largest cost, then the program stops", [4 * run.most(Q[0], "gemma"), 1.0], [run.spent(f), float("connection failed" in s["stopped"])], 1e-7)
        f = d / "other name"; Fake.name = "somebody/else"; s = ask(Q, "gemma", f / "a.jsonl", 5.0)["stopped"]; Fake.name = None; check("the wrong name of a model from the first answer on stops the program", True, "another model name" in s)
        f = d / "again"; f.mkdir(); T1 = plan.once_more(Q, 12); base = [q for q in Q if q["arm"] == "T"]; ask(base, "gemma", f / "old.jsonl", 5.0); ask(T1, "gemma", f / "new.jsonl", 5.0); check("questions of the first stage asked once more: the same wording, 12 pairs, all answers the same", [12.0, 100.0], list(map(float, analyse.same_version(f / "old.jsonl", f / "new.jsonl"))))
        f = d / "name"; ask(Q[:20], "gemma", f / "a.jsonl", 5.0); Fake.name = "another"; s = ask(Q, "gemma", f / "a.jsonl", 5.0)["stopped"]; Fake.name = None; check("another model name stops the program", True, "more than one model name" in s)
        Q2 = [dict(q, sha="changed") for q in Q]; ask(Q[:20], "gemma", d / "answers-gemma.jsonl", 5.0)
        try: ask(Q2, "gemma", d / "answers-gemma.jsonl", 5.0); s = "asked"
        except run.Stop: s = "refused"
        check("changed wording is not mixed with old answers", "refused", s)


@server
def kinds(d):
        for name in ("takes drought for a dry week", "right beside every number"):
            Fake.reader = name; e = d / name[:5]; synthetic.make(e, n=30, rest=8, weeks=24)
            for m in M.MODELS: ask([json.loads(l) for l in (e / "questions.jsonl").open()], m, e / f"answers-{m}.jsonl", 5.0)
            R_ = analyse.main(e); tests = M.sequence(R_["I"]); dd = {b: c for _, b, c in R_["decisions"]}
            if name.startswith("takes"): check("reader that takes drought for a dry week: test 1 passed, test `again` leaves the protocol, time explanation supported", [True, True, True], [tests[0][2] == "passed", R_["active"] == ("over", "adjust", "loss"), dd["time explanation"].startswith("supported")])
            else: check("reader that is right beside every number: test 1 not passed", "not passed", tests[0][2])
        Fake.reader = "the same share after every drought"


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True); one = [a[5:] for a in sys.argv[1:] if a.startswith("part=")]; sys.argv = [a for a in sys.argv if not a.startswith("part=")]
    for part in (numbers, measures, labels, put_aside, choice, gates, attempts, values, protocol, beside, worth, stimuli, chances, whole, stops, kinds):
        if one and part.__name__ not in one: continue
        t = time.time(); PART[0] = part.__name__; print(f"\n{part.__name__}"); part(); print(f"    ({time.time() - t:.0f} s)")
    bad = sum(r[-1] != "ok" for r in ROWS); print(f"\n{len(ROWS)} checks, {bad} wrong")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", newline="", encoding="utf8") as f: w = csv.writer(f); w.writerow(("part", "number", "what is checked", "expected", "found", "outcome")); w.writerows(ROWS)
    sys.exit(bool(bad))
