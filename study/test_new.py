"""Checks of the new-sample mode, of the comparison of sources and of the order of the tests; invented data only.   python test_new.py [part=NAME]"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
import analyse, config, fuse, measures as M, plan, repower, synthetic
from test_study import check, ROWS, PART

E, L = np.expm1, np.log1p


def folder(variant, answered=None, **change):
    d = Path(tempfile.mkdtemp()); items, weeks, g, _ = synthetic.make(d, n=30); Q = plan.questions(items, weeks, "new", variant=answered or variant)
    synthetic.invented_answers(d, Q); (d / "protocol.json").write_text(json.dumps(config.protocol(variant, minimum={}, **change)), encoding="utf8"); return d, Q


def newstage():
    for v, n in (("twelve", 12), ("eight", 8)):
        d, Q = folder(v); r = analyse.results(d)
        check(f"{v} arms: number of arms asked, the analysis of a new sample ends, no rule for old reports is used", [str(n), "new", "0"], [str(len({q["arm"] for q in Q if q["arm"][0] == "K"})), r["stage"], str(len(r["decisions"]))])
        check(f"{v} arms: only the tests of the protocol are judged", ["over", "again", "loss"], [i for i, _, s in r["tests"] if s != "not active"])
        check(f"{v} arms: result about time there only with twelve", v == "twelve", "time x drought, week|mean" in r["W"])
        check(f"{v} arms: every report has the safeguard of the settings once", True, {q["arm"] for q in Q if q["arm"][0] == "V"} == {config.STUDY["guard"]})
        check(f"{v} arms: counted and built questions", sum(x[3] for x in plan.count("new", v)), len(plan.example("new", variant=v)))
        check(f"{v} arms: the strongest words are never used", True, "compatible with repeated use" not in r["say"].values())
        check(f"{v} arms: chances use the tests of the protocol", ["over", "again", "loss"], list(repower.main(d)[3]))
    try: analyse.results(folder("eight", answered="twelve")[0]); got = "no error"
    except ValueError as x: got = "refused"
    check("answers of twelve arms under a protocol of eight", "refused", got)
    d, _ = folder("twelve", active=[]); a = repower.main(d); check("an empty list of tests stays empty and is not filled from the data", ["()", "no test of the models: spare study"], [str(a[3]), a[1]])
    r = analyse.results(d); check("   and no test is judged, secondary ones neither", True, all(s == "not active" for *_, s in r["tests"]) and all(s == "not reached" for *_, s in r["second"]))


def fusion():
    n = 8; mm = lambda *v: L(np.array(v, float)); y, N, C = mm(0, 10, 4, 0, 2, 20, 0, 6), mm(0, 8, 5, 2, 3, 15, 1, 9), mm(10, 12, 9, 8, 11, 10, 9, 14); cells = [np.arange(8) < 4, np.arange(8) >= 4]
    f = {}
    for i, m in enumerate(M.MODELS):
        f[m, "T"] = mm(*[i] * 8)
        for k, z in (("N", N), ("C", C), ("U", N)): f[m, k + "0"] = z; f[m, k + "a"] = mm(*[1] * 8); f[m, k + "b"] = mm(*[3] * 8)
    F = dict(y=y, w=np.ones(n), cells=cells, z=dict(N=N, C=C, U=N), f=f); r = fuse.compare(F); Y, Z, K = E(y), E(N), E(C)
    lf = [(np.mean([abs(1 - v) for v in Y[c]]) + np.mean([abs(3 - v) for v in Y[c]])) / 2 for c in cells]; lz = [np.mean(abs(Z - Y)[c]) for c in cells]; lc = [np.mean(abs(K - Y)[c]) for c in cells]; lt = [np.mean(abs(1 - Y)[c]) for c in cells]
    check("loss of F by hand: orders first, then reports, then cells", np.mean(lf), r["loss|mm|N|F|gemma"]); check("   it is not the loss of the mean answer (2 mm)", True, abs(r["loss|mm|N|F|gemma"] - np.mean([np.mean(abs(2 - Y)[c]) for c in cells])) > .01)
    check("change in per cent by hand", np.mean([100 * (a / b - 1) for a, b in zip(lf, lz)]), r["pct|mm|N|F-z|gemma"]); check("difference in mm by hand", np.mean(lf) - np.mean(lz), r["dif|mm|N|F-z|gemma"]); check("F against the text alone, second model", np.mean(lf) - np.mean(lt), r["dif|mm|N|F-T|llama"])
    check("D = A + B, both scales, every model and the mean", [0.0] * 8, [r[f"turn|{s}|D|{m}"] - r[f"turn|{s}|A|{m}"] - r[f"turn|{s}|B|{m}"] for s in fuse.LOSS for m in M.MODELS + ("mean",)]); check("D from its four losses", (np.mean(lf) - np.mean(lz)) - (np.mean(lf) - np.mean(lc)), r["turn|mm|D|gemma"])
    g = dict(F, f=dict(f)); g["f"]["llama", "T"] = np.where(np.arange(8) == 1, np.nan, f["llama", "T"]); keep = [c & (np.arange(8) != 1) for c in cells]
    check("a missing answer of one model takes the report away from all comparisons", np.mean([np.mean(abs(Z - Y)[c]) for c in keep]), fuse.compare(g)["loss|mm|N|z|gemma"])
    iv = lambda a, b: ((a + b) / 2, .1, a, b); R = {}
    for m in M.MODELS + ("mean",): R[f"dif|mm|C|F-z|{m}"], R[f"dif|mm|N|F-z|{m}"] = iv(-6, -4), iv(.4, 2)
    done = [("over", "", "passed"), ("again", "", "passed"), ("adjust", "", "not active"), ("loss", "", "passed")]; what = lambda R, main=done: [s for *_, s in fuse.secondary_tests(R, main)]
    check("change of direction: both conditions met everywhere", ["passed", "passed"], what(R)); check("   D large, but no harm shown beside N: not passed, and the second is not reached", ["not passed", "not reached"], what(dict(R, **{"dif|mm|N|F-z|mean": iv(-.1, 2)})))
    check("   one named model without shown harm: only the sentence about the mean", ["passed", "not passed"], what(dict(R, **{"dif|mm|N|F-z|gptoss": iv(-.1, .9)}))); check("   a main test not passed: nothing secondary is judged", ["not reached", "not reached"], what(R, done[:3] + [("loss", "", "not passed")]))


if __name__ == "__main__":
    one = [a[5:] for a in sys.argv[1:] if a.startswith("part=")]
    for p in (newstage, fusion):
        if not one or p.__name__ in one: PART[0] = p.__name__; print("\n" + p.__name__); p()
    bad = sum(r[-1] != "ok" for r in ROWS); print(f"\n{len(ROWS)} checks, {bad} wrong"); sys.exit(bool(bad))
