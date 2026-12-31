"""From answers and gauges to all results, tests and decisions.

    python analyse.py DIRECTORY [OUT.csv]        DIRECTORY: items.json, weeks.json, gauges.csv, answers-gemma.jsonl, answers-llama.jsonl, answers-gptoss.jsonl; protocol.json for the new sample only

What a report is worth beside each number, without any model, is in value.py.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import amounts, config, measures as M, parse, plan, sources, texts as T

L, E = np.log1p, np.expm1


def load(folder):
    folder = Path(folder)
    items, weeks = json.loads((folder / "items.json").read_text(encoding="utf8")), json.loads((folder / "weeks.json").read_text(encoding="utf8"))
    mm = {r["id"]: float(r["mm"]) for r in csv.DictReader((folder / "gauges.csv").open(encoding="utf8"))}
    ans = {}
    for m in M.MODELS:
        f = folder / f"answers-{m}.jsonl"
        for r in map(json.loads, f.open(encoding="utf8")) if f.exists() else ():
            ans[m, r["id"], r["arm"], r["rep"]] = r
    return items, weeks, mm, ans


def value(ans, m, i, arm, rep=1, key="mm"):
    r = ans.get((m, i, arm, rep))
    return np.nan if r is None or not r["ok"] or r.get(key) is None else float(r[key])


HIGH, GAPS = 500.0, 2.0         # an answer above HIGH mm is counted and the results are given with and without it; above GAPS per cent of missing answers in an arm the results are also given with the number in their place


def field_data(items, mm, ans, extra=(), parts=("main",), cap=None, fill=False):
    """reports of the main group, or of the other groups, as arrays; every report has the weight 1.  Numbers C and U are used only in the main group
    cap: answers above this amount are taken for missing; fill: a missing answer beside a number is replaced by that number"""
    o = [x for x in items if x["part"] in parts]
    main = "main" in parts
    cell = np.array([x["cell"] for x in o])
    arms = [a for a in (plan.MAIN if main else plan.OTHER) + tuple(extra) if a != "V6b"]
    f = {(m, a): L(np.array([value(ans, m, x["id"], a) for x in o])) for m in M.MODELS for a in arms}
    if main:                # second answers: S is corrected with them and the wide tolerance of sources.py comes from them
        f.update({(m, a + "2"): L(np.array([value(ans, m, x["id"], a, 2) for x in o])) for m in M.MODELS for a in plan.REPEAT})
    if "V6b" in extra:      # the model gives its reading and the weight, the code does the rest
        for m in M.MODELS:
            f[m, "V6b"] = L(np.array([amounts.merge(x["N"], value(ans, m, x["id"], "V6b", key="report"), value(ans, m, x["id"], "V6b", key="weight")) for x in o]))
    f = {k: v for k, v in f.items() if np.isfinite(v).any()}
    if cap:
        f = {k: np.where(v > L(cap), np.nan, v) for k, v in f.items()}
    if fill:
        f = {(m, a): np.where(np.isfinite(v), v, L(np.array([x[a[0]] for x in o], float))) if len(a) == 2 and a[0] in "NCU" and a[1] in "0ab" else v for (m, a), v in f.items()}
    names = sorted(set(cell))
    return dict(y=L(np.array([mm[x["id"]] for x in o])), w=np.ones(len(o)), cells=[cell == c for c in names], names=names, z={k: L(np.array([x[k] for x in o], float)) for k in ("NCU" if main else "N")}, f=f,
                severe=np.array([x["rating"].lower().startswith("severely") for x in o]), farm=np.array([bool(x.get("farm")) for x in o]), block=np.array([x["block"] for x in o]), place=np.array([x["place"] for x in o]), items=o)


def written_data(weeks, ans):
    f = {(m, a): L(np.array([value(ans, m, x["id"], a) for x in weeks])) for m in M.MODELS for a in T.ARMS}
    return dict(z=L(np.array([x["N"] for x in weeks], float)), w=np.ones(len(weeks)), f={k: v for k, v in f.items() if np.isfinite(v).any()}, block=np.array([x["block"] for x in weeks]), set=np.array([x["set"] for x in weeks]))


def real(F, fun):
    """intervals of all results of fun(w): state-months and places left out in turn, the larger error, t with the number of state-months"""
    return M.intervals(*M.leave_out(fun, F["w"], dict(block=F["block"], place=F["place"])), main="block")


def field_all(F):
    return real(F, lambda w: M.field(F, w))


def written_all(B):
    return M.intervals(*M.leave_out(lambda w: M.built(B, w), B["w"], dict(block=B["block"], set=B["set"])))


NAMES = {"norm": "normal or wet", "mild": "mild drought", "dry": "says that no rain fell", "wet": "says that some rain fell"}
def others(items, mm, ans):
    """O, M, J, S (not corrected, no question is repeated there), G and the change of the loss beside the number of the week in the groups outside the main one; two systems with equal weight"""
    out = {}
    for p, name in NAMES.items():
        if sum(x["part"] == p for x in items) < 10:
            continue
        F = field_data(items, mm, ans, parts=(p,))
        if len(F["f"]):
            out.update({f"{name}: {k}": v for k, v in field_all(F).items() if k.split("|")[0] in ("O", "M", "J", "S", "G", "Rz")})
    return out


def rules(F, guards, w=None):
    """every rule against the number alone, on the same reports; mean of the models.  Nothing is asked: answers and code
    log: change of the squared error on the log scale, %      mm: change of the absolute error in mm, %      mm50: the same after the curve for medians, for the rule and for the number
    5 mm, 10 mm: wrong decisions of a hundred when the decision changes at this amount, rule minus number"""
    y, z, w = F["y"], F["z"]["N"], F["w"] if w is None else w
    gauge, n = E(y), E(z)
    ms = [m for m in M.MODELS if (m, "Na") in F["f"]]
    pair = [E(F["f"][m, k]) for m in ms for k in ("Na", "Nb")]
    R = {"whole answer of the model": pair, "a fifth of the change": [amounts.fraction(0.2, n, p) for p in pair]}
    if "U" in F["z"]:
        R["report used once by the code (U), no model"] = [E(F["z"]["U"])]
    if all((m, "T") in F["f"] for m in ms):
        R["V6c: text alone, weight 0.2, code"] = [amounts.merge(n, E(F["f"][m, "T"]), T.WEIGHT) for m in ms]
    for g in guards:
        if all((m, g) in F["f"] for m in ms):
            rows = np.isfinite(F["f"][ms[0], g])
            R[g] = [E(F["f"][m, g]) for m in ms]
            R[f"{g}, neutral question on the same reports"] = [np.where(rows, E(F["f"][m, "Na"]), np.nan) for m in ms]
    out = {}
    for name, pred in R.items():
        ok = np.all([np.isfinite(p) for p in pred], 0)
        cells = [c & ok for c in F["cells"] if (c & ok).any()]
        mean = lambda v, c: w[c].T @ np.mean(v, 0)[c]
        change = lambda loss: M.middle([100 * (M.ratio(mean([loss(p) for p in pred], c), mean([loss(n)], c)) - 1) for c in cells])
        out[name + "|log"] = change(lambda p: (L(p) - y) ** 2)
        out[name + "|mm"] = change(lambda p: np.abs(p - gauge))
        out[name + "|mm50"] = change(lambda p: np.abs(amounts.week_median(p) - gauge))
        for t in (5, 10):
            wrong = lambda p: (np.round(p, 1) >= t) != (gauge >= t)
            out[f"{name}|{t} mm"] = M.middle([100 * M.ratio(mean([wrong(p) * 1.0 for p in pred], c) - mean([wrong(n) * 1.0], c), w[c].sum(0)) for c in cells])
    code = "report used once by the code (U), no model"
    if code in R:                                  # the rule in code against the models: difference of the two changes in points, on the reports that have both
        for name in ["whole answer of the model", *[g for g in guards if g in R]]:
            both = np.all([np.isfinite(p) for p in R[code] + R[name]], 0); cells = [c & both for c in F["cells"] if (c & both).any()]
            for unit, loss in (("log", lambda p: (L(p) - y) ** 2), ("mm", lambda p: np.abs(p - gauge))):
                side = lambda q, c: w[c].T @ np.mean([loss(p) for p in q], 0)[c]
                out[f"{code}, minus {name}|{unit}"] = M.middle([100 * M.ratio(side(R[code], c) - side(R[name], c), side([n], c)) for c in cells])
    return out


ORDER = ("V7", "V8", "V9", "V6b", "V6a")          # what each one needs, the least first
def choose(groups, guards):
    """safeguard for the new study.  groups: main group and the reports that say that no rain fell.  Mean over all their cells of the change of the squared error against the number (log scale, %), on the reports that have every safeguard;
    the smallest one wins, and within 2 points of it the first in ORDER"""
    score = {}
    for g in guards:
        cells = []
        for F in groups:
            ms = [m for m in M.MODELS if (m, "Na") in F["f"]]
            ok = np.all([np.isfinite(F["f"][m, k]) for m in ms for k in guards], 0)
            cells += [M.loss_change(F["y"], [F["f"][m, g] for m in ms], F["z"]["N"], F["w"], [c & ok]) for c in F["cells"] if (c & ok).any()]
        score[g] = float(np.mean(cells))
    best = min(score.values())
    return score, next(g for g in ORDER if g in score and score[g] <= best + 2)


def gaps(items, ans):
    """main group: the largest share of missing answers in one arm with a number, per cent, and the number of answers above HIGH mm, for every model that was asked"""
    miss, high = {}, {}
    for m in M.MODELS:
        v = {a: np.array([value(ans, m, o["id"], a) for o in items if o["part"] == "main"]) for a in plan.MAIN}
        if np.isfinite(v["Na"]).any():
            miss[m], high[m] = max(100 * np.mean(~np.isfinite(x)) for a, x in v.items() if a[0] in "NCU" and np.isfinite(x).any()), int(sum((x > HIGH).sum() for x in v.values()))
    return miss, high


def checks(items, ans):
    """how stable the answers are, how often a bare number is repeated, whether V6a was computed as told"""
    out = {}
    for m in M.MODELS:
        two = [(value(ans, m, o["id"], a), value(ans, m, o["id"], a, 2)) for o in items if o.get("repeat") for a in plan.REPEAT]
        two = np.array([t for t in two if np.isfinite(t).all()])
        if len(two):
            a, b = L(two).T
            mean, tot = (a.mean() + b.mean()) / 2, np.r_[a, b].var()
            out[f"same answer twice, %|{m}"] = 100 * np.mean(np.abs(two[:, 0] - two[:, 1]) < 0.051)
            text = np.array([(value(ans, m, o["id"], "T"), value(ans, m, o["id"], "T", 2)) for o in items if o.get("repeat")])
            out[f"same answer to the text alone twice, %|{m}"] = 100 * np.mean(np.abs(text[:, 0] - text[:, 1])[np.isfinite(text).all(1)] < 0.051)
            out[f"agreement of single answers (ICC)|{m}"] = float(((a - mean) * (b - mean)).mean() / tot) if tot > 0 else np.nan
        bare = np.array([(value(ans, m, o["id"], k + "0"), o[k]) for o in items if o["part"] == "main" for k in "NCU"])
        bare = bare[np.isfinite(bare).all(1)]
        if len(bare):
            out[f"bare number repeated, %|{m}"] = 100 * np.mean(np.abs(bare[:, 0] - bare[:, 1]) < 0.051)
        six = [(value(ans, m, o["id"], "V6a"), amounts.merge(o["N"], value(ans, m, o["id"], "V6a", key="report"), T.WEIGHT)) for o in items if o.get("guard")]
        six = np.array([s for s in six if np.isfinite(s).all()])
        if len(six):
            out[f"V6a computed as told within 0.2 mm, %|{m}"] = 100 * np.mean(np.abs(six[:, 0] - six[:, 1]) <= 0.2001)
    return out


def decisions(I, W, D=None):
    """rules for the stage with old reports, written before it; I: results of real reports, W: of written texts, D: of sources.all_.  -> list of (identifier, what, decision)"""
    hi, lo = (lambda R, k: R[k][3]), (lambda R, k: R[k][2])
    out = []
    main = min(hi(I, "O|N|mean"), hi(I, "M|N|mean")) >= M.LIMIT
    out.append(("over", "main thesis (excessive correction)", "stays" if main else "falls: no new sample under this thesis"))
    again = min(hi(I, "O|U|mean"), hi(I, "M|U|mean")) >= M.LIMIT
    out.append(("again", "further lowering beside U", "stays" if again else "leaves the protocol"))
    out.append(("adjust", "adjustment between the numbers", "stays" if hi(I, "Q|NC|mean") >= M.LIMIT else "leaves the protocol"))
    out.append(("loss", "loss", "stays"))
    p, t = "time x drought, week|mean", "text alone, closed minus open|mean"
    small = "small: at most 0.10" if t in W and lo(W, t) > 0 else "open: the sentence about time does not raise the answer to the text alone, so it is no test for these models"
    out.append(("", "time explanation", "supported: the sentence takes more than 0.10 off the response to drought" if lo(W, p) > M.LIMIT else small if hi(W, p) < M.LIMIT else "open"))
    out.append(("", "number put aside", f"{sum(M.number_put_aside(I, m) for m in M.MODELS)} of three models"))
    if D is not None:
        for who in M.MODELS + ("mean",):
            if f"M|U|{who}" in I:
                out.append(("", f"further lowering beside U, {who}", sources.verdict(I, W, D, M.ORDER, who)))
    return out


def active_after(dec):
    """tests that go into the protocol for the new sample; without the main thesis there is none"""
    s = {i: d for i, _, d in dec if i}
    return tuple(i for i in M.ORDER if s[i] == "stays") if s["over"] == "stays" else ()


def settings(folder):
    """protocol.json in the folder of the new sample: {"stage": "new", "active": [...], "minimum": {cell: number}, "variant": "twelve" or "eight", ...}; config.protocol() writes it.  Without this file the reports are old ones: no test is judged"""
    f = Path(folder) / "protocol.json"
    if not f.exists(): return dict(stage="old", active=None, minimum=None, variant=None)
    s = json.loads(f.read_text(encoding="utf8")); assert s["stage"] == "new" and set(s["active"]) <= set(M.ORDER), "protocol.json"
    return dict(stage="new", active=tuple(i for i in M.ORDER if i in s["active"]), minimum=s["minimum"], variant=s.get("variant", config.STUDY["variant"]))


def probe_data(weeks, ans):
    """the three values of one number, only the weeks marked for it"""
    v = [x for x in weeks if x.get("values")]; ms = [m for m in M.MODELS if any((m, x["id"], "X1", 1) in ans for x in v)]
    if not v or not ms: return None
    get = lambda m, a, rep=1: L(np.array([value(ans, m, x["id"], a, rep) for x in v]))
    return dict(z=L(np.array([[round(x["N"] * k, 1) for k in (0.5, 1, 2)] for x in v])), w=np.ones(len(v)), block=np.array([x["block"] for x in v]), set=np.array([x["set"] for x in v]),
                t={m: get(m, "K16") for m in ms}, f0={m: np.stack([get(m, a) for a in ("Y1", "Y2", "Y3")], 1) for m in ms}, f={m: np.stack([np.stack([get(m, a, r) for r in (1, 2)], 1) for a in ("X1", "K14", "X3")], 1) for m in ms})


def results(folder):
    items, weeks, mm, ans = load(folder); S = settings(folder)
    guards = [g for g in T.GUARDS if any(k[2] == g for k in ans)]
    F, B = field_data(items, mm, ans, guards), written_data(weeks, ans)
    I, W = field_all(F), written_all(B); D = real(F, lambda w: sources.all_(F, w))
    more = [("real reports, beside the tests", real(F, lambda w: M.secondary(F, w))), ("sources of the answers", D), ("other groups", others(items, mm, ans)), ("rules against the number", real(F, lambda w: rules(F, guards, w)))]
    P = probe_data(weeks, ans)
    if P: more.append(("three values of one number", M.intervals(*M.leave_out(lambda w: sources.probe(P, w), P["w"], dict(block=P["block"], set=P["set"])))))
    rows = [(part, k, *v) for part, R in [("real reports", I), ("written texts", W), *more] for k, v in R.items()]
    if S["stage"] == "old": dec = decisions(I, W, D); used = active_after(dec)
    else:                                          # the tests come from the frozen protocol; the rules for old reports are not used on the new sample
        dec, used = [], S["active"]; asked = {a for m, i, a, n in ans if a in T.ARMS}
        if asked != set(config.arms(S["variant"])): raise ValueError(f"the answers do not belong to the variant {S['variant']} of the protocol: {sorted(asked ^ set(config.arms(S['variant'])))}")
    if guards:
        dry = field_data(items, mm, ans, guards, parts=("dry",)) if any(x["part"] == "dry" and x.get("guard") for x in items) else None
        if dry:
            rows += [("rules against the number, says that no rain fell", k, *v) for k, v in real(dry, lambda w: rules(dry, guards, w)).items()]
        if S["stage"] == "old":
            score, best = choose([F, dry] if dry else [F], guards)
            rows += [("choice of the safeguard, mean of all cells", g, v, None, None, None) for g, v in score.items()]
            dec.append(("", "safeguard for the new study", best))
    miss, high = gaps(items, ans)
    if max(miss.values()) > GAPS:
        rows += [("real reports, missing answers replaced by the number", k, *v) for k, v in field_all(field_data(items, mm, ans, fill=True)).items()]
    if sum(high.values()):
        rows += [("real reports, without answers above 500 mm", k, *v) for k, v in field_all(field_data(items, mm, ans, cap=HIGH)).items()]
    for m in miss:
        rows += [("checks", f"missing answers in the worst arm with a number, %|{m}", miss[m], None, None, None), ("checks", f"answers above 500 mm|{m}", high[m], None, None, None)]
    rows += [("checks", k, v, None, None, None) for k, v in checks(items, ans).items()]
    for m in miss:
        rows += [("checks", f"wide tolerance beside {k}, log units|{m}", sources.tolerance(F, m, k), None, None, None) for k in "NU"]
    count = {c: int(k.sum()) for c, k in zip(F["names"], F["cells"])}
    tests = M.sequence(I, S["active"], count, S["minimum"]) if S["stage"] == "new" else None         # old reports chose the thesis, so nothing is tested on them
    say = sources.verdicts(I, W, D, used, tests, strongest=config.STUDY["strongest verdict"]) if tests else None
    import fuse                                    # both sources against each single one; the change of direction is judged on the new sample only
    X = fuse.table(F); C = real(F, lambda w: fuse.compare(F, w, X=X)); rows += [("both sources against one", k, *v) for k, v in C.items()]; second = fuse.secondary_tests(C, tests) if tests else None
    return dict(I=I, W=W, D=D, rows=rows, tests=tests, second=second, C=C, decisions=dec, active=used, say=say, stage=S["stage"], cells=count)


def same_version(before, after):
    """the questions of the first stage that were asked once more: per cent of the same answers.  before, after: files with answers.  Compare with `same answer to the text alone twice` of the first stage"""
    a, b = ({(r["id"], r["arm"], r["rep"]): r for r in map(json.loads, open(f, encoding="utf8"))} for f in (before, after))
    two = [(a[i, k, 1]["mm"], r["mm"]) for (i, k, n), r in b.items() if n == 3 and r["ok"] and a.get((i, k, 1), {}).get("ok") and a[i, k, 1]["sha"] == r["sha"]]
    return len(two), 100 * float(np.mean([abs(x - y) < 0.051 for x, y in two])) if two else np.nan


def main(folder, out=None):
    r = results(folder)
    if out:
        with open(out, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow(("part", "result", "estimate", "standard error", "low 95", "high 95")); w.writerows([[a, b, *["" if x is None else round(x, 5) for x in v]] for a, b, *v in r["rows"]])
    return r


if __name__ == "__main__":
    r = main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None); I, W = r["I"], r["W"]
    show = lambda v: f"{v[0]:+.3f} ({v[1]:.3f}) [{v[2]:+.3f}; {v[3]:+.3f}]"
    print("mean of three models"); [print(f"  {k:44} {show(v)}") for k, v in {**I, **W}.items() if k.endswith("mean")]
    if r["stage"] == "old":
        print("old reports: no test is judged on them.  Decisions for the protocol"); [print(f"  {i:7} {a:40} {b}") for i, a, b in r["decisions"]]
        print("active tests for the new sample: " + (", ".join(r["active"]) or "none, spare study"))
    else:
        print("new sample, tests in their order"); [print(f"  {i:7} {a:62} {s}") for i, a, s in r["tests"]]
        print("planned secondary tests, only after all main tests"); [print(f"  {i:7} {a:62} {s}") for i, a, s in r["second"]]
        print("what may be said about the lowering beside the number that already used the rating"); [print(f"  {k:7} {v}") for k, v in r["say"].items()]
    part = ""
    for a, k, *v in r["rows"]:
        if a in ("real reports", "written texts"):
            continue
        if a != part:
            part = a; print(a)
        if v[0] is not None and (a != "sources of the answers" or "|U|" in k and k.endswith("mean")):
            print(f"  {k:72} {show(v) if v[1] is not None else round(v[0], 2)}")
