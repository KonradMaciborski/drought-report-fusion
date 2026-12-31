"""Which questions are asked.  The list is built from two small tables and from texts.py; counts and costs in the documents come from here.

items  one line for a real report: id (random, not the number from the source), part (main, dry, wet, norm, mild), cell, state, date, rating, text, N, C, U in mm, guard (yes/no), repeat (yes/no), trial (yes/no)
weeks  one line for a week at a station, for the texts written for the study: id, state, date, N, set (1-8), second (1-4), order (a or b), trial (yes/no)

    python plan.py                      counts and cost of both stages with the planned numbers of reports
"""
import hashlib, random
import config, texts as T

SEED = 20261231
MODELS = ("gemma", "llama", "gptoss")
NAMES = {"gemma": "google/gemma-4-31B-it", "llama": "meta-llama/Llama-3.3-70B-Instruct", "gptoss": "openai/gpt-oss-120b"}
SETTINGS = {"gemma": dict(temperature=0, max_tokens=100, reasoning_effort="none"), "llama": dict(temperature=0, max_tokens=100), "gptoss": dict(temperature=1, max_tokens=3000, reasoning_effort="low")}
MAIN = ("N0", "C0", "U0", "Na", "Nb", "Ca", "Cb", "Ua", "Ub", "Ur", "Uk", "T")
OTHER = ("N0", "Na", "Nb", "T")
REPEAT = ("U0", "Na", "Ua", "T")                        # one question more than in the previous version: answers beside U need their own repeats
AGAIN = config.STUDY["once more"]                                              # reports of the first stage whose text is asked about once more just before the new sample, to notice a changed model
STAGE = {"old": dict(arms=tuple(T.ARMS), chosen=False), "new": dict(arms=config.arms(), chosen=True)}


def ask(o, arm):
    """one question about a real report"""
    base = dict(state=o["state"], date=o["date"])
    if arm == "T":
        return T.question(**base, text=o["text"])
    if arm in T.REPEAT:                                  # after the number, as something said once more
        return T.question(**base, repeat=arm, number="U", x=o["U"], order="b")
    if arm in T.GUARDS:
        return T.question(**base, text=o["text"], number="N", x=o["N"], guard=arm)
    k, order = arm[0], arm[1]
    return T.question(**base, text=None if order == "0" else o["text"], number=k, x=o[k], order="a" if order == "0" else order)


def questions(items, weeks, stage="old", chosen=None, variant=None):
    """-> list of questions in random order, the same list for every model"""
    s, out = dict(STAGE[stage]), []
    if stage == "new": s["arms"], chosen = config.arms(variant), chosen or config.STUDY["guard"]
    def add(id_, arm, q, rep=1, trial=False):
        out.append(dict(id=id_, arm=arm, rep=rep, trial=bool(trial), sys=q[0], q=q[1], sha=hashlib.sha256((q[0] + "\n" + q[1]).encode()).hexdigest()[:16]))
    for o in items:
        arms = MAIN if o["part"] == "main" else OTHER
        if s["chosen"]:
            arms = arms + (chosen,)
        elif o.get("guard"):
            arms = arms + T.GUARDS
        for a in arms:
            add(o["id"], a, ask(o, a), trial=o.get("trial"))
        for a in REPEAT if o.get("repeat") else ():
            add(o["id"], a, ask(o, a), rep=2, trial=o.get("trial"))
    for v in weeks:
        for a in s["arms"]:
            add(v["id"], a, T.written_question(v["state"], v["date"], v["N"], v["set"], v["second"], v["order"], a), trial=v.get("trial"))
        if v.get("values") and not s["chosen"]:
            for a in T.VALUES:
                for rep in (1, 2) if a[0] == "X" else (1,):
                    add(v["id"], a, T.value_question(v["state"], v["date"], v["N"], v["set"], v["second"], v["order"], a), rep)
            add(v["id"], "K14", T.written_question(v["state"], v["date"], v["N"], v["set"], v["second"], v["order"], "K14"), 2)
    keys = [(p["id"], p["arm"], p["rep"]) for p in out]
    assert len(set(keys)) == len(keys), "the same question twice"
    random.Random(SEED).shuffle(out)
    return out


def once_more(old, n=AGAIN):
    """the text alone of n reports of the first stage, the same words as then; asked before the new sample and compared with the old answers"""
    q = sorted((dict(p, rep=3, trial=False) for p in old if p["arm"] == "T" and p["rep"] == 1), key=lambda p: p["sha"])
    return q[:n]


def mark_values(weeks, n=40):
    """marks n weeks for the three values of one number: 5 to 20 mm, so that half and twice stay plausible; the eight sets as evenly as possible"""
    turn, use = {}, [v for v in weeks if 5 <= v["N"] <= 20]
    for v in use:
        turn[v["set"]] = turn.get(v["set"], 0) + 1; v["_"] = turn[v["set"]]
    for v in sorted(use, key=lambda v: (v["_"], v["set"]))[:n]:
        v["values"] = True
    for v in use:
        del v["_"]
    return weeks


def choose_weeks(pool, n, seed=SEED):
    """pool: list of dict(id, state, date, N).  April to October, 2 to 40 mm, at most two weeks of a state and month and one week of a place; sets and sentences in turn, order by chance"""
    r = random.Random(seed)
    pool = [p for p in pool if 2 <= p["N"] <= 40 and 4 <= int(p["date"][5:7]) <= 10]
    r.shuffle(pool)
    month, place, out, turn = {}, set(), [], {k: 0 for k in T.SETS}
    for p in pool:
        if len(out) == n:
            break
        b = p["state"] + p["date"][:7]
        if month.get(b, 0) >= 2 or p["place"] in place:
            continue
        summer = 5 <= int(p["date"][5:7]) <= 9
        k = min((x for x in T.SETS if summer or x not in T.SUMMER), key=lambda x: (turn[x], r.random()))
        turn[k] += 1; month[b] = month.get(b, 0) + 1; place.add(p["place"])
        out.append(dict(id=p["id"], state=p["state"], date=p["date"], N=p["N"], set=k, second=turn[k] % 4 + 1, order=r.choice("ab")))
    return out


# ---------------------------------------------------------------- counts and cost

OLD = dict(main=441, main_all=603, rest=243, weeks=160, guard=295, repeat=150, values=40)
NEW = {k: config.STUDY[k] for k in ("main", "norm", "statement", "weeks", "repeat")}


def count(stage, variant=None):
    """rows: what, how many units, questions for each, questions for one model"""
    if stage == "old":
        r = [("main group", OLD["main"], len(MAIN)), ("other reports", OLD["rest"], len(OTHER)), ("texts written for the study", OLD["weeks"], len(T.ARMS)), ("safeguards", OLD["guard"], len(T.GUARDS)), ("three values of one number", OLD["values"], 2 * 2 + 3 + 1), ("repeats", OLD["repeat"], len(REPEAT))]
    else:
        r = [("main group", sum(NEW["main"].values()), len(MAIN) + 1), ("normal or wet", NEW["norm"], len(OTHER) + 1), ("statement about the week", NEW["statement"], len(OTHER) + 1), ("texts written for the study", NEW["weeks"], len(config.arms(variant))), ("repeats", NEW["repeat"], len(REPEAT)), ("texts of the first stage once more", AGAIN, 1)]
    return [(a, n, k, n * k) for a, n, k in r]


# measured in the pilot of 2026-12-30: tokens in = slope x characters + start; tokens out per answer; prices in EUR for a million tokens
TOKENS = {"gemma": (0.2154, 35.7, 7.1), "llama": (0.2132, 47.1, 6.0), "gptoss": (0.2106, 86.5, 56.4)}
PRICE = {"gemma": (0.25, 0.50), "llama": (0.35, 0.65), "gptoss": (0.15, 0.60)}
TWO_LINES = {"gemma": 16, "llama": 16, "gptoss": 250}           # assumed for V6a and V6b, not measured
TEXT = 243                                                       # mean length of a real report in the pilot, characters


def cost(qs, model):
    """tokens in, tokens out and EUR of a list of questions for one model; no question is asked"""
    a, b, out = TOKENS[model]
    tin = sum(a * (len(p["q"]) + len(p["sys"])) + b for p in qs)
    tout = sum(TWO_LINES[model] if p["arm"] in ("V6a", "V6b") else out for p in qs)
    return tin, tout, (tin * PRICE[model][0] + tout * PRICE[model][1]) / 1e6


def example(stage, main=None, variant=None):
    """main: another number of reports in the main group.  A list of questions of the planned size with a text of mean length, to count tokens"""
    text, o = "x" * TEXT, dict(state="North Dakota", date="2025-08-19", rating="severely dry", N=7.4, C=12.6, U=4.6, text="x" * TEXT)
    if stage == "old":
        items = [dict(o, id=f"m{i}", part="main", guard=i < OLD["guard"] - 95, repeat=i < OLD["repeat"]) for i in range(OLD["main"])] + [dict(o, id=f"r{i}", part="rest", guard=i < 95) for i in range(OLD["rest"])]
        weeks, more = OLD["weeks"], []
    else:
        items = [dict(o, id=f"m{i}", part="main", repeat=i < NEW["repeat"]) for i in range(main or sum(NEW["main"].values()))] + [dict(o, id=f"r{i}", part="norm") for i in range(NEW["norm"] + NEW["statement"])]
        weeks, more = NEW["weeks"], [dict(p, rep=3) for p in questions([dict(o, id=f"z{i}", part="rest") for i in range(AGAIN)], [], "old") if p["arm"] == "T"]
    return questions(items, [dict(id=f"w{i}", state="North Dakota", date="2025-08-19", N=7.4, set=i % 8 + 1, second=i % 4 + 1, order="a", values=stage == "old" and i < OLD["values"]) for i in range(weeks)], stage, variant=variant) + more


if __name__ == "__main__":
    for stage in ("old", "new"):
        rows = count(stage)
        n = sum(r[3] for r in rows)
        print(f"\nstage: {stage} reports")
        for a, k, q, t in rows:
            print(f"  {a:30} {k:5} x {q:2} = {t:6} for a model, {3 * t:6} for three")
        ex = example(stage)
        assert len(ex) == n, (len(ex), n)
        usd = 0
        for m in MODELS:
            tin, tout, d = cost(ex, m)
            usd += d
            print(f"  {m:7} questions {n:6}, tokens in {tin / 1e6:.2f} M, out {tout / 1e6:.2f} M, about {d:.2f} EUR")
        print(f"  all {3 * n} questions, about {usd:.2f} EUR, {1e6 * usd / 3 / n:.0f} EUR for a million questions")
