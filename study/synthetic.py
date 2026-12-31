"""Invented reports, numbers and gauges for testing.  Nothing here comes from a real place, person or model.

    python synthetic.py DIRECTORY [answers]     items.json, weeks.json, gauges.csv, questions.jsonl; for value.py random.csv and ordinary.csv
answers     also answers-gemma.jsonl, answers-llama.jsonl, answers-gptoss.jsonl, written by three invented readers (readers.py), so that the whole analysis can be tried without asking anybody
"""
import csv, json, random, sys
from pathlib import Path
import numpy as np
import parse, plan, readers, texts as T, world as W

STATES = ("North Dakota", "Montana", "Georgia", "Tennessee", "Missouri", "Kentucky")


def make(folder, n=30, rest=20, weeks=24, seed=4):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    r, E = random.Random(seed), np.expm1
    D, O = W.draw(4 * n, seed), W.draw(rest + 3 * weeks, seed + 1, report=False)
    mm = lambda v: float(np.round(E(max(v, 0)), 1))
    items, gauges = [], []
    for i in range(4 * n):
        cell = ("CoCoRaHS none", "CoCoRaHS other", "CMOR none", "CMOR other")[i % 4]
        items.append(dict(id=f"m{i:03}", part="main", cell=cell, state=r.choice(STATES), date=f"202{r.randint(2, 5)}-{r.randint(5, 9):02}-{r.randint(1, 28):02}", rating=r.choice(("Severely Dry", "Moderately Dry")), text=T.SETS[r.choice(tuple(T.SETS))][0], N=mm(D["N"][i]), C=mm(D["C"][i]), U=mm(D["U"][i]), farm=i % 8 > 3, guard=i < 40, repeat=i % 3 == 0, trial=i < 8))
        gauges.append((items[-1]["id"], mm(D["y"][i])))
    for i in range(rest):
        dry = i % 2 == 1            # half of the other reports: normal conditions; half: say that no rain fell in the week
        text = T.SETS[r.choice(tuple(T.SETS))][1] + (" " + r.choice(T.SECOND["statement"]) if dry else "")
        items.append(dict(id=f"r{i:03}", part="dry" if dry else "norm", cell=("CoCoRaHS", "CMOR")[i // 2 % 2], state=r.choice(STATES), date=f"202{r.randint(2, 5)}-{r.randint(5, 9):02}-{r.randint(1, 28):02}", rating="Moderately Dry" if dry else "Near Normal", text=text,
                          N=mm(O["N"][i]), C=mm(O["C"][i]), U=mm(O["N"][i]), farm=False, guard=dry, repeat=False, trial=i < 4))
        gauges.append((items[-1]["id"], mm(O["y"][i])))
    for o in items:
        o["block"], o["place"] = o["state"] + " " + o["date"][:7], o["id"]
    pool = [dict(id=f"w{i:03}", place=i, state=r.choice(STATES), date=f"202{r.randint(2, 5)}-{r.randint(4, 10):02}-{r.randint(1, 28):02}", N=mm(O["N"][rest + i])) for i in range(3 * weeks)]
    W_ = plan.mark_values(plan.choose_weeks(pool, weeks), 8)
    for i, v in enumerate(W_):
        v["block"], v["trial"] = v["state"] + " " + v["date"][:7], i < 3
    (folder / "items.json").write_text(json.dumps(items, indent=0), encoding="utf8")
    (folder / "weeks.json").write_text(json.dumps(W_, indent=0), encoding="utf8")
    with (folder / "gauges.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow(("id", "mm")); w.writerows(gauges)
    def numbers(name, n, seed_, **more):
        D_ = W.draw(n, seed_, report=False)
        with (folder / name).open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow((*more, "N", "C", "mm")); w.writerows([*[v[i] for v in more.values()], mm(D_["N"][i]), mm(D_["C"][i]), mm(D_["y"][i])] for i in range(n))
    blocks = sorted({o["block"] for o in items})
    numbers("random.csv", 3000, seed + 2)
    numbers("ordinary.csv", 10 * len(blocks), seed + 3, block=[b for b in blocks for _ in range(10)])
    Q = plan.questions(items, W_, "old")
    (folder / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in Q), encoding="utf8")
    return items, W_, dict(gauges), Q


WHO = dict(gemma="the same share after every drought", llama="takes drought for a dry week", gptoss="right beside every number")
def invented_answers(folder, Q):
    """the files have the names that the program expects; no model has seen these questions"""
    for m, reader in WHO.items():
        with (Path(folder) / f"answers-{m}.jsonl").open("w", encoding="utf8") as f:
            for q in Q:
                a = readers.reply(q["q"], reader)
                f.write(json.dumps(dict(id=q["id"], arm=q["arm"], rep=q["rep"], sha=q["sha"], served="INVENTED READER, " + reader, **parse.read(q["arm"], a), answer=a, end="stop", attempt=1, tin=0, tout=0)) + "\n")


if __name__ == "__main__":
    items, weeks, _, Q = make(sys.argv[1])
    if "answers" in sys.argv:
        invented_answers(sys.argv[1], Q)
    print("invented reports", len(items), "| weeks for written texts", len(weeks), "| questions for one model", len(Q), "| of these in the technical trial", sum(q["trial"] for q in Q))
