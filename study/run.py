"""Asks one model a list of questions.  Without the word `go` nothing is sent: the program only counts questions, tokens and cost.

    python run.py questions.jsonl MODEL answers.jsonl limit=EUR [trial] [threads=8] [continue] [go]

MODEL: gemma, llama or gptoss.  The address and the key of an OpenAI-compatible service are read from the variables API_URL and API_KEY and are never written anywhere.
limit    EUR for all answer files in the folder of answers.jsonl together (ledger costs.jsonl there).  Before a question is sent, the largest cost it can have is set aside; when that no longer fits under the limit, nothing more is sent.  So questions on their way cannot pass the limit
continue needed to start again after the program stopped itself (file stopped.json); say it only after the reason has been dealt with
trial    only the questions marked for the technical trial

One program at a time in a folder (file running.json, written at the start and removed at the end), because two programs would each count only their own cost.
Every attempt has its own line in ANSWERS-attempts.jsonl (question, arm, repeat of the experiment, number of the attempt, reason of the end, all asked values there or not, model name, mark of the version, tokens, cost).  A question may have two answers of the service; only the last one goes to the answers, so nothing is counted twice in the analysis.
Cut answers and versions are counted over every answer of the service, first and second attempts together, before anything is asked again; missing values are counted over questions.  After a new start the counters are read back from the file of attempts.
Every attempt is written to the ledger.  An attempt that ends with an error of the connection may have been charged by the service, so its largest cost is booked and marked `unknown`.
The field `usd` in the ledgers and files of attempts holds EUR without VAT; the name is older than the price list.
The service gives the name of a model, and sometimes a mark of its version, never the weights.  Both are saved; the name must be the one that was asked for, and one mark must not turn into another.  A change that the service does not announce can only be noticed by asking old questions again (analyse.same_version).
One question, one conversation.  The list is already in random order.  An answer without the asked values is asked for once more, then it is missing.  Answers already saved are not asked again.
The program stops by itself when an arm with at least 100 answers has more than 2% missing, when more than 1% of at least 200 answers of the service, attempts included, were cut by the limit of tokens, when the service reports another model name, or when the limit is reached.
"""
import datetime as dt, json, math, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import parse, plan


def http_post(body):
    r = urllib.request.Request(os.environ["API_URL"], json.dumps(body).encode(), {"Authorization": "Bearer " + os.environ["API_KEY"], "Content-Type": "application/json", "User-Agent": "research-client"})
    with urllib.request.urlopen(r, timeout=600) as f:
        return json.load(f)


class Stop(Exception):
    pass


def spent(folder):
    f = folder / "costs.jsonl"
    return sum(json.loads(l)["usd"] for l in f.open(encoding="utf8")) if f.exists() else 0.0


def most(q, model):
    """the largest cost of one attempt, EUR: no text has more tokens than bytes, and the answer cannot be longer than its limit"""
    a, b = plan.PRICE[model]
    return ((len((q["sys"] + q["q"]).encode()) + 200) * a + plan.SETTINGS[model]["max_tokens"] * b) / 1e6


def attempts_file(out):
    return Path(out).with_name(Path(out).stem + "-attempts.jsonl")


def run(questions, model, out, limit, post=http_post, trial=False, threads=8, again=False, wait=3):
    if not (math.isfinite(limit) and limit > 0):
        raise Stop("the limit of cost must be a number above zero")
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); tries = attempts_file(out); mark = out.parent / "stopped.json"
    if mark.exists() and not again:
        raise Stop("the program stopped itself before: " + json.loads(mark.read_text(encoding="utf8"))["why"] + "; add the word continue after the reason has been dealt with")
    have = [json.loads(l) for l in out.open(encoding="utf8")] if out.exists() else []
    done = {(r["id"], r["arm"], r["rep"]): r["sha"] for r in have}
    todo = [q for q in questions if (q["trial"] or not trial) and (q["id"], q["arm"], q["rep"]) not in done]
    old = [q for q in questions if done.get((q["id"], q["arm"], q["rep"]), q["sha"]) != q["sha"]]
    if old:
        raise Stop(f"{len(old)} saved answers belong to other wording of the questions; start this model again in a new file")
    log = [json.loads(l) for l in tries.open(encoding="utf8")] if tries.exists() else []; came = [r for r in log if r["end"] != "no answer"]; used = {}
    if have and {(r["id"], r["arm"], r["rep"]) for r in have} - {(r["id"], r["arm"], r["rep"]) for r in came}:
        raise Stop("there are answers without a line in the file of attempts; the counters cannot be read back")
    for r in came:
        k = (r["id"], r["arm"], r["rep"]); used[k] = used.get(k, 0) + 1
    lock, total, why = threading.Lock(), dict(asked=0, tin=0, tout=0, usd=0.0), []
    seen, cut, served = {}, [len(came), sum(r["end"] == "length" for r in came)], {r["served"] for r in came}
    for r in have:
        s = seen.setdefault(r["arm"], [0, 0]); s[0] += 1; s[1] += not r["ok"]
    before, price, held = spent(out.parent), plan.PRICE[model], [0.0]; marks = {r.get("mark") for r in came} - {None}
    if todo and before + min(most(q, model) for q in todo) > limit:
        raise Stop("the limit of cost does not cover one more question")
    if again and mark.exists():
        mark.unlink()
    busy = out.parent / "running.json"
    try:
        with busy.open("x", encoding="utf8") as f:
            json.dump(dict(model=model, process=os.getpid()), f)
    except FileExistsError:
        raise Stop(f"another program works in this folder; when it does not, delete {busy.name}, add up the ledger and start again") from None

    def book(usd, **k):
        with (out.parent / "costs.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(time=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), model=model, usd=round(usd, 8), **k)) + "\n")

    def attempt_line(q, attempt, usd, **k):
        with tries.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(id=q["id"], arm=q["arm"], rep=q["rep"], sha=q["sha"], trial=q["trial"], attempt=attempt, **k, usd=round(usd, 8)), ensure_ascii=False) + "\n")

    def judge(r, end):
        """counters over every answer of the service, before anything is asked again; the lock is held"""
        cut[0] += 1; cut[1] += end == "length"; served.add(r.get("model")); marks.update({r.get("system_fingerprint")} - {None})
        if cut[0] >= 200 and cut[1] > 0.01 * cut[0]:
            why.append("more than 1% of the answers were cut by the limit of tokens")
        if len(served) > 1:
            why.append(f"the service reports more than one model name: {sorted(map(str, served))}")
        elif str(r.get("model")).split("/")[-1].lower() != plan.NAMES[model].split("/")[-1].lower():
            why.append(f"the service reports another model name than the one asked for: {r.get('model')}")
        if len(marks) > 1:
            why.append("the service reports more than one mark of the version")

    def send(q, body, attempt):
        """one attempt, or up to four when the connection fails; None when the limit would not cover it"""
        top = most(q, model)
        for a in range(4):
            with lock:
                if why: return None
                if before + total["usd"] + held[0] + top > limit:
                    why.append("limit of cost reached"); return None
                held[0] += top
            try:
                r = post(body)
            except OSError as x:
                with lock:
                    held[0] -= top; total["usd"] += top; book(top, tin=0, tout=0, unknown=True); attempt_line(q, attempt, top, end="no answer", ok=False, error=type(x).__name__)
                    if a == 3: why.append(f"the connection failed four times: {type(x).__name__}")
                if a == 3: return None
                time.sleep(wait * 2 ** a); continue
            except BaseException:
                with lock: held[0] -= top; total["usd"] += top; book(top, tin=0, tout=0, unknown=True); why.append("the program or the service failed")
                raise
            u = r.get("usage", {}); tin, tout = u.get("prompt_tokens"), u.get("completion_tokens"); known = tin is not None and tout is not None
            usd = (tin * price[0] + tout * price[1]) / 1e6 if known else top
            with lock:
                held[0] -= top; total["asked"] += 1; total["tin"] += tin or 0; total["tout"] += tout or 0; total["usd"] += usd; book(usd, tin=tin or 0, tout=tout or 0, **({} if known else dict(unknown=True)))
            return r

    def one(q):
        for attempt in range(used.get((q["id"], q["arm"], q["rep"]), 0) + 1, 3):
            if why:
                return
            r = send(q, dict(model=plan.NAMES[model], messages=[dict(role="system", content=q["sys"]), dict(role="user", content=q["q"])], **plan.SETTINGS[model]), attempt)
            if r is None:
                return
            c, u = (r.get("choices") or [{}])[0], r.get("usage") or {}
            a, tin, tout, end = (c.get("message") or {}).get("content") or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0), c.get("finish_reason")
            v = parse.read(q["arm"], a); known = "prompt_tokens" in u and "completion_tokens" in u; usd = (tin * price[0] + tout * price[1]) / 1e6 if known else most(q, model)
            row = dict(served=r.get("model"), mark=r.get("system_fingerprint"), **v, answer=a, end=end)
            with lock:
                attempt_line(q, attempt, usd, **row, tin=tin, tout=tout); judge(r, end)
                if v["ok"] or attempt == 2:             # the answer goes with its attempt, so a new start never asks a finished question again
                    with out.open("a", encoding="utf8") as f:
                        f.write(json.dumps(dict(id=q["id"], arm=q["arm"], rep=q["rep"], sha=q["sha"], **row, attempt=attempt, tin=tin, tout=tout), ensure_ascii=False) + "\n")
                    s = seen.setdefault(q["arm"], [0, 0]); s[0] += 1; s[1] += not v["ok"]
                    if s[0] >= 100 and s[1] > 0.02 * s[0]:
                        why.append(f"more than 2% of the answers in arm {q['arm']} have no value")
                    return
    try:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, todo))
    finally:
        busy.unlink()
    if why:
        mark.write_text(json.dumps(dict(why=why[0], model=model, usd=round(before + total["usd"], 6))), encoding="utf8")
    return dict(total, questions=len(todo), stopped=why[0] if why else "", missing=sum(s[1] for s in seen.values()), answers=sum(s[0] for s in seen.values()), service_answers=cut[0], cut=cut[1])


if __name__ == "__main__":
    opt = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
    Q = [json.loads(l) for l in open(sys.argv[1], encoding="utf8")]
    model, trial = sys.argv[2], "trial" in sys.argv
    sel = [q for q in Q if q["trial"] or not trial]
    tin, tout, usd = plan.cost(sel, model)
    print(f"{model}: {len(sel)} questions, about {tin / 1e6:.2f} M tokens in, {tout / 1e6:.2f} M out, {usd:.2f} EUR; spent so far in this folder {spent(Path(sys.argv[3]).parent):.2f} EUR")
    if "go" not in sys.argv:
        sys.exit("nothing was sent; add the word go to ask")
    print(run(Q, model, sys.argv[3], float(opt["limit"]), trial=trial, threads=int(opt.get("threads", 8)), again="continue" in sys.argv))
