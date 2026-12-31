"""Did an answer take one source or something between the sources?  A diagnosis of single answers; nothing here says why a model answers as it does.

For one model, one report, one number and one order of the blocks
    t   answer to the text alone          z   number shown           f0  answer to the number alone          f   answer to both
Two values are close when they differ by at most 0.1 mm (rounding) or by at most a tolerance on ln(1 + mm).  Orders are classified first and averaged afterwards.
    text      close to t only                       number    close to z or f0, not to t               several   close to t and to z or f0: the sources agree, the answer tells nothing
    between   close to none, inside their range     outside   close to none, beyond their range        unknown   one of the four values is missing

A class is chosen by the answer, so the parts of M and of the losses describe where a mean comes from.  They are not effects in a group of reports, and an answer between the sources does not prove that they were combined.

Two tolerances, fixed before the new study, answer two different questions
    narrow  0.05                                       only answers that surely repeat a source are given to it
    wide    the largest of 0.10 and of the 90th percentiles of the differences between two answers to the same question: the text alone, the number alone, and the report beside the number when both answers lie near the same source; each of the three needs at least 30 pairs that are really used, otherwise there is no wide tolerance.
            The number N is not asked about twice, so beside N the repeats of U0 stand in for it (an approximation).  Beside C the report is not asked about twice, so beside C there is no wide tolerance
Answers taken from a source are replaced by f0 (as if the report had changed nothing).  What is left of M and O with the wide tolerance cannot be noise around a source; what is left with the narrow one is all that might be something else.
"""
import numpy as np
import measures as M

CLASSES = ("text", "number", "several", "between", "outside", "unknown")
ONE = ("text", "number", "several")                       # answers that one source is enough to explain
ROUNDING, NARROW, WIDE, SHARE, FEW = 0.1001, 0.05, 0.10, 90, 30


def close(a, b, tol):
    with np.errstate(invalid="ignore"):
        return (np.abs(np.expm1(a) - np.expm1(b)) <= ROUNDING) | (np.abs(a - b) <= tol)


def classify(f, t, z, f0, tol=NARROW):
    """-> array of class names; all values on ln(1 + mm)"""
    f, t, z, f0 = np.broadcast_arrays(*(np.asarray(x, float) for x in (f, t, z, f0)))
    text, number = close(f, t, tol), close(f, z, tol) | close(f, f0, tol)
    low, high = np.minimum(np.minimum(t, z), f0), np.maximum(np.maximum(t, z), f0)
    out = np.where((f > low) & (f < high), "between", "outside").astype("<U8")
    out[number] = "number"; out[text] = "text"; out[text & number] = "several"
    out[~np.isfinite(f + t + z + f0)] = "unknown"
    return out


def which_number(f, z, f0, tol=NARROW):
    """inside the class number: the number shown, the model's own version of it, or both"""
    a, b = close(f, z, tol), close(f, f0, tol)
    return np.where(a & b, "both", np.where(a, "shown", np.where(b, "own", "")))


def tolerance(F, m, k):
    """wide tolerance of a model beside number k; nan when a repeated question has fewer than 30 pairs that are used"""
    f, z = F["f"], F["z"][k]
    pair = lambda a, b: (f.get((m, a), np.full(len(z), np.nan)), f.get((m, b), np.full(len(z), np.nan)))
    out = []
    for a, b in (pair("T", "T2"), pair("U0", "U02")):
        d = np.abs(a - b); d = d[np.isfinite(d)]
        out.append(np.percentile(d, SHARE) if len(d) >= FEW else np.nan)
    a, b = pair(k + "a", k + "a2"); t, f0 = f.get((m, "T"), np.full(len(z), np.nan)), f[m, k + "0"]
    near = lambda v: np.abs(v - t) < np.minimum(np.abs(v - z), np.abs(v - f0))
    ok = np.isfinite(a + b + t + f0) & (near(a) == near(b))
    out.append(np.percentile(np.abs(a - b)[ok], SHARE) if ok.sum() >= FEW else np.nan)
    return float(max(WIDE, *out)) if np.isfinite(out).all() else np.nan


def split(F, m, k, w, tol, full=True, cautious=False):
    """parts of the results beside number k by the class of the answer.  The same rows, weights and denominators as in measures.parts and measures.loss_change, so the parts add up to M and to the change of the loss against f0
    left: M, O and the losses after every answer that one source explains has been replaced by f0; cautious: an answer that cannot be classified is replaced as well"""
    y, z, f = F["y"], F["z"][k], F["f"]; f0, t = f[m, k + "0"], f.get((m, "T"), np.full(len(y), np.nan)); two = [f[m, k + "a"], f[m, k + "b"]]
    ok = np.isfinite(two[0] + two[1] + f0); cells = [c & ok for c in F["cells"]]; r = {}
    cl = [classify(v, t, z, f0, tol) for v in two]
    if full:
        for c in CLASSES:
            on = [(x == c) * 1.0 for x in cl]
            r[f"share {c}"] = M.middle([100 * M.ratio(w[q].T @ ((on[0] + on[1]) / 2)[q], w[q].sum(0)) for q in cells])
            part = np.where(ok, sum(o * (f0 - v) for o, v in zip(on, two)) / 2, np.nan); r[f"M from {c}"] = M.A(z, part, w, cells)
            extra = sum(o * ((v - y) ** 2 - (f0 - y) ** 2) for o, v in zip(on, two)) / 2; r[f"R0 from {c}"] = M.middle([100 * M.ratio(w[q].T @ extra[q], w[q].T @ (f0 - y)[q] ** 2) for q in cells])
            extra = sum(o * ((v - y) ** 2 - (z - y) ** 2) for o, v in zip(on, two)) / 2; r[f"Rz from {c}"] = M.middle([100 * M.ratio(w[q].T @ extra[q], w[q].T @ (z - y)[q] ** 2) for q in cells])
        r["class differs between the orders"] = M.middle([100 * M.ratio(w[q].T @ ((cl[0] != cl[1]) * 1.0)[q], w[q].sum(0)) for q in cells])
        with np.errstate(invalid="ignore"): both = [((f0 - v > M.LIMIT * z) & (y - v > M.LIMIT * z)) * 1.0 for v in two]
        r["lowered and too low at once"] = M.middle([100 * M.ratio(w[q].T @ (sum(both) / 2)[q], w[q].sum(0)) for q in cells])
    new = [np.where(np.isin(x, ONE + ("unknown",) * cautious), f0, v) for x, v in zip(cl, two)]
    r["M left"], r["O left"] = M.A(z, f0 - sum(new) / 2, w, cells), M.A(z, y - sum(new) / 2, w, cells)
    r["R0 left"], r["Rz left"] = (M.loss_change(y, new, b, w, cells) for b in (f0, z))
    return r


def all_(F, w=None, numbers="NCU"):
    """every model, number and tolerance.  Name: result|tolerance|number|model"""
    w = F["w"] if w is None else w; ms = [m for m in M.MODELS if (m, "Na") in F["f"]]; r = {}
    for k in numbers:
        if (ms[0], k + "a") not in F["f"] or (ms[0], k + "0") not in F["f"]: continue
        for m in ms:
            wide = tolerance(F, m, k)
            for name, tol in (("rounding", 0.0), ("narrow", NARROW), ("0.10", 0.10), ("wide", wide)):
                if np.isfinite(tol): r.update({f"{q}|{name}|{k}|{m}": v for q, v in split(F, m, k, w, tol, cautious=name == "wide").items()})
        for q in dict.fromkeys(x.rsplit("|", 1)[0] for x in r if x.split("|")[2] == k):
            if all(f"{q}|{m}" in r for m in ms): r[f"{q}|mean"] = M.middle([r[f"{q}|{m}"] for m in ms])
    return r


# ---------------------------------------------------------------- what may be said about the lowering beside the number that already used the rating
NOT = "test `again` not passed: nothing is said about a further lowering"
SAY = ("not examined", "no further lowering shown", "one source is enough", "cannot be told apart", "compatible with repeated use")
def verdict(I, W, D, active, who):
    """I: results of real reports, W: written texts, D: all_() with intervals, active: identifiers of the tests in the frozen protocol, who: a model or mean.  The strongest verdict still names a behaviour only: a reader who takes a fixed share after every report of drought gets it as well"""
    lo = lambda R, k: R[k][2] if k in R else np.nan; hi = lambda R, k: R[k][3] if k in R else np.nan
    if "again" not in active: return SAY[0]
    if not (lo(I, f"O|U|{who}") > M.LIMIT and lo(I, f"M|U|{who}") > M.LIMIT): return SAY[1]
    if hi(D, f"M left|narrow|U|{who}") < M.LIMIT: return SAY[2]
    left = all(lo(D, f"{q} left|wide|U|{who}") > M.LIMIT for q in "MO")
    texts = all(lo(W, f"{c}|{who}") > M.LIMIT for c in ("drought, used", "drought, used, time fixed"))
    again = lo(I, f"repeat of the rating|U|{who}") > 0
    used = M.number_used(I, who) if who != "mean" else True
    return SAY[4] if left and texts and again and used else SAY[3]


def verdicts(I, W, D, active, sequence, strongest=True):
    """every model and the plural, for the confirmatory stage only.  A verdict needs a passed test `again`; not active, not reached or a cell too small: not examined, with the reason.  The plural needs a passed test `again`, the verdict for the mean and the same verdict for at least two models"""
    status = dict((i, s) for i, _, s in sequence)["again"]; who = [m for m in M.MODELS if f"M|U|{m}" in I or "again" not in active]
    if status != "passed":                             # every model and the plural get the same words, whatever their own numbers are
        return {m: NOT if status == "not passed" else f"{SAY[0]}: {status}" for m in [*who, "plural"]}
    r = {m: verdict(I, W, D, active, m) for m in who}; v = verdict(I, W, D, active, "mean")
    if v == SAY[4] and not (sum(x == SAY[4] for x in r.values()) >= 2): v = SAY[3]
    r = dict(r, plural=v)
    return r if strongest else {k: SAY[3] if x == SAY[4] else x for k, x in r.items()}          # the new protocol gives up the strongest words


# ---------------------------------------------------------------- the same text beside three values of one number
def probe(P, w=None):
    """P: z (weeks x 3: half, same, double), t, f = {model: weeks x 3 x answers}, f0 = {model: weeks x 3}, w.  Every answer is classified alone.
    slope: change of the answer from the smallest to the largest value, per unit of the change of the number; the same for the number without a text"""
    w = P["w"] if w is None else w; r = {}
    for m in P["f"]:
        f, f0, z, t = P["f"][m], P["f0"][m], P["z"], P["t"][m]; span = z[:, 2] - z[:, 0]
        mean = lambda v: (lambda ok: M.middle([M.ratio(w[ok].T @ v[ok], w[ok].sum(0))]))(np.isfinite(v))
        r[f"slope beside the text|{m}"], r[f"slope, number alone|{m}"] = mean((f[:, 2].mean(1) - f[:, 0].mean(1)) / span), mean((f0[:, 2] - f0[:, 0]) / span)
        cl = np.stack([classify(f[:, :, i], t[:, None], z, f0) for i in range(f.shape[2])], 2); flat = cl.reshape(len(z), -1)
        for c in CLASSES: r[f"answers: {c}, %|{m}"] = mean(100 * (flat == c).mean(1))
        first = cl[:, :, 0]; has = lambda c: (first == c).any(1); every = lambda c: (first == c).all(1); up = (np.diff(f[:, :, 0], axis=1) > 0).all(1)
        kinds = {"always the text": every("text"), "always the number": every("number"), "jumps between the ends": has("text") & has("number") & np.isin(first, ONE).all(1), "between at every value and rising": every("between") & up}
        for n, v in kinds.items(): r[f"weeks: {n}, %|{m}"] = mean(100.0 * v)
        r[f"weeks: other or not clear, %|{m}"] = mean(100.0 * ~np.any(list(kinds.values()), 0))
    for q in dict.fromkeys(k.rsplit("|", 1)[0] for k in r): r[f"{q}|mean"] = M.middle([r[f"{q}|{m}"] for m in P["f"]])
    return r
