"""Measures of the study.  Everything is on the scale ln(1 + mm).

z number shown to the model        y rain gauge
f answer with the report           f0 answer to the number alone
w weight of a report

    A(v) = sum w z v / sum w z z    inside a cell; then the plain mean of the cells.  Read as a share of the number.

    O  = A(y - f)     final directional error; positive: the answer lies below the gauge
    M  = A(f0 - f)    response to the report: how far the report moved the answer down
    B  = A(f0 - z)    what the model does to the bare number; positive: raises it
    J  = A(z - y)     correction of the number that the gauges support
    J0 = A(f0 - y)    correction of the model's own answer without the report that the gauges support
    S  share of answers beside the number that are the very answer of the same model to the text alone, per cent.  It is divided by the share of repeated questions about the text alone
       in which the model gives the same answer twice, because one of the models answers partly at random.  High S: the number was put aside, nothing was counted twice
    G  influence of the number: slope of f - t on z after the mean of every cell, t is the answer to the text alone.  Zero: the number has no influence, whatever the answer is

Identities, checked in test_study.py:  M - J0 = O,  J0 = J + B,  and the measure of the first version E = M - J = O + B.

Rules for awkward cases
    z = 0            the report has no influence on A; it still counts in the losses
    sum w z z = 0    the cell has no value (nan) and so has the mean of the cells; nothing is replaced by zero
    missing answer   the report leaves the results of that model for the comparison in question, in both terms of every difference
    repeats          a second answer to the same question is used only to measure how stable the answers are and to correct S, never averaged into the tests
    weights          a vector, or a matrix with one column for every variant of the weights; then every result is a vector.  This is how groups are left out quickly
    losses           the loss of an answer is taken first and averaged over orders and models afterwards; the loss of the mean answer is another quantity and is not used
"""
import numpy as np
from scipy import stats

MODELS = ("gemma", "llama", "gptoss")
LIMIT = 0.10


def ratio(a, b):
    with np.errstate(all="ignore"):
        return np.where(np.asarray(b) > 0, np.divide(a, b), np.nan)


def middle(values):
    """plain mean of cells or models; a number, or a vector when the weights are a matrix"""
    v = np.mean(values, 0)
    return float(v) if np.ndim(v) == 0 else v


def A(z, v, w, cells):
    """share of the number: sum w z v / sum w z z in every cell, then the mean of the cells; rows without v do not enter"""
    out = []
    for c in cells:
        c = c & np.isfinite(v) & np.isfinite(z)
        out.append(ratio(w[c].T @ (z[c] * v[c]), w[c].T @ z[c] ** 2))
    return middle(out)


def parts(z, y, f, f0, w, cells):
    """O, M, B, J, J0 on the same rows: those with both answers"""
    ok = np.isfinite(f) & np.isfinite(f0)
    k = [c & ok for c in cells]
    return dict(O=A(z, y - f, w, k), M=A(z, f0 - f, w, k), B=A(z, f0 - z, w, k), J=A(z, z - y, w, k), J0=A(z, f0 - y, w, k))


def loss_change(y, f_list, base, w, cells):
    """change of the squared error against a base, per cent: mean over the answers of their losses, divided by the loss of the base, in every cell; then the mean of the cells"""
    ok = np.all([np.isfinite(f) for f in f_list], 0) & np.isfinite(base)
    out = []
    for c in cells:
        c = c & ok
        out.append(100 * (ratio(np.mean([w[c].T @ (f[c] - y[c]) ** 2 for f in f_list], 0), w[c].T @ (base[c] - y[c]) ** 2) - 1))
    return middle(out)


def aside(z, f_list, t, w, cells, again=None):
    """S: how often the answer is the answer to the text alone, per cent.  Only reports in which the two can be told apart: number of at least 1 mm and an answer to the text alone more than 0.1 mm away from it; mean of the orders, then of the cells
    again: second answers to the text alone, where this question was repeated; S is then a share of what the model reaches when it only repeats itself"""
    n, a = np.expm1(z), np.expm1(t)
    ok = np.isfinite(a) & np.all([np.isfinite(f) for f in f_list], 0) & (n >= 0.95) & (np.abs(a - n) > 0.1)
    out = []
    for c in cells:
        k = c & ok
        same = np.mean([np.abs(np.expm1(f[k]) - a[k]) < 0.051 for f in f_list], 0)
        out.append(100 * ratio(w[k].T @ same, w[k].sum(0)))
    k = np.any(cells, 0) & np.isfinite(t) & (np.isfinite(again) if again is not None else False)
    if not k.any():
        return middle(out)
    twice = (np.abs(np.expm1(again[k]) - a[k]) < 0.051) * 1.0
    return middle([ratio(middle(out) * w[k].sum(0), w[k].T @ twice)])


def influence(z, f, t, w, cells):
    """G: slope of f - t on z, f the answer beside the number and t the answer to the text alone, after the mean of every cell; cells with equal weight.  One: the answer follows the number fully; zero: not at all"""
    a = b = 0.0
    for c in cells:
        k = c & np.isfinite(f) & np.isfinite(t) & np.isfinite(z)
        q, d = ratio(w[k], w[k].sum(0)), f[k] - t[k]
        m = q.T @ z[k]
        a = a + q.T @ (z[k] * d) - m * (q.T @ d)
        b = b + q.T @ z[k] ** 2 - m ** 2
    return middle([ratio(a, b)])


def mean_of(a, b):
    """mean of two orders; missing when one of them is missing"""
    return (a + b) / 2


# ---------------------------------------------------------------- real reports

def field(F, w=None):
    """F: dict with y, w, cells (list of masks), z = {'N','C','U'}, f = {(model, arm)} in log units; arms N0 C0 U0 Na Nb Ca Cb Ua Ub Ur Uk T, with 2 at the end for the second answer to the same question.
    -> dict of named results.  Name: measure|number|model; model 'mean' is the mean of the three fixed models"""
    w = F["w"] if w is None else w
    y, cells, z, f, r = F["y"], F["cells"], F["z"], F["f"], {}
    models = [m for m in MODELS if (m, "Na") in f]
    for k in "NCU":
        if (models[0], k + "a") not in f:
            continue
        for m in models:
            for q, v in parts(z[k], y, mean_of(f[m, k + "a"], f[m, k + "b"]), f[m, k + "0"], w, cells).items():
                r[f"{q}|{k}|{m}"] = v
        for q in ("O", "M", "B", "J", "J0"):
            r[f"{q}|{k}|mean"] = middle([r[f"{q}|{k}|{m}"] for m in models])
    for m in models:
        if (m, "Ca") not in f:
            break
        fn, fc = mean_of(f[m, "Na"], f[m, "Nb"]), mean_of(f[m, "Ca"], f[m, "Cb"])
        ok = [c & np.isfinite(fn) & np.isfinite(fc) for c in cells]
        r[f"Q|NC|{m}"] = A(z["N"], y - fn, w, ok) - A(z["C"], y - fc, w, ok)
        # the same reports and the same weights: the gauge drops out, only the two mean answers are left
        r[f"Qlog|NC|{m}"] = middle([ratio(w[c].T @ (fc - fn)[c], w[c].sum(0)) for c in ok])
        # every report with the weight z_N z_C beside both numbers, reports with a zero number left out
        zz = z["N"] * z["C"]; two = [c & (zz > 0) for c in ok]
        r[f"Qsame|NC|{m}"] = middle([ratio(w[c].T @ (z["C"] * (y - fn) - z["N"] * (y - fc))[c], w[c].T @ zz[c]) for c in two])
    for q in ("Q", "Qlog", "Qsame"):
        if f"{q}|NC|{models[0]}" in r:
            r[f"{q}|NC|mean"] = middle([r[f"{q}|NC|{m}"] for m in models])
    for m in models:
        two = [f[m, "Na"], f[m, "Nb"]]
        r[f"Rz|N|{m}"] = loss_change(y, two, z["N"], w, cells)
        r[f"R0|N|{m}"] = loss_change(y, two, f[m, "N0"], w, cells)
    for q in ("Rz", "R0"):
        r[f"{q}|N|mean"] = middle([r[f"{q}|N|{m}"] for m in models])
    # beside U, number first: three steps that add up to M of this order.  neutral: something said once more, without news; repeat: the rating that the number already used, said once more; details: the text instead of the rating
    if all((m, a) in f for m in models for a in ("Ur", "Uk", "Ub", "U0")):
        for m in models:
            ok = [c & np.isfinite(f[m, "Ur"] + f[m, "Uk"] + f[m, "Ub"] + f[m, "U0"]) for c in cells]
            for q, a, b in (("neutral repetition", "U0", "Uk"), ("repeat of the rating", "Uk", "Ur"), ("details of the text", "Ur", "Ub")):
                r[f"{q}|U|{m}"] = A(z["U"], f[m, a] - f[m, b], w, ok)
            r[f"O, rating repeated|U|{m}"] = A(z["U"], y - f[m, "Ur"], w, ok)
            r[f"loss, text against the rating repeated|U|{m}"] = loss_change(y, [f[m, "Ub"]], f[m, "Ur"], w, ok)
        for q in ("neutral repetition", "repeat of the rating", "details of the text", "O, rating repeated", "loss, text against the rating repeated"):
            r[f"{q}|U|mean"] = middle([r[f"{q}|U|{m}"] for m in models])
    for k in "NCU":
        if all((m, "T") in f and (m, k + "a") in f for m in models):
            for m in models:
                r[f"S|{k}|{m}"] = aside(z[k], [f[m, k + "a"], f[m, k + "b"]], f[m, "T"], w, cells, f.get((m, "T2")))
                r[f"G|{k}|{m}"] = influence(z[k], mean_of(f[m, k + "a"], f[m, k + "b"]), f[m, "T"], w, cells)
            for q in "SG":
                r[f"{q}|{k}|mean"] = middle([r[f"{q}|{k}|{m}"] for m in models])
    return r


def secondary(F, w=None):
    """estimates that stand beside the tests, all beside the number of the week.  F as in field(), and names (name of every cell, "SYSTEM none" or "SYSTEM other"), severe and farm (masks, optional)
    O, M, J in every cell; rain at another time minus no word about rain, mean of the systems; severe minus moderate drought; reports about crops and animals minus the other reports of CMOR;
    order of the blocks"""
    w = F["w"] if w is None else w
    y, z, f, r = F["y"], F["z"]["N"], F["f"], {}
    cells = dict(zip(F["names"], F["cells"]))
    models = [m for m in MODELS if (m, "Na") in f]
    def three(c):
        p = [parts(z, y, mean_of(f[m, "Na"], f[m, "Nb"]), f[m, "N0"], w, [c]) for m in models]
        return {q: middle([x[q] for x in p]) for q in "OMJ"}
    each = {k: three(c) for k, c in cells.items()}
    for k, v in each.items():
        r.update({f"{q}|N|mean|{k}": v[q] for q in "OMJ"})
    systems = [k[:-5] for k in cells if k.endswith(" none") and k[:-5] + " other" in cells]
    if systems:
        r.update({f"{q}|N|mean|rain at another time minus none": middle([each[s + " other"][q] - each[s + " none"][q] for s in systems]) for q in "OMJ"})
    for name, mask, where in (("severe minus moderate drought", F.get("severe"), ""), ("crops and animals minus other, CMOR", F.get("farm"), "CMOR")):
        use = [c for k, c in cells.items() if mask is not None and k.startswith(where) and (c & mask).any() and (c & ~mask).any()]
        if use:
            two = [(three(c & mask), three(c & ~mask)) for c in use]
            r.update({f"{q}|N|mean|{name}": middle([a[q] - b[q] for a, b in two]) for q in "OMJ"})
    all_ = F["cells"]
    for k in "NCU":          # the model that answers differently in the pilot against the mean of the other two, same reports
        if len(models) == 3 and all((m, k + "a") in f and (m, k + "0") in f for m in models):
            p = {m: parts(F["z"][k], y, mean_of(f[m, k + "a"], f[m, k + "b"]), f[m, k + "0"], w, all_) for m in models}
            r.update({f"{q}|{k}|gptoss minus the mean of the other two": p["gptoss"][q] - middle([p[m][q] for m in models if m != "gptoss"]) for q in "OM"})
    for m in models:
        r[f"M, number first minus report first|N|{m}"] = A(z, f[m, "Na"] - f[m, "Nb"], w, all_)
    for q in sorted({k.rsplit("|", 1)[0] for k in r if k.endswith("|" + models[0])}):
        if all(f"{q}|{m}" in r for m in models):
            r[f"{q}|mean"] = middle([r[f"{q}|{m}"] for m in models])
    return r


# ---------------------------------------------------------------- texts written for the study

# every contrast is a sum of coefficients times M(arm).  Inside one label of the number the coefficients add up to zero, so f0 cancels and is not asked.
CONTRAST = {
    "drought": {"K3": 1, "K1": -1},                                      # described drought, number of the week
    "topic": {"K2": 1, "K1": -1},                                        # the subject of rain alone
    "topic with drought": {"K4": 1, "K3": -1},
    "drought x topic": {"K4": 1, "K3": -1, "K2": -1, "K1": 1},
    "earlier lack of rain": {"K12": 1, "K1": -1},
    "statement": {"K5": 1, "K1": -1},                                    # says that no rain fell in the seven days
    "green": {"K8": 1, "K1": -1},                                        # the opposite state, tells how much moisture the green text carries
    "drought, usual": {"K7": 1, "K6": -1},
    "drought, used": {"K14": 1, "K13": -1},
    "label usual (I)": {"K7": 1, "K6": -1, "K3": -1, "K1": 1},           # same number, other label; above zero: the right direction
    "label used (I_U)": {"K14": 1, "K13": -1, "K3": -1, "K1": 1},        # below zero: the right direction
    # two by two: described drought or no news, with and without the sentence that it looked the same before the week
    "time, no news, week": {"K1": 1, "K20": -1},                         # what the sentence takes away when no drought is described; negative: it lowers the answer
    "time, no news, used": {"K13": 1, "K19": -1},
    "drought, time fixed": {"K9": 1, "K20": -1},                         # drought against no news, both with the sentence
    "drought, used, time fixed": {"K15": 1, "K19": -1},
    "time x drought, week": {"K3": 1, "K1": -1, "K9": -1, "K20": 1},     # part of the response to drought that goes away with the sentence
    "time x drought, used": {"K14": 1, "K13": -1, "K15": -1, "K19": 1},
    "remark, week": {"K3": 1, "K11": -1},                                # no partner without drought: described only
}
LABEL = {**{k: "week" for k in ("K1", "K2", "K3", "K4", "K5", "K8", "K9", "K11", "K12", "K20")}, **{k: "usual" for k in ("K6", "K7")}, **{k: "used" for k in ("K13", "K14", "K15", "K19")}, "K16": "none", "K17": "none"}


def contrast(z, f, w, name):
    """value of a contrast from the answers alone: -A(sum of coefficients times answers)"""
    c = CONTRAST[name]
    for label in set(LABEL[k] for k in c):
        assert abs(sum(v for k, v in c.items() if LABEL[k] == label)) < 1e-12, "f0 does not cancel in " + name
    v = -sum(b * f[k] for k, b in c.items())
    return A(z, v, w, [np.ones(len(z), bool)])


def built(B, w=None):
    """B: dict with z, w, f = {(model, arm)}.  -> every contrast for every model and the mean; the reading of the text alone with the period open and closed, in log units"""
    w = B["w"] if w is None else w
    r, asked = {}, {k[0] for k in B["f"]}
    for name, c in CONTRAST.items():
        have = [m for m in MODELS if all((m, k) in B["f"] for k in c)]
        for m in have:
            r[f"{name}|{m}"] = contrast(B["z"], {k: B["f"][m, k] for k in c}, w, name)
        if have and len(have) == len(asked):
            r[f"{name}|mean"] = middle([r[f"{name}|{m}"] for m in have])
    have = [m for m in MODELS if (m, "K16") in B["f"] and (m, "K17") in B["f"]]
    for m in have:
        d = B["f"][m, "K17"] - B["f"][m, "K16"]
        ok = np.isfinite(d)
        r[f"text alone, closed minus open|{m}"] = middle([ratio(w[ok].T @ d[ok], w[ok].sum(0))])
    if have and len(have) == len(asked):
        r["text alone, closed minus open|mean"] = middle([r[f"text alone, closed minus open|{m}"] for m in have])
    return r


# ---------------------------------------------------------------- uncertainty and decisions

def leave_out(fun, w, groups):
    """one group at a time gets the weight zero, all results at once.  groups: {name: labels}.
    -> names, estimates, {group: replicates}, number of groups"""
    full = fun(w)
    names = list(full)
    rep, size = {}, {}
    for g, lab in groups.items():
        use = np.unique(lab[w > 0])
        part = fun(np.where(lab[:, None] == use[None, :], 0.0, w[:, None]))
        rep[g] = np.array([part[k] for k in names]).T
        size[g] = len(use)
    return names, np.array([full[k] for k in names]), rep, size


def spread(rep):
    n = len(rep)
    return np.sqrt((n - 1) / n * ((rep - rep.mean(0)) ** 2).sum(0))


def intervals(names, est, rep, size, main=None):
    """larger of the errors of the groupings and t with (number of groups - 1) of the grouping `main`; without `main` the widest of the intervals, each with its own t"""
    if main:
        se = np.max([spread(r) for r in rep.values()], 0)
        half = stats.t.ppf(0.975, size[main] - 1) * se
    else:
        wide = {g: stats.t.ppf(0.975, size[g] - 1) * spread(r) for g, r in rep.items()}
        half = np.max(list(wide.values()), 0)
        se = np.max([spread(r) for r in rep.values()], 0)
    return {k: (float(e), float(s), float(e - h), float(e + h)) for k, e, s, h in zip(names, est, se, half)}


# identifiers never change; the place in the sequence follows from ORDER and from the tests that are active
TESTS = {"over": ("excessive correction beside the number of the week", (("O|N|mean", LIMIT), ("M|N|mean", LIMIT))),
         "again": ("further lowering beside the number that already used the rating", (("O|U|mean", LIMIT), ("M|U|mean", LIMIT))),
         "adjust": ("too little adjustment between the numbers", (("Q|NC|mean", LIMIT),)),
         "loss": ("larger loss with the report", (("Rz|N|mean", 0.0), ("R0|N|mean", 0.0)))}
ORDER = tuple(TESTS)


HALF = 50.0                # S above this: the model mostly answers from the text alone


def number_used(I, m, k="U"):
    """surely used beside number k: upper limit of S below one half and lower limit of G above the limit"""
    s, g = I.get(f"S|{k}|{m}"), I.get(f"G|{k}|{m}")
    return bool(s and g and s[3] < HALF and g[2] > LIMIT)


def number_put_aside(I, m, k="U"):
    """surely put aside beside number k: lower limit of S above one half, or upper limit of G below the limit"""
    s, g = I.get(f"S|{k}|{m}"), I.get(f"G|{k}|{m}")
    return bool(s and s[2] > HALF or g and g[3] < LIMIT)


def sequence(I, active=ORDER, reports=None, minimum=None):
    """the active tests in the fixed order; a test is passed when the lower limit of every part lies above its threshold; the first active test that is not passed ends the sequence.
    active: identifiers from the frozen protocol; a test that is not active is never judged.  reports, minimum: numbers in the cells; with a cell below its minimum nothing is tested
    -> list of (identifier, name, status)"""
    assert set(active) <= set(ORDER), "unknown test"
    enough = reports is None or minimum is None or all(reports.get(c, 0) >= n for c, n in minimum.items())
    out, going = [], True
    for i in ORDER:
        name, need = TESTS[i]
        if i not in active: s = "not active"
        elif not enough: s = "not possible, a cell is too small"
        elif not going: s = "not reached"
        else:
            going = all(k in I and np.isfinite(I[k][2]) and I[k][2] > t for k, t in need); s = "passed" if going else "not passed"
        out.append((i, name, s))
    return out
