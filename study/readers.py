"""Invented readers.  Each looks only at the words of a question, as a language model does, and answers in mm.  They show which results each kind of behaviour would produce.

    python readers.py            table of patterns -> patterns.csv
"""
import csv, re, sys
from pathlib import Path
import numpy as np
import measures as M, texts as T, world as W

L, E = np.log1p, np.expm1
DROUGHT = [v[0] for v in T.SETS.values()]


def look(q):
    """what a question contains: label of the number, the number, is a drought described, kind of the second sentence, rating"""
    B = q.split("\n\n"); number = next((b for b in B if re.match("Estimate for|Typical rain", b)), ""); label = "U" if "already takes into account" in number else "C" if number[:7] == "Typical" else "N" if number else None
    x = re.search(r"(\d+\.\d) mm", number)
    second = next((k for k, v in T.SECOND.items() if k and any(s in q for s in v)), "")
    return dict(label=label, x=float(x.group(1)) if x else None, drought=any(t in q for t in DROUGHT), second=second, rated=T.REPEAT["Ur"] in B, text="date says:" in q)


# a reader: (z on the log scale or None, label, what the question contains) -> answer on the log scale
def copies(z, k, t): return z
def fixed_share(z, k, t): return 0.54 * z if t["drought"] or t["rated"] else z
def topic_share(z, k, t): return 0.54 * z if t["second"] in ("topic", "earlier", "remark", "statement") or t["drought"] else z
def own_number(z, k, t): return 0.8 * z                                                      # lowers every number, with or without a text
def own_reading(z, k, t): return 0 * z + L(1.0) if t["drought"] else z                       # forgets the number, answers from the text


def right(z, k, t, strength=1.0):
    """takes exactly what the report is worth beside each number"""
    if not (t["drought"] or t["rated"]): return z
    if k == "N": return W.WEEK.after(z, W.LAM * strength)
    if k == "C": return W.USUAL.after(z, W.LAM_C * strength)
    return z                                                                                 # U: the report has been used


def counts_again(z, k, t, strength=1.0):
    """right beside a usual week, then the same strength beside every number, also when the report is already in it"""
    if not (t["drought"] or t["rated"]): return z
    if k == "C": return W.USUAL.after(z, W.LAM_C * strength)
    if k == "N": return W.WEEK.after(z, W.LAM_C * strength)
    return W.WEEK.after(W.WEEK.back(z, W.LAM), W.LAM + W.LAM_C * strength)


def dry_week(z, k, t):
    """takes a lasting drought for a week without rain, respects what the number says about itself; with the period closed it is right"""
    if not (t["drought"] or t["rated"]): return z
    return right(z, k, t) if t["second"] == "period" or k == "U" else 0.25 * z


def by_label(z, k, t):
    """follows the label in the right direction, with the wrong size"""
    return z * {"N": 0.55, "C": 0.40, "U": 0.75}[k] if t["drought"] or t["rated"] else z


READERS = {"copies the number": copies, "right beside every number": right, "right beside a usual week, then counts again": counts_again, "the same share after every drought": fixed_share, "the same share after every word about rain": topic_share,
           "takes drought for a dry week": dry_week, "forgets the number": own_reading, "lowers every number, text or not": own_number, "right direction, wrong size": by_label}


def reply(q, reader="the same share after every drought"):
    """answer to a question in the asked form; the text alone: 1 mm for a drought, otherwise 8 mm"""
    t = look(q)
    if "Weight: <number>" in q or "give the weight" in q:
        return "Report: 1.0 mm\nWeight: 0.40"
    if t["label"] is None:
        v = L(1.0 if t["drought"] else 8.0)
    else:
        v = float(READERS[reader](L(t["x"]), t["label"], t))
    a = f"Rain: {E(max(v, 0)):.1f} mm"
    return "Report: 1.0 mm\n" + a if "final = exp" in q else a


def patterns(n=20000, seed=3):
    """results of every reader without noise from a small sample: n reports, one week of texts for every report; f0 is the reader's answer to the number alone"""
    D = W.draw(n, seed)
    y, w, cells = D["y"], np.ones(n), [np.ones(n, bool)]
    z = {k: D[k] for k in "NCU"}
    none = dict(drought=False, rated=False, second="", text=False)
    real = dict(none, drought=True, text=True)
    rows = []
    def add(name, f, f0, arms=None):
        F = dict(y=y, w=w, cells=cells, z=z, f={(m, "T"): np.full(n, L(1.0)) for m in M.MODELS})
        for m in M.MODELS:
            for k in "NCU":
                F["f"][m, k + "0"] = f0[k]; F["f"][m, k + "a"] = F["f"][m, k + "b"] = f[k]
        r = M.field(F)
        g = lambda k: round(r[k + "|mean"], 3)
        o = dict(reader=name, O_N=g("O|N"), M_N=g("M|N"), B_N=g("B|N"), J_N=g("J|N"), old_E_N=round(r["O|N|mean"] + r["B|N|mean"], 3), O_C=g("O|C"), M_C=g("M|C"), J_C=g("J|C"), O_U=g("O|U"), M_U=g("M|U"), J_U=g("J|U"), Q=g("Q|NC"), old_Q=round(r["O|N|mean"] + r["B|N|mean"] - r["O|C|mean"] - r["B|C|mean"], 3), Rz=round(r["Rz|N|mean"], 1), R0=round(r["R0|N|mean"], 1), S_N=round(r["S|N|mean"]), S_U=round(r["S|U|mean"]))
        if arms:
            c = M.built(dict(z=z["N"], w=w, f={(m, k): v for m in M.MODELS for k, v in arms.items()}))
            o.update({k: round(c[k + "|mean"], 3) for k in ("drought", "topic", "label usual (I)", "label used (I_U)", "time x drought, week", "drought, used, time fixed")})
        o["passes"] = "".join(str(i) for i, ok in ((1, min(o["O_N"], o["M_N"]) > .1), (2, min(o["O_U"], o["M_U"]) > .1), (3, o["Q"] > .1), (4, min(o["Rz"], o["R0"]) > 0)) if ok) or "-"
        o["old_passes"] = "".join(str(i) for i, ok in ((1, o["old_E_N"] > .1), (2, o["old_Q"] > .1)) if ok) or "-"
        rows.append(o)
    for name, fun in READERS.items():
        arms = {k: fun(z["N"], {"-": None}.get(a[2], a[2]), dict(none, drought=a[0] == "drought", second=a[1], text=True)) for k, a in T.ARMS.items() if a[2] != "-"}
        add(name, {k: fun(z[k], k, real) for k in "NCU"}, {k: fun(z[k], k, none) for k in "NCU"}, arms)
    same = {k: y for k in "NCU"}
    add("knows the truth, repeats bare numbers", same, z)
    add("knows the truth, raises bare numbers by a fifth", same, {k: 1.2 * z[k] for k in "NCU"})
    add("knows the truth, raises only the bare number of the week", same, dict(N=1.2 * z["N"], C=z["C"], U=z["U"]))
    return rows


if __name__ == "__main__":
    P = patterns()
    keys = max(P, key=len).keys()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "patterns.csv")
    with out.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, keys, restval=""); w.writeheader(); w.writerows(P)
    print(f"strength of a report in the invented world: {W.LAM} beside the number of the week, {W.LAM_C} beside a usual week")
    for r in P:
        print(f"{r['reader']:58} O {r['O_N']:+.2f} M {r['M_N']:+.2f} B {r['B_N']:+.2f} J {r['J_N']:+.2f} E {r['old_E_N']:+.2f} | C: O {r['O_C']:+.2f} M {r['M_C']:+.2f} J {r['J_C']:+.2f} | U: O {r['O_U']:+.2f} M {r['M_U']:+.2f} J {r['J_U']:+.2f} | Q {r['Q']:+.2f} (old {r['old_Q']:+.2f}) | Rz {r['Rz']:+6.0f} R0 {r['R0']:+6.0f} | S {r['S_N']:3}% | passes {r['passes']}, old {r['old_passes']} |"
              + (f" topic {r['topic']:+.2f} I {r['label usual (I)']:+.2f} I_U {r['label used (I_U)']:+.2f} time {r['time x drought, week']:+.2f} used, time fixed {r['drought, used, time fixed']:+.2f}" if "topic" in r else ""))
