"""Reads the answers.  A value counts only in the asked form and in the asked unit; nothing is converted or guessed."""
import re

_N = r"(\d+(?:\.\d+)?)"
_MM = {k: re.compile(rf"{k}\s*:\s*{_N}\s*(?:(?:-|–|to)\s*{_N})?\s*mm\b", re.I) for k in ("Rain", "Report")}
_W = re.compile(rf"Weight\s*:\s*{_N}\s*(?=$|\n|[.;](?:\s|$))", re.I)


def clean(a):
    a = (a or "").replace("*", "").replace("<", "").replace(">", "")
    a = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", a)       # 1,250 -> 1250
    return re.sub(r"(?<=\d),(?=\d)", ".", a)            # 7,5 -> 7.5


def amount(a, label="Rain"):
    """last line of the form 'Rain: <number> mm'; of a range the middle; None when there is none"""
    x = _MM[label].findall(clean(a))
    if not x:
        return None
    lo, hi = x[-1]
    return float(lo) if not hi else (float(lo) + float(hi)) / 2


def weight(a):
    x = _W.findall(clean(a))
    return float(x[-1]) if x and 0 <= float(x[-1]) <= 1 else None


def read(arm, answer):
    """what is saved for an answer: V6a both amounts, V6b amount and weight, everything else one amount.  ok: all asked values are there"""
    if arm == "V6a":
        r = dict(report=amount(answer, "Report"), mm=amount(answer))
        return dict(r, ok=None not in r.values())
    if arm == "V6b":
        r = dict(report=amount(answer, "Report"), weight=weight(answer))
        return dict(r, ok=None not in r.values())
    v = amount(answer)
    return dict(mm=v, ok=v is not None)


CASES = [("Rain: 7.4 mm", "Rain", 7.4), ("**Rain:** 0 mm", "Rain", 0.0), ("Rain: 5-10 mm", "Rain", 7.5), ("Rain: 5 to 10 mm", "Rain", 7.5), ("I think.\nRain: 3 mm\nRain: 4 mm", "Rain", 4.0), ("Rain: 1,250 mm", "Rain", 1250.0), ("Rain: 7,5 mm", "Rain", 7.5),
         ("Rain: 0.5 inches", "Rain", None), ("Rain: 12", "Rain", None), ("Rain: -3 mm", "Rain", None), ("no idea", "Rain", None), ("", "Rain", None), ("Report: 0 mm\nRain: 5.8 mm", "Report", 0.0), ("Report: 0 mm\nRain: 5.8 mm", "Rain", 5.8),
         ("Report: 2 mm\nWeight: 0.3", "Weight", 0.3), ("Report: 2 mm\nWeight: 30%", "Weight", None), ("Weight: 1.4", "Weight", None), ("Weight: 0.25.", "Weight", 0.25), ("Rain: <7> mm", "Rain", 7.0)]
