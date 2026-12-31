"""Numbers shown to the models, in millimetres.  Every function takes and gives mm; the curves work on ln(1 + mm).

week   N  satellite and weather model of the seven days, one curve for the whole country, random weeks of 2014-2018
usual  C  mean of all seven-day sums of 2001-2018 that end within 15 days of the same day of the year, own curve; nothing about the week itself
used   U  N after the code has used this report once: the chance of such a report falls by exp(-0.52) with every unit of ln(1 + mm).  Only for reports of the main group
"""
import csv
from pathlib import Path
import numpy as np

WEEK = (-0.153085, 0.103381, 0.71724, -0.022283, -0.042454, 0.120015)
WEEK_MEDIAN = (-0.000076, 1.116986, -0.027599)
USUAL = (-0.114693, 0.509478, 0.106402)
L, E = np.log1p, np.expm1


def shown(log_value):
    """not below zero, rounded to 0.1 mm; this value goes into the question and into every formula"""
    return np.round(E(np.clip(log_value, 0, None)), 1)


def week(satellite, weather_model):
    s, h = L(np.asarray(satellite, float)), L(np.asarray(weather_model, float))
    b = WEEK
    return shown(b[0] + b[1] * s + b[2] * h + b[3] * s ** 2 + b[4] * h ** 2 + b[5] * s * h)


def week_median(n):
    """for errors in mm: the mean absolute error is smallest at the median"""
    m, b = L(np.asarray(n, float)), WEEK_MEDIAN
    return E(np.clip(b[0] + b[1] * m + b[2] * m ** 2, 0, None))


def usual(mean_sum):
    m, b = L(np.asarray(mean_sum, float)), USUAL
    return shown(b[0] + b[1] * m + b[2] * m ** 2)


def _curve():
    r = list(csv.DictReader((Path(__file__).parent / "curve-u.csv").open()))
    return np.array([float(x["log_n"]) for x in r]), np.array([float(x["log_u"]) for x in r])


def used(n):
    x, u = _curve()
    return shown(np.interp(L(np.asarray(n, float)), x, u))


def merge(number, report, weight):
    """rule of V6a and V6c: weighted mean on the log scale"""
    return np.round(E((1 - weight) * L(np.asarray(number, float)) + weight * L(np.asarray(report, float))), 1)


def fraction(change, number, answer):
    """number plus a fraction of the change made by the model, on the log scale"""
    return E(np.clip(L(number) + change * (L(answer) - L(number)), 0, None))


CHECK_WEEK = {(0, 0): 0.0, (1, 1): 0.6, (5, 5): 3.5, (10, 10): 7.4, (20, 20): 16.4, (20, 5): 4.8, (5, 20): 10.1, (40, 40): 37.7}
CHECK_USUAL = {5: 2.1, 10: 4.6, 15: 7.3, 20: 10.3, 25: 13.5, 30: 17.0}
CHECK_USED = {0: 0.0, 1: 0.7, 2: 1.2, 5: 3.0, 10: 6.3, 20: 14.8, 40: 35.3}
