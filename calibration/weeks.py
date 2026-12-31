"""Curves behind the three numbers, learned on random weeks without any report: stations of CoCoRaHS in the 48 states, 2014-2018.

    python weeks.py fetch geo=DIRECTORY raw=DIRECTORY     geo: ghcnd-stations.txt and ghcnd-inventory.txt of NOAA; raw: where the downloaded files go; writes weeks.csv
    python weeks.py fit [all]                             N, C and U from weeks.csv, compared with curves.json and with ../study/curve-u.csv

Gauge: sum of seven complete daily readings of the mornings d-6 to d.  Numbers of the week: NASA POWER, daily, UTC, half of day d-7, days d-6 to d-1, half of day d.
Usual sum: mean of all seven-day sums of 2001-2018 that end within 15 days of the same day of the year; sums that end less than half a year from the week itself are left out.
U(n) = E[y exp(-lam y) | N = n] / E[exp(-lam y) | N = n], y = ln(1 + mm) of the gauge, Gaussian window of 0.1 on ln(1 + N), centred so that lam = 0 gives N.

The curves of the study were fitted on 15,046 weeks at 1,353 stations.  The daily values of the 18 stations in MISSED could not be downloaded at the time.  They are left out here as well, so that the
curves come out the same; with the word all they are used, and the last line of `fit` shows how much the numbers would change.
"""
import csv, datetime as dt, io, json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
POWER = "https://power.larc.nasa.gov/api/temporal/daily/point?parameters=IMERG_PRECTOT,PRECTOTCORR&community=AG&longitude={lo}&latitude={la}&start=20010101&end=20201231&format=JSON&time-standard=UTC"
NOAA = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"
OUTSIDE = {"AK", "HI", "PR", "VI", "GU", "AS", "MP", "UM", "PI", "DC"}
MISSED = {"US1MTCT0003", "US1MTDW0002", "US1MTGV0003", "US1MTLK0010", "US1MTMH0007", "US1MTMH0016", "US1MTMH0019", "US1MTMH0021", "US1MTMS0018", "US1MTPK0010", "US1MTPR0007", "US1MTRB0008",
          "US1WVDD0003", "US1WVJC0003", "US1WVKN0021", "US1WVMS0001", "US1WVPN0001", "US1WVRL0006"}
STATIONS, WEEKS, LAM, WINDOW = 32, 12, .52, .1
DAY, D0 = dt.timedelta(1), dt.date(2001, 1, 1)
N18 = (dt.date(2018, 12, 31) - D0).days + 1
DOY = np.array([dt.date(2000, t.month, t.day).timetuple().tm_yday - 1 for t in (D0 + i * DAY for i in range(N18))])
L = np.log1p


def get(url, f):
    err = None
    for a in range(4):
        if f.exists():
            return f.read_bytes()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=120) as r:
                b = r.read()
            f.write_bytes(b)
            return b
        except Exception as e:
            err = e
            time.sleep(4 * (a + 1))
    raise RuntimeError(f"{f.name}: {err}")


def stations(geo):
    """up to 32 random stations of every state with readings from 2014 to 2018"""
    years = {l[:11]: (int(l[36:40]), int(l[41:45])) for l in (geo / "ghcnd-inventory.txt").open(encoding="latin1") if l[:3] == "US1" and l[31:35] == "PRCP"}
    by = {}
    for l in (geo / "ghcnd-stations.txt").open(encoding="latin1"):
        k, st = l[:11], l[38:40].strip()
        if k in years and years[k][0] <= 2014 and years[k][1] >= 2018 and st and st not in OUTSIDE:
            by.setdefault(st, []).append((k, float(l[12:20]), float(l[21:30])))
    rng = random.Random(1)
    return [(st, *x) for st in sorted(by) for x in rng.sample(sorted(by[st]), min(STATIONS, len(by[st])))]


def station_weeks(s, raw):
    st, k, la, lo = s
    P = {}
    for x in csv.DictReader(io.StringIO(get(NOAA.format(k), raw / "gauge" / f"{k}.csv").decode("utf8"))):
        if x["ELEMENT"] == "PRCP" and "20131220" <= x["DATE"] <= "20181231" and not x["Q_FLAG"]:
            P[dt.date(int(x["DATE"][:4]), int(x["DATE"][4:6]), int(x["DATE"][6:8]))] = int(x["DATA_VALUE"]) / 10
    days = [d for d in P if d >= dt.date(2014, 1, 8) and all(d - i * DAY in P for i in range(7))]
    random.Random(k).shuffle(days)
    pick = []
    for d in days:
        if len(pick) < WEEKS and all(abs((d - e).days) >= 14 for e in pick):
            pick.append(d)
    if not pick:
        return []
    place = f"{la:.1f}_{lo:.1f}"
    q = json.loads(get(POWER.format(la=f"{la:.1f}", lo=f"{lo:.1f}"), raw / "power" / f"{place}.json"))["properties"]["parameter"]
    X = [np.array(list(q[v].values())[:N18], float) for v in ("IMERG_PRECTOT", "PRECTOTCORR")]
    S = []
    for x in X:
        s7 = np.convolve(np.where(x < 0, np.nan, x), np.ones(7))[:N18]
        s7[:6] = np.nan
        S.append(s7)
    out = []
    for e in sorted(pick):
        i = (e - D0).days
        week = [x[i] / 2 + x[i - 6:i].sum() + x[i - 7] / 2 if min(x[i - 7:i + 1]) >= 0 else -1 for x in X]
        season = np.isin(DOY, (DOY[i] + np.arange(-15, 16)) % 366) & (np.abs(np.arange(N18) - i) >= 183)
        out.append([st, k, place, e.isoformat(), round(sum(P[e - j * DAY] for j in range(7)), 1), *(round(float(v), 2) for v in week), *(round(float(np.nanmean(s7[season])), 2) for s7 in S)])
    return out


def fetch(geo, raw):
    for x in ("gauge", "power"):
        (raw / x).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        R = [r for part in ex.map(lambda s: station_weeks(s, raw), stations(geo)) for r in part]
    with (HERE / "weeks.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow("state,station,place,date,mm,imerg,merra,usual_imerg,usual_merra".split(","))
        w.writerows(R)
    print(len(R), "weeks,", len({r[1] for r in R}), "stations")


week = lambda s, h: np.c_[np.ones(len(s)), s, h, s * s, h * h, s * h]
usual = lambda m: np.c_[np.ones(len(m)), m, m * m]


def fit(every=False):
    R = [r for r in csv.DictReader((HERE / "weeks.csv").open(encoding="utf8")) if float(r["imerg"]) >= 0 and float(r["merra"]) >= 0 and (every or r["station"] not in MISSED)]
    y, s, h = (L(np.array([float(r[k]) for r in R])) for k in ("mm", "imerg", "merra"))
    m = L(np.array([(float(r["usual_imerg"]) + float(r["usual_merra"])) / 2 for r in R]))
    a, b = (np.linalg.lstsq(X, y, rcond=None)[0] for X in (week(s, h), usual(m)))
    old = json.loads((HERE / "curves.json").read_text())
    print(len(R), "weeks")
    for name, v, w in (("N", a, old["week"]), ("C", b, old["usual"])):
        print(name, " ".join(f"{q:+.6f}" for q in v), "| largest gap from curves.json", f"{np.abs(v - np.array(w)).max():.1e}")
    n = np.clip(week(s, h) @ np.array(old["week"]), 0, None)
    for name, X, v, w in (("N", week(s, h), a, old["week"]), ("C", usual(m), b, old["usual"])):
        d = np.abs(np.expm1(np.clip(X @ v, 0, None)) - np.expm1(np.clip(X @ np.array(w), 0, None)))
        print(f"{name}, change of the number itself in mm: mean {d.mean():.3f}, 99 of 100 weeks below {np.quantile(d, .99):.2f}, largest {d.max():.2f}")
    x = np.round(np.arange(0, 4.6001, .05), 2)
    K = np.exp(-.5 * ((x[:, None] - n[None]) / WINDOW) ** 2)
    e = np.exp(-LAM * y)
    u = (K @ (y * e)) / (K @ e) - (K @ y) / K.sum(1) + x
    u = np.minimum(np.maximum.accumulate(np.clip(u, 0, None)), x)
    c = np.array([[float(r["log_n"]), float(r["log_u"])] for r in csv.DictReader((HERE.parent / "study" / "curve-u.csv").open())])
    print("U, largest gap from curve-u.csv", f"{np.abs(np.interp(c[:, 0], x, u) - c[:, 1]).max():.1e}")


if __name__ == "__main__":
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if "fetch" in sys.argv:
        fetch(Path(opt["geo"]), Path(opt["raw"]))
    if "fit" in sys.argv:
        fit("all" in sys.argv)
