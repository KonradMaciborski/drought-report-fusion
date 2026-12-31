"""An invented world in which everything is known: rain, numbers, reports and the right answer.  Used only to test the program and to show what each kind of reader would produce.

    usual weather      c ~ normal(1.6, 0.6)
    the week           g = c - 0.3 + normal(0, 1.25);  gauge y = max(g, 0) on ln(1 + mm)
    instruments        s = g + normal(0, 0.65)
    number of the week z_N = E[y | s]          usual week  z_C = E[y | c]
    a report of drought is sent with a chance proportional to exp(-LAM y - KAP s): LAM is what the report tells about the rain, KAP what it shares with the instruments beyond the rain
    number U           z_U = E[y | s, report], the number after the report has been used once
"""
import numpy as np

LAM, KAP = 0.6, 0.25
MC, SC, DROP, SW, SE = 1.6, 0.6, -0.3, 1.25, 0.65
G = np.linspace(-9, 12, 2101)                                # grid of g for the integrals
Y = np.maximum(G, 0)


def tilted(mean, sd, lam):
    """E[y | g ~ normal(mean, sd), changed by exp(-lam y)]"""
    d = np.exp(-0.5 * ((G[None] - np.atleast_1d(mean)[:, None]) / sd) ** 2 - lam * Y[None])
    return (d * Y).sum(1) / d.sum(1)


# what is known about g after the instruments (s) or after the calendar (c)
_VG = SC ** 2 + SW ** 2
_K = _VG / (_VG + SE ** 2)
def from_s(s): return MC + DROP + _K * (np.asarray(s, float) - MC - DROP), np.sqrt(_VG * (1 - _K))
def from_c(c): return np.asarray(c, float) + DROP, SW


class Table:
    """for one number: from the value shown (log units) to the mean after a report of a given strength"""
    def __init__(self, kind):
        x = np.linspace(-6, 12, 721) if kind == "s" else np.linspace(-3, 6, 721)
        self.x, (self.mean, self.sd) = x, from_s(x) if kind == "s" else from_c(x)
        self.z0 = tilted(self.mean, self.sd, 0)
        self.cache = {}

    def number(self, x):
        """the number shown for a signal x of the instruments or of the calendar"""
        return np.interp(x, self.x, self.z0)

    def after(self, z, lam):
        if lam not in self.cache:
            self.cache[lam] = tilted(self.mean, self.sd, lam)
        return np.interp(z, self.z0, self.cache[lam])

    def back(self, z, lam):
        """the number before a report of strength lam was used"""
        if lam not in self.cache:
            self.cache[lam] = tilted(self.mean, self.sd, lam)
        return np.interp(z, self.cache[lam], self.z0)


WEEK, USUAL = Table("s"), Table("c")


def draw(n, seed=1, report=True):
    """n weeks; with report=True only weeks in which a report of drought was sent"""
    r = np.random.default_rng(seed)
    out = []
    while sum(len(o[0]) for o in out) < n:
        c = r.normal(MC, SC, 4 * n)
        g = c + DROP + r.normal(0, SW, 4 * n)
        s = g + r.normal(0, SE, 4 * n)
        y = np.maximum(g, 0)
        keep = r.random(4 * n) < np.exp(-LAM * y - KAP * np.maximum(s, -3) - 3 * KAP) if report else np.ones(4 * n, bool)
        out.append((c[keep], s[keep], y[keep]))
    c, s, y = (np.concatenate([o[i] for o in out])[:n] for i in range(3))
    zn = WEEK.number(s)
    return dict(y=y, N=zn, C=USUAL.number(c), U=WEEK.after(zn, LAM))


def right_strength(seed=5, n=60000):
    """the strength of the report that leaves no overshoot beside a usual week in this world"""
    D = draw(n, seed)
    grid = np.arange(0.3, 1.6, 0.05)
    o = [np.sum(D["C"] * (D["y"] - USUAL.after(D["C"], l))) for l in grid]
    return float(np.interp(0, o, grid))


LAM_C = round(right_strength(), 3)
