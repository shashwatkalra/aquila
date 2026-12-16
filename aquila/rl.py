import numpy as np

from . import detect


class Grid:

    def __init__(self, lo, hi, nb):
        self.lo = np.atleast_1d(np.asarray(lo, float))
        self.hi = np.atleast_1d(np.asarray(hi, float))
        self.nb = np.atleast_1d(np.asarray(nb, int))
        self.n_states = int(np.prod(self.nb))

    def index(self, f):
        w = (self.hi - self.lo) / self.nb
        i = np.floor((f - self.lo) / w)
        i = np.clip(np.nan_to_num(i, nan=0.0, neginf=0.0, posinf=1e9), 0, self.nb - 1).astype(np.int64)
        flat = i[:, 0]
        for d in range(1, f.shape[1]):
            flat = flat * self.nb[d] + i[:, d]
        return flat

    def centers(self, d):
        w = (self.hi[d] - self.lo[d]) / self.nb[d]
        return self.lo[d] + w * (np.arange(self.nb[d]) + 0.5)


class Posterior:

    def __init__(self, mu, rho, lo=-6.0, hi=10.0, nb=64):
        self.mu, self.rho = mu, rho
        self.grid = Grid(lo, hi, nb)

    def init(self, n):
        return np.full((n, 1), -np.inf)

    def step(self, f, x):
        lo = np.logaddexp(f[:, 0], np.log(self.rho)) - np.log1p(-self.rho)
        return (lo + detect.llr(x, self.mu))[:, None]

    def path(self, x):
        return detect.shiryaev(x, self.mu, self.rho)[:, :, None]


class Belief2:

    def __init__(self, mus, pis, rho, lo=-6.0, hi=10.0, nb=32):
        self.mus, self.pis, self.rho = mus, pis, rho
        self.grid = Grid([lo, lo], [hi, hi], [nb, nb])

    def init(self, n):
        return np.full((n, 2), -np.inf)

    def step(self, f, x):
        ls = np.log1p(-self.rho)
        a = np.logaddexp(f[:, 0], np.log(self.rho * self.pis[0])) - ls + detect.llr(x, self.mus[0])
        b = np.logaddexp(f[:, 1], np.log(self.rho * self.pis[1])) - ls + detect.llr(x, self.mus[1])
        return np.stack([a, b], axis=1)

    def path(self, x):
        a, b = detect.mixture(x, self.mus, self.pis, self.rho)
        return np.stack([a, b], axis=2)


class Ewma2:

    def __init__(self, lams=(0.7, 0.95), lo=-3.0, hi=9.0, nb=24):
        self.lams = np.asarray(lams)
        self.sd = np.sqrt((1 - self.lams) / (1 + self.lams))
        self.grid = Grid([lo, lo], [hi, hi], [nb, nb])

    def init(self, n):
        return np.zeros((n, 2))

    def step(self, f, x):
        e = f * self.sd
        e = self.lams * e + (1 - self.lams) * x[:, None]
        return e / self.sd

    def path(self, x):
        return np.stack([detect.ewma(x, l) for l in self.lams], axis=2)


class NormWindow:
    uses_y = True
    cuts = -2.0 * np.log([0.75, 0.5, 0.25])

    def __init__(self, window=4):
        self.window = window
        self.grid = Grid([0.0] * window, [4.0] * window, [4] * window)

    def level(self, x, y):
        return np.searchsorted(self.cuts, x * x + y * y).astype(float)

    def init(self, n):
        return np.zeros((n, self.window))

    def step(self, f, x, y):
        return np.concatenate([f[:, 1:], self.level(x, y)[:, None]], axis=1)

    def path(self, x, y):
        q = self.level(x, y)
        n, H = q.shape
        pad = np.concatenate([np.zeros((n, self.window - 1)), q], axis=1)
        return np.stack([pad[:, i:i + H] for i in range(self.window)], axis=2)


def train(feat, c, rho, mus, pis, seed, n_env=2048, n_steps=8000, tail=40,
          power=0.7, damage=False):
    rng = np.random.default_rng(seed)
    nS = feat.grid.n_states
    Qs = np.ones(nS)
    Qc = np.zeros(nS)
    N = np.zeros(nS)
    mus = np.asarray(mus, float)
    pis = np.asarray(pis, float)

    def draw(m):
        return rng.geometric(rho, m), mus[rng.choice(len(mus), m, p=pis)]

    tau, mu = draw(n_env)
    k = np.zeros(n_env, dtype=np.int64)
    f = feat.init(n_env)
    s = feat.grid.index(f)
    for _ in range(n_steps):
        post = tau <= k
        stop_t = (~post).astype(float)
        k = k + 1
        x = rng.standard_normal(n_env) + mu * (tau <= k)
        if getattr(feat, "uses_y", False):
            f = feat.step(f, x, rng.standard_normal(n_env))
        else:
            f = feat.step(f, x)
        s1 = feat.grid.index(f)
        cost = c * mu * mu if damage else c
        cont_t = cost * post + np.minimum(Qs[s1], Qc[s1])
        cnt = np.bincount(s, minlength=nS)
        m = cnt > 0
        N[m] += cnt[m]
        Qs[m] += (np.bincount(s, stop_t, nS)[m] - cnt[m] * Qs[m]) / N[m]
        beta = np.minimum(1.0, cnt[m] / N[m] ** power)
        Qc[m] += beta * (np.bincount(s, cont_t, nS)[m] / cnt[m] - Qc[m])
        s = s1
        done = k > tau + tail
        if done.any():
            nd = int(done.sum())
            tau[done], mu[done] = draw(nd)
            k[done] = 0
            f[done] = feat.init(nd)
            s[done] = feat.grid.index(f[done])
    return Qs, Qc, N


def train_egreedy(feat, c, rho, mus, pis, seed, eps=0.1, n_env=2048, n_steps=8000,
                  tail=40, power=0.7):
    rng = np.random.default_rng(seed)
    nS = feat.grid.n_states
    Qs = np.ones(nS)
    Qc = np.zeros(nS)
    Ns = np.zeros(nS)
    Nc = np.zeros(nS)
    mus = np.asarray(mus, float)
    pis = np.asarray(pis, float)

    def draw(m):
        return rng.geometric(rho, m), mus[rng.choice(len(mus), m, p=pis)]

    tau, mu = draw(n_env)
    k = np.zeros(n_env, dtype=np.int64)
    f = feat.init(n_env)
    s = feat.grid.index(f)
    for _ in range(n_steps):
        post = tau <= k
        explore = rng.random(n_env) < eps
        stop = np.where(explore, rng.random(n_env) < 0.5, Qs[s] < Qc[s])
        ss = s[stop]
        cnt = np.bincount(ss, minlength=nS)
        m = cnt > 0
        Ns[m] += cnt[m]
        Qs[m] += (np.bincount(ss, (~post[stop]).astype(float), nS)[m] - cnt[m] * Qs[m]) / Ns[m]
        k = k + 1
        x = rng.standard_normal(n_env) + mu * (tau <= k)
        if getattr(feat, "uses_y", False):
            f = feat.step(f, x, rng.standard_normal(n_env))
        else:
            f = feat.step(f, x)
        s1 = feat.grid.index(f)
        go = ~stop
        sc = s[go]
        tgt = c * post[go] + np.minimum(Qs[s1[go]], Qc[s1[go]])
        cnt = np.bincount(sc, minlength=nS)
        m = cnt > 0
        Nc[m] += cnt[m]
        beta = np.minimum(1.0, cnt[m] / Nc[m] ** power)
        Qc[m] += beta * (np.bincount(sc, tgt, nS)[m] / cnt[m] - Qc[m])
        s = s1
        done = stop | (k > tau + tail)
        if done.any():
            nd = int(done.sum())
            tau[done], mu[done] = draw(nd)
            k[done] = 0
            f[done] = feat.init(nd)
            s[done] = feat.grid.index(f[done])
    return Qs, Qc, Ns + Nc


def policy(Qs, Qc, N):
    return (Qs < Qc) & (N > 0)


def alarm_times(feat, pol, x, y=None):
    F = feat.path(x) if y is None else feat.path(x, y)
    n, H, d = F.shape
    s = feat.grid.index(F.reshape(n * H, d)).reshape(n, H)
    return detect.first_alarm(pol[s])
