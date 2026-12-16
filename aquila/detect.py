import numpy as np


def llr(x, mu):
    return mu * x - 0.5 * mu * mu


def shiryaev(x, mu, rho):
    n, H = x.shape
    out = np.empty((n, H))
    lo = np.full(n, -np.inf)
    lr, ls = np.log(rho), np.log1p(-rho)
    for k in range(H):
        lo = np.logaddexp(lo, lr) - ls + llr(x[:, k], mu)
        out[:, k] = lo
    return out


def mixture(x, mus, pis, rho):
    n, H = x.shape
    a = np.empty((n, H))
    b = np.empty((n, H))
    la = np.full(n, -np.inf)
    lb = np.full(n, -np.inf)
    ls = np.log1p(-rho)
    for k in range(H):
        la = np.logaddexp(la, np.log(rho * pis[0])) - ls + llr(x[:, k], mus[0])
        lb = np.logaddexp(lb, np.log(rho * pis[1])) - ls + llr(x[:, k], mus[1])
        a[:, k] = la
        b[:, k] = lb
    return a, b


def cusum(x, mu):
    n, H = x.shape
    out = np.empty((n, H))
    W = np.zeros(n)
    for k in range(H):
        W = np.maximum(0.0, W + llr(x[:, k], mu))
        out[:, k] = W
    return out


def shiryaev_roberts(x, mu):
    n, H = x.shape
    out = np.empty((n, H))
    lr = np.full(n, -np.inf)
    for k in range(H):
        lr = np.logaddexp(0.0, lr) + llr(x[:, k], mu)
        out[:, k] = lr
    return out


def glr(x, W):
    n, H = x.shape
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    G = np.zeros((n, H))
    for m in range(1, W + 1):
        d = np.maximum(S[:, m:] - S[:, :-m], 0.0)
        G[:, m - 1:] = np.maximum(G[:, m - 1:], d * d / (2.0 * m))
    return G


def chi2(x, y, W=1):
    q = x * x + y * y
    if W == 1:
        return q
    n, H = q.shape
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(q, axis=1)], axis=1)
    k = np.arange(1, H + 1)
    lo = np.maximum(k - W, 0)
    return S[:, k] - S[:, lo]


def ewma(x, lam):
    n, H = x.shape
    out = np.empty((n, H))
    e = np.zeros(n)
    sd = np.sqrt((1 - lam) / (1 + lam))
    for k in range(H):
        e = lam * e + (1 - lam) * x[:, k]
        out[:, k] = e / sd
    return out


def first_alarm(flags):
    n, H = flags.shape
    hit = flags.any(axis=1)
    return np.where(hit, np.argmax(flags, axis=1) + 1, H)


def costs(T, tau, c):
    fa = (T < tau).astype(float)
    dl = np.maximum(T - tau, 0).astype(float)
    return fa, dl, fa + c * dl


def sweep(stat, bgrid, tau, c):
    n, H = stat.shape
    M = np.maximum.accumulate(stat, axis=1)
    T = np.empty((n, len(bgrid)), dtype=np.int64)
    for r in range(n):
        T[r] = np.searchsorted(M[r], bgrid, side="left")
    T = np.where(T >= H, H, T + 1)
    fa = (T < tau[:, None]).mean(axis=0)
    dl = np.maximum(T - tau[:, None], 0).mean(axis=0)
    return fa, dl, fa + c * dl


def at_threshold(stat, b, tau, c):
    T = first_alarm(stat >= b)
    fa, dl, cost = costs(T, tau, c)
    return T, fa.mean(), dl.mean(), cost.mean()
