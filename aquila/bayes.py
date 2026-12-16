import numpy as np
from scipy import linalg, sparse
from scipy.stats import norm


def gauss_nodes(n):
    t, w = np.polynomial.hermite.hermgauss(n)
    return np.sqrt(2.0) * t, w / np.sqrt(np.pi)


def _lin(lo, step, n, pts):
    pos = (np.clip(pts, lo, lo + step * (n - 1)) - lo) / step
    i = np.minimum(np.floor(pos).astype(np.int64), n - 2)
    return i, pos - i


def hazard(lo_odds, rho):
    return np.logaddexp(lo_odds, np.log(rho)) - np.log1p(-rho)


def _value_iteration(P, stop, run, tol, max_iter):
    V = stop.copy()
    it = 0
    for it in range(1, max_iter + 1):
        Vn = np.minimum(stop, run + P @ V)
        gap = np.max(np.abs(Vn - V))
        V = Vn
        if gap < tol:
            break
    return V, it


def solve_known(mu, rho, c, lo=-12.0, hi=14.0, step=0.01, nodes=40,
                tol=1e-12, max_iter=50000):
    u = np.arange(lo, hi + step / 2, step)
    n = len(u)
    lop = hazard(u, rho)
    pt = 1.0 / (1.0 + np.exp(-lop))
    z, w = gauss_nodes(nodes)
    l0 = mu * z - 0.5 * mu * mu
    l1 = mu * (mu + z) - 0.5 * mu * mu
    pts = np.concatenate([lop[:, None] + l0, lop[:, None] + l1], axis=1)
    wts = np.concatenate([(1 - pt)[:, None] * w, pt[:, None] * w], axis=1)
    i, f = _lin(lo, step, n, pts)
    rows = np.repeat(np.arange(n), pts.shape[1])
    P = sparse.csr_matrix(
        (np.concatenate([(wts * (1 - f)).ravel(), (wts * f).ravel()]),
         (np.concatenate([rows, rows]), np.concatenate([i.ravel(), i.ravel() + 1]))),
        shape=(n, n))
    stop = 1.0 / (1.0 + np.exp(u))
    run = c / (1.0 + np.exp(-u))
    V, iters = _value_iteration(P, stop, run, tol, max_iter)
    cont = run + P @ V
    stop_set = stop <= cont
    first = int(np.argmax(stop_set))
    upper = bool(stop_set[first:].all())
    u1 = np.log(rho) - np.log1p(-rho)
    v0 = (1 - rho) * w @ np.interp(u1 + l0, u, V) + rho * w @ np.interp(u1 + l1, u, V)
    d = cont - stop
    if 0 < first < n:
        ustar = u[first - 1] + step * (0 - d[first - 1]) / (d[first] - d[first - 1])
    else:
        ustar = u[first]
    return dict(u=u, V=V, cont=cont, stop=stop, ustar=float(ustar),
                pstar=float(1 / (1 + np.exp(-ustar))), upper=upper,
                risk=float(min(1.0, v0)), iters=iters)


def bilinear(g, F, a, b):
    lo, step, n = g[0], g[1] - g[0], len(g)
    i, fa = _lin(lo, step, n, a)
    j, fb = _lin(lo, step, n, b)
    return ((1 - fa) * (1 - fb) * F[i, j] + fa * (1 - fb) * F[i + 1, j]
            + (1 - fa) * fb * F[i, j + 1] + fa * fb * F[i + 1, j + 1])


def solve_mixture(mus, pis, rho, c, lo=-10.0, hi=10.0, step=0.125, nodes=20,
                  tol=1e-11, max_iter=50000, gs=(1.0, 1.0)):
    g = np.arange(lo, hi + step / 2, step)
    n = len(g)
    A, B = np.meshgrid(g, g, indexing="ij")
    a, b = A.ravel(), B.ravel()
    la = np.logaddexp(a, np.log(rho * pis[0])) - np.log1p(-rho)
    lb = np.logaddexp(b, np.log(rho * pis[1])) - np.log1p(-rho)
    tot = np.logaddexp(0.0, np.logaddexp(la, lb))
    comp_w = [np.exp(-tot), np.exp(la - tot), np.exp(lb - tot)]
    comp_m = [0.0, mus[0], mus[1]]
    z, w = gauss_nodes(nodes)
    rows_all, cols_all, vals_all = [], [], []
    rows = np.repeat(np.arange(n * n), nodes)
    for cw, cm in zip(comp_w, comp_m):
        x = cm + z
        pa = la[:, None] + mus[0] * x - 0.5 * mus[0] ** 2
        pb = lb[:, None] + mus[1] * x - 0.5 * mus[1] ** 2
        i, fa = _lin(lo, step, n, pa)
        j, fb = _lin(lo, step, n, pb)
        ww = cw[:, None] * w
        for di, dj, wt in ((0, 0, (1 - fa) * (1 - fb)), (1, 0, fa * (1 - fb)),
                           (0, 1, (1 - fa) * fb), (1, 1, fa * fb)):
            rows_all.append(rows)
            cols_all.append(((i + di) * n + (j + dj)).ravel())
            vals_all.append((ww * wt).ravel())
    P = sparse.csr_matrix((np.concatenate(vals_all),
                           (np.concatenate(rows_all), np.concatenate(cols_all))),
                          shape=(n * n, n * n))
    O = np.exp(a) + np.exp(b)
    stop = 1.0 / (1.0 + O)
    run = c * (gs[0] * np.exp(a) + gs[1] * np.exp(b)) / (1.0 + O)
    V, iters = _value_iteration(P, stop, run, tol, max_iter)
    D = (run + P @ V - stop).reshape(n, n)
    V2 = V.reshape(n, n)
    a0 = np.log(rho * pis[0]) - np.log1p(-rho)
    b0 = np.log(rho * pis[1]) - np.log1p(-rho)
    v0 = 0.0
    for cw, cm in ((1 - rho, 0.0), (rho * pis[0], mus[0]), (rho * pis[1], mus[1])):
        x = cm + z
        v0 += cw * w @ bilinear(g, V2, a0 + mus[0] * x - 0.5 * mus[0] ** 2,
                                b0 + mus[1] * x - 0.5 * mus[1] ** 2)
    return dict(g=g, V=V2, D=D, risk=float(min(1.0, v0)), iters=iters)


def _kernel(u, src, rho_hat, mu_hat, m, b, h):
    mean = hazard(src, rho_hat) + mu_hat * m - 0.5 * mu_hat ** 2
    edges = np.concatenate([u[:-1] + h / 2, [b]])
    cdf = norm.cdf((edges[None, :] - mean[:, None]) / mu_hat)
    P = np.diff(np.concatenate([np.zeros((len(src), 1)), cdf], axis=1), axis=1)
    return P, 1.0 - cdf[:, -1]


def eval_threshold(mu_hat, rho_hat, b, mus, rho, h=0.05, lo=-14.0):
    u = np.arange(lo, b - h / 2, h)
    if len(u) < 2:
        u = np.array([lo, b - h])
    src = np.concatenate([[-np.inf], u])
    P0, s0 = _kernel(u, src, rho_hat, mu_hat, 0.0, b, h)
    I = np.eye(len(src))
    M0 = np.zeros((len(src), len(src)))
    M0[:, 1:] = (1 - rho) * P0
    A0 = I - M0
    fac = linalg.lu_factor(A0)
    F = linalg.lu_solve(fac, (1 - rho) * s0)
    delays = []
    for mu in np.atleast_1d(mus):
        Pm, _ = _kernel(u, src, rho_hat, mu_hat, mu, b, h)
        N = np.linalg.solve(np.eye(len(u)) - Pm[1:], np.ones(len(u)))
        G = linalg.lu_solve(fac, rho * (Pm @ N))
        delays.append(G[0])
    return float(F[0]), np.array(delays)
