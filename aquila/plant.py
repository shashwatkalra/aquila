import numpy as np


def default_plant():
    th = 0.3
    A = 0.95 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    C = np.eye(2)
    Q = np.diag([0.2, 0.2])
    R = np.diag([1.0, 0.5])
    return A, C, Q, R


def steady_kf(A, C, Q, R, iters=5000, tol=1e-13):
    P = np.eye(A.shape[0])
    for _ in range(iters):
        S = C @ P @ C.T + R
        K = P @ C.T @ np.linalg.inv(S)
        Pn = A @ (P - K @ C @ P) @ A.T + Q
        if np.max(np.abs(Pn - P)) < tol:
            P = Pn
            break
        P = Pn
    S = C @ P @ C.T + R
    K = P @ C.T @ np.linalg.inv(S)
    return P, K, S


def attack_direction(S, sensor=0):
    L = np.linalg.cholesky(S)
    raw = np.zeros(S.shape[0])
    raw[sensor] = 1.0
    g = np.linalg.solve(L, raw)
    return L, g / np.linalg.norm(g)


def offsets(A, K, s, n):
    d = np.zeros((n, A.shape[0]))
    for j in range(1, n):
        d[j] = A @ d[j - 1] - A @ K @ s
    return d


def simulate(n_ep, H, tau, mu, rng, plant=None, sensor=0):
    A, C, Q, R = default_plant() if plant is None else plant
    P, K, S = steady_kf(A, C, Q, R)
    L, e = attack_direction(S, sensor)
    mu = np.broadcast_to(np.asarray(mu, float), (n_ep,))
    s_unit = L @ e
    d_unit = offsets(A, K, s_unit, H + 1)
    nx = A.shape[0]
    Sx = np.eye(nx)
    for _ in range(5000):
        Sx = A @ Sx @ A.T + Q
    x = rng.standard_normal((n_ep, nx)) @ np.linalg.cholesky(Sx).T
    xh = x - rng.standard_normal((n_ep, nx)) @ np.linalg.cholesky(P).T
    cq, cr = np.linalg.cholesky(Q), np.linalg.cholesky(R)
    z = np.empty((n_ep, H, nx))
    err = np.empty((n_ep, H, nx))
    for k in range(1, H + 1):
        j = k - tau
        on = j >= 0
        y = x @ C.T + rng.standard_normal((n_ep, nx)) @ cr.T
        if on.any():
            jj = np.clip(j, 0, H)
            a = mu[:, None] * (s_unit[None, :] - d_unit[jj] @ C.T)
            y = y + on[:, None] * a
        r = y - xh @ C.T
        z[:, k - 1] = np.linalg.solve(L, r.T).T
        err[:, k - 1] = x - xh
        xh = (xh + r @ K.T) @ A.T
        x = x @ A.T + rng.standard_normal((n_ep, nx)) @ cq.T
    return z, e, err, dict(A=A, C=C, Q=Q, R=R, P=P, K=K, S=S, L=L,
                           d_inf=-np.linalg.solve(np.eye(nx) - A, A @ K @ s_unit))
