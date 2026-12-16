import argparse
import time

import numpy as np

from aquila import bayes, common, detect, rl

SETTINGS = {
    "m1_c01": (1.0, 0.02, 0.01),
    "m1_c003": (1.0, 0.02, 0.003),
    "m1_c03": (1.0, 0.02, 0.03),
    "m05_c01": (0.5, 0.02, 0.01),
    "m2_c01": (2.0, 0.02, 0.01),
}
BASE = "m1_c01"
H = 500
N_TUNE = 20000
N_TEST = 20000
SEEDS = 5
GLR_W = 50


def detectors(mu, rho):
    return {
        "shiryaev": (lambda x, y: detect.shiryaev(x, mu, rho), np.linspace(-2, 12, 281)),
        "cusum": (lambda x, y: detect.cusum(x, mu), np.linspace(0, 15, 301)),
        "sr": (lambda x, y: detect.shiryaev_roberts(x, mu), np.linspace(0, 15, 301)),
        "glr": (lambda x, y: detect.glr(x, GLR_W), np.linspace(0, 15, 301)),
        "chi2": (lambda x, y: detect.chi2(x, y, 1), np.linspace(2, 40, 381)),
        "chi2w": (lambda x, y: detect.chi2(x, y, 10), np.linspace(10, 80, 351)),
    }


def summary(T, tau, c):
    fa, dl, cost = detect.costs(T, tau, c)
    return dict(fa=fa.mean(), delay=dl.mean(), risk=cost.mean(),
                cond_delay=float(dl[T >= tau].mean()) if (T >= tau).any() else float("nan"))


def run(name, seeds):
    mu, rho, c = SETTINGS[name]
    sid = list(SETTINGS).index(name)
    t0 = time.time()
    dp = bayes.solve_known(mu, rho, c)
    out = dict(setting=name, mu=mu, rho=rho, c=c, H=H, n_tune=N_TUNE, n_test=N_TEST,
               exact=dict(risk=dp["risk"], ustar=dp["ustar"], pstar=dp["pstar"],
                          upper=dp["upper"], iters=dp["iters"]),
               seeds=[])
    feat = rl.Posterior(mu, rho)
    cen = feat.grid.centers(0)
    out["exact"]["bins"] = cen.tolist()
    out["exact"]["adv_bins"] = np.interp(cen, dp["u"], dp["cont"] - dp["stop"]).tolist()
    for seed in seeds:
        rng = np.random.default_rng([sid, seed])
        xt, yt, taut, _ = common.episodes(N_TUNE, H, rho, [mu], [1.0], rng)
        xs, ys, taus, _ = common.episodes(N_TEST, H, rho, [mu], [1.0], rng)
        res = dict(seed=seed)
        S = detect.shiryaev(xs, mu, rho)
        res["exact"] = summary(detect.first_alarm(S >= dp["ustar"]), taus, c)
        for dname, (fn, grid) in detectors(mu, rho).items():
            _, _, cs = detect.sweep(fn(xt, yt), grid, taut, c)
            b = float(grid[int(np.argmin(cs))])
            St = fn(xs, ys)
            res[dname] = summary(detect.first_alarm(St >= b), taus, c)
            res[dname]["thr"] = b
            if name == BASE:
                fa_c, dl_c, _ = detect.sweep(St, grid, taus, c)
                res[dname]["curve_fa"] = fa_c.tolist()
                res[dname]["curve_delay"] = dl_c.tolist()
        agents = {"rl_post": rl.Posterior(mu, rho), "rl_ewma": rl.Ewma2()}
        for aname, ft in agents.items():
            ta = time.time()
            Qs, Qc, N = rl.train(ft, c, rho, [mu], [1.0], seed=1000 * sid + seed)
            pol = rl.policy(Qs, Qc, N)
            res[aname] = summary(rl.alarm_times(ft, pol, xs), taus, c)
            res[aname]["train_sec"] = time.time() - ta
            if aname == "rl_post":
                stop_bins = np.flatnonzero(pol)
                res[aname]["thr"] = float(ft.grid.lo[0] + stop_bins[0] * (ft.grid.hi[0] - ft.grid.lo[0]) / ft.grid.nb[0]) if len(stop_bins) else float("nan")
                res[aname]["upper"] = bool(len(stop_bins) and pol[stop_bins[0]:].all())
                res[aname]["adv_bins"] = (Qc - Qs).tolist()
                res[aname]["visits"] = N.tolist()
        out["seeds"].append(res)
        print(name, "seed", seed, "exact", round(res["exact"]["risk"], 4),
              {k: round(v["risk"], 4) for k, v in res.items() if isinstance(v, dict)},
              round(time.time() - t0, 1), "s", flush=True)
    common.save_json(out, "known_%s.json" % name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS))
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    for s in args.settings:
        run(s, range(args.seeds))
