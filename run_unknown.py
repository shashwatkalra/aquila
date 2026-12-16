import argparse
import time

import numpy as np

from aquila import bayes, common, detect, rl

MUS = (0.5, 2.0)
PIS = (0.5, 0.5)
SETTINGS = {"mix_c01": (0.02, 0.01), "mix_c003": (0.02, 0.003)}
H = 500
N_TUNE = 20000
N_TEST = 20000
SEEDS = 5
GLR_W = 50
MU_NOM = 1.0


def detectors(rho):
    mus, pis = MUS, PIS
    return {
        "mix_post": (lambda x, y: np.logaddexp(*detect.mixture(x, mus, pis, rho)), np.linspace(-2, 12, 281)),
        "shiryaev_nom": (lambda x, y: detect.shiryaev(x, MU_NOM, rho), np.linspace(-2, 12, 281)),
        "cusum_lo": (lambda x, y: detect.cusum(x, mus[0]), np.linspace(0, 15, 301)),
        "cusum_nom": (lambda x, y: detect.cusum(x, MU_NOM), np.linspace(0, 15, 301)),
        "cusum_hi": (lambda x, y: detect.cusum(x, mus[1]), np.linspace(0, 15, 301)),
        "glr": (lambda x, y: detect.glr(x, GLR_W), np.linspace(0, 15, 301)),
        "chi2": (lambda x, y: detect.chi2(x, y, 1), np.linspace(2, 40, 381)),
        "chi2w": (lambda x, y: detect.chi2(x, y, 10), np.linspace(10, 80, 351)),
    }


def summary(T, tau, c, mu):
    fa, dl, cost = detect.costs(T, tau, c)
    d = dict(fa=fa.mean(), delay=dl.mean(), risk=cost.mean())
    for i, m in enumerate(MUS):
        d["delay_mu%d" % i] = float(dl[mu == m].mean())
    return d


def run(name, seeds):
    rho, c = SETTINGS[name]
    sid = 10 + list(SETTINGS).index(name)
    t0 = time.time()
    dp = bayes.solve_mixture(MUS, PIS, rho, c)
    known = [bayes.solve_known(m, rho, c)["risk"] for m in MUS]
    out = dict(setting=name, mus=MUS, pis=PIS, rho=rho, c=c, H=H,
               exact=dict(risk=dp["risk"], iters=dp["iters"],
                          oracle_known_mu=float(np.dot(PIS, known)),
                          known_risks=known),
               dp_grid=dp["g"].tolist(), dp_D=dp["D"].tolist(), seeds=[])
    print(name, "dp", round(dp["risk"], 5), "oracle", round(out["exact"]["oracle_known_mu"], 5),
          round(time.time() - t0, 1), "s", flush=True)
    for seed in seeds:
        rng = np.random.default_rng([sid, seed])
        xt, yt, taut, mut = common.episodes(N_TUNE, H, rho, MUS, PIS, rng)
        xs, ys, taus, mus = common.episodes(N_TEST, H, rho, MUS, PIS, rng)
        res = dict(seed=seed)
        a, b = detect.mixture(xs, MUS, PIS, rho)
        D = bayes.bilinear(dp["g"], dp["D"], a, b)
        res["exact"] = summary(detect.first_alarm(D >= 0), taus, c, mus)
        for dname, (fn, grid) in detectors(rho).items():
            _, _, cs = detect.sweep(fn(xt, yt), grid, taut, c)
            thr = float(grid[int(np.argmin(cs))])
            res[dname] = summary(detect.first_alarm(fn(xs, ys) >= thr), taus, c, mus)
            res[dname]["thr"] = thr
        agents = {"rl_post": rl.Posterior(MU_NOM, rho), "rl_belief": rl.Belief2(MUS, PIS, rho),
                  "rl_ewma": rl.Ewma2()}
        for aname, ft in agents.items():
            ta = time.time()
            Qs, Qc, N = rl.train(ft, c, rho, MUS, PIS, seed=1000 * sid + seed)
            pol = rl.policy(Qs, Qc, N)
            res[aname] = summary(rl.alarm_times(ft, pol, xs), taus, c, mus)
            res[aname]["train_sec"] = time.time() - ta
            if aname == "rl_belief":
                res[aname]["policy"] = pol.reshape(ft.grid.nb).astype(int).tolist()
                if seed == seeds[0]:
                    out["rl_belief_policy"] = res[aname]["policy"]
                    out["rl_belief_centers"] = ft.grid.centers(0).tolist()
        out["seeds"].append(res)
        print(name, "seed", seed, {k: round(v["risk"], 4) for k, v in res.items() if isinstance(v, dict)},
              round(time.time() - t0, 1), "s", flush=True)
    common.save_json(out, "unknown_%s.json" % name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS))
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    for s in args.settings:
        run(s, list(range(args.seeds)))
