import time

import numpy as np

from aquila import bayes, common, detect, rl

RHO, C, H = 0.02, 0.01, 500
SEEDS = 5
N_TEST = 10000
EPS = 0.1
SETTINGS = {"known": ((1.0,), (1.0,)), "mix": ((0.5, 2.0), (0.5, 0.5))}


def risk(T, tau):
    fa, dl, cost = detect.costs(T, tau, C)
    return dict(fa=fa.mean(), delay=dl.mean(), risk=cost.mean())


def main():
    t0 = time.time()
    out = dict(rho=RHO, c=C, n_test=N_TEST, eps=EPS, settings={})
    for si, (name, (mus, pis)) in enumerate(SETTINGS.items()):
        if len(mus) == 1:
            dp = bayes.solve_known(mus[0], RHO, C)
        else:
            dp = bayes.solve_mixture(mus, pis, RHO, C)
        seeds = []
        for seed in range(SEEDS):
            rng = np.random.default_rng([80 + si, seed])
            xs, ys, taus, _ = common.episodes(N_TEST, H, RHO, mus, pis, rng)
            if len(mus) == 1:
                T = detect.first_alarm(detect.shiryaev(xs, mus[0], RHO) >= dp["ustar"])
            else:
                a, b = detect.mixture(xs, mus, pis, RHO)
                T = detect.first_alarm(bayes.bilinear(dp["g"], dp["D"], a, b) >= 0)
            res = dict(seed=seed, exact=risk(T, taus))
            runs = (("kurt", rl.NormWindow(), None), ("kurt_eg", rl.NormWindow(), EPS),
                    ("kurt8", rl.NormWindow(levels=8), None), ("signed", rl.SignedWindow(), None),
                    ("enorm", rl.EwmaNorm(), None), ("enorm_eg", rl.EwmaNorm(), EPS))
            for tag, ft, eps in runs:
                if eps is None:
                    Qs, Qc, N = rl.train(ft, C, RHO, mus, pis, seed=7000 + 10 * si + seed)
                else:
                    Qs, Qc, N = rl.train_egreedy(ft, C, RHO, mus, pis, seed=7000 + 10 * si + seed, eps=eps)
                yy = ys if getattr(ft, "uses_y", False) else None
                res[tag] = risk(rl.alarm_times(ft, rl.policy(Qs, Qc, N), xs, yy), taus)
            seeds.append(res)
            print(name, seed, {k: round(v["risk"], 4) for k, v in res.items() if isinstance(v, dict)},
                  round(time.time() - t0, 1), flush=True)
        out["settings"][name] = dict(mus=list(mus), pis=list(pis), seeds=seeds)
    out["sec"] = time.time() - t0
    common.save_json(out, "kurt.json")
    print("done", round(out["sec"], 1), "s")


if __name__ == "__main__":
    main()
