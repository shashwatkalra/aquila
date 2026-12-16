import time

import numpy as np

from aquila import bayes, common, detect, rl

SEEDS = 5
N_TUNE = 10000
N_TEST = 10000
MU, RHO, C = 1.0, 0.02, 0.01
RHOS = {0.005: 2000, 0.05: 300}
MISSPEC = {"true": (1.0, 0.02), "rho_lo": (1.0, 0.002), "rho_hi": (1.0, 0.2),
           "mu_lo": (0.5, 0.02), "mu_hi": (2.0, 0.02)}
MIX_MUS, MIX_PIS = (0.5, 2.0), (0.5, 0.5)
EPS = 0.1


def risk(T, tau, c):
    fa, dl, cost = detect.costs(T, tau, c)
    return dict(fa=fa.mean(), delay=dl.mean(), risk=cost.mean())


def tuned(stat_t, stat_s, grid, tau_t, tau_s, c):
    _, _, cs = detect.sweep(stat_t, grid, tau_t, c)
    b = float(grid[int(np.argmin(cs))])
    out = risk(detect.first_alarm(stat_s >= b), tau_s, c)
    out["thr"] = b
    return out


def agent(feat, x, tau, c, rho, mus, pis, seed, eps=None):
    t = time.time()
    if eps is None:
        Qs, Qc, N = rl.train(feat, c, rho, mus, pis, seed=seed)
    else:
        Qs, Qc, N = rl.train_egreedy(feat, c, rho, mus, pis, seed=seed, eps=eps)
    out = risk(rl.alarm_times(feat, rl.policy(Qs, Qc, N), x), tau, c)
    out["train_sec"] = time.time() - t
    return out


def rho_sweep():
    out = []
    for i, (rho, H) in enumerate(RHOS.items()):
        dp = bayes.solve_known(MU, rho, C)
        r = dict(rho=rho, H=H, exact_risk=dp["risk"], ustar=dp["ustar"], seeds=[])
        for seed in range(SEEDS):
            rng = np.random.default_rng([30 + i, seed])
            xt, _, taut, _ = common.episodes(N_TUNE, H, rho, [MU], [1.0], rng)
            xs, _, taus, _ = common.episodes(N_TEST, H, rho, [MU], [1.0], rng)
            res = dict(seed=seed)
            res["exact"] = risk(detect.first_alarm(detect.shiryaev(xs, MU, rho) >= dp["ustar"]), taus, C)
            res["cusum"] = tuned(detect.cusum(xt, MU), detect.cusum(xs, MU),
                                 np.linspace(0, 15, 301), taut, taus, C)
            sd = 3000 + 100 * i + seed
            res["rl_post"] = agent(rl.Posterior(MU, rho), xs, taus, C, rho, [MU], [1.0], sd)
            res["rl_ewma"] = agent(rl.Ewma2(), xs, taus, C, rho, [MU], [1.0], sd)
            r["seeds"].append(res)
            print("rho", rho, seed, {k: round(v["risk"], 4) for k, v in res.items() if isinstance(v, dict)}, flush=True)
        out.append(r)
    return out


def misspec():
    H = 500
    dps = {name: bayes.solve_known(m, rh, C) for name, (m, rh) in MISSPEC.items()}
    out = dict(mu=MU, rho=RHO, c=C, H=H, configs={k: list(v) for k, v in MISSPEC.items()},
               ustar={k: d["ustar"] for k, d in dps.items()}, seeds=[])
    grid = np.linspace(-8, 14, 441)
    for seed in range(SEEDS):
        rng = np.random.default_rng([40, seed])
        xt, _, taut, _ = common.episodes(N_TUNE, H, RHO, [MU], [1.0], rng)
        xs, _, taus, _ = common.episodes(N_TEST, H, RHO, [MU], [1.0], rng)
        res = dict(seed=seed)
        for name, (m, rh) in MISSPEC.items():
            Ss = detect.shiryaev(xs, m, rh)
            res[name] = dict(
                plugin=risk(detect.first_alarm(Ss >= dps[name]["ustar"]), taus, C),
                tuned=tuned(detect.shiryaev(xt, m, rh), Ss, grid, taut, taus, C),
                rl=agent(rl.Posterior(m, rh), xs, taus, C, RHO, [MU], [1.0], 4000 + seed))
        res["exact"] = res["true"]["plugin"]
        res["rl_ewma"] = agent(rl.Ewma2(), xs, taus, C, RHO, [MU], [1.0], 4000 + seed)
        res["rl_post_eg"] = agent(rl.Posterior(MU, RHO), xs, taus, C, RHO, [MU], [1.0], 4100 + seed, EPS)
        res["rl_ewma_eg"] = agent(rl.Ewma2(), xs, taus, C, RHO, [MU], [1.0], 4100 + seed, EPS)
        out["seeds"].append(res)
        print("misspec", seed, round(res["exact"]["risk"], 4),
              {k: (round(v["plugin"]["risk"], 4), round(v["tuned"]["risk"], 4), round(v["rl"]["risk"], 4))
               for k, v in res.items() if isinstance(v, dict) and "plugin" in v},
              round(res["rl_ewma"]["risk"], 4), round(res["rl_post_eg"]["risk"], 4),
              round(res["rl_ewma_eg"]["risk"], 4), flush=True)
    return out


def nolabel_mix():
    H = 500
    dp = bayes.solve_mixture(MIX_MUS, MIX_PIS, RHO, C)
    out = dict(mus=MIX_MUS, pis=MIX_PIS, rho=RHO, c=C, H=H, exact_risk=dp["risk"], eps=EPS, seeds=[])
    for seed in range(SEEDS):
        rng = np.random.default_rng([50, seed])
        xs, _, taus, _ = common.episodes(N_TEST, H, RHO, MIX_MUS, MIX_PIS, rng)
        a, b = detect.mixture(xs, MIX_MUS, MIX_PIS, RHO)
        res = dict(seed=seed)
        res["exact"] = risk(detect.first_alarm(bayes.bilinear(dp["g"], dp["D"], a, b) >= 0), taus, C)
        for name, ft, eps in (("rl_belief", rl.Belief2(MIX_MUS, MIX_PIS, RHO), None),
                              ("rl_belief_eg", rl.Belief2(MIX_MUS, MIX_PIS, RHO), EPS),
                              ("rl_ewma", rl.Ewma2(), None), ("rl_ewma_eg", rl.Ewma2(), EPS)):
            res[name] = agent(ft, xs, taus, C, RHO, MIX_MUS, MIX_PIS, 5000 + seed, eps)
        out["seeds"].append(res)
        print("mix", seed, {k: round(v["risk"], 4) for k, v in res.items() if isinstance(v, dict)}, flush=True)
    return out


def main():
    t0 = time.time()
    out = dict(eps=EPS, n_tune=N_TUNE, n_test=N_TEST)
    out["misspec"] = misspec()
    out["nolabel_mix"] = nolabel_mix()
    out["rho"] = rho_sweep()
    out["sec"] = time.time() - t0
    common.save_json(out, "robust.json")
    print("done", round(out["sec"], 1), "s")


if __name__ == "__main__":
    main()
