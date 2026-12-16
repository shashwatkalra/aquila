import time

import numpy as np

from aquila import bayes, common, detect, rl

RHO, C, H = 0.02, 0.01, 500


def main():
    t0 = time.time()
    g = common.load_json("game.json")
    u = common.load_json("game_upper.json")
    MS = np.array(g["ms"])
    n_tune, n_test = g["n_tune"], g["n_test"]
    lo, hi = u["best"]["mus"]
    w = u["best"]["w"]
    mus, pis = (lo, hi), (1 - w, w)
    dp = bayes.solve_mixture(mus, pis, RHO, C, step=u["step"], gs=(lo * lo, hi * hi))
    seeds = []
    for seed in range(len(g["seeds"])):
        t1 = time.time()
        rng = np.random.default_rng([60, seed])
        rng.standard_normal((2, n_tune, H))
        rng.geometric(RHO, n_tune)
        zs, ys = rng.standard_normal((n_test, H)), rng.standard_normal((n_test, H))
        taus = rng.geometric(RHO, n_test)
        on_s = np.arange(1, H + 1)[None, :] >= taus[:, None]
        sd = 6000 + seed
        agents = {}
        for name, ft in (("ewma_rob", rl.Ewma2()), ("belief_rob", rl.Belief2(mus, pis, RHO))):
            Qs, Qc, N = rl.train(ft, C, RHO, list(mus), list(pis), seed=sd, damage=True)
            agents[name] = (ft, rl.policy(Qs, Qc, N))
        res = {k: dict(fa=[], delay=[]) for k in ["rule_rob", "nominal_check"] + list(agents)}
        for m in MS:
            xs = zs + m * on_s
            T = {}
            a, b = detect.mixture(xs, mus, pis, RHO)
            T["rule_rob"] = detect.first_alarm(bayes.bilinear(dp["g"], dp["D"], a, b) >= 0)
            T["nominal_check"] = detect.first_alarm(detect.shiryaev(xs, 1.0, RHO) >= g["nominal"]["b"])
            for name, (ft, pol) in agents.items():
                T[name] = rl.alarm_times(ft, pol, xs)
            for k, Tk in T.items():
                fa, dl, _ = detect.costs(Tk, taus, C)
                res[k]["fa"].append(fa.mean())
                res[k]["delay"].append(dl.mean())
        for k in res:
            res[k]["R"] = (np.array(res[k]["fa"]) + C * MS ** 2 * np.array(res[k]["delay"])).tolist()
        res["pair_dev"] = float(np.max(np.abs(np.array(res["nominal_check"]["R"])
                                              - np.array(g["seeds"][seed]["nominal"]["R"]))))
        res["seed"] = seed
        seeds.append(res)
        print("seed", seed, {k: round(max(v["R"]), 4) for k, v in res.items() if isinstance(v, dict)},
              "pair_dev", res["pair_dev"], round(time.time() - t1, 1), "s", flush=True)
    out = dict(ms=MS.tolist(), mus=list(mus), pis=list(pis), step=u["step"], seeds=seeds,
               n_test=n_test, sec=time.time() - t0)
    common.save_json(out, "game_robust.json")
    print("done", round(out["sec"], 1), "s")


if __name__ == "__main__":
    main()
