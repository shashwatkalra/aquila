import time

import numpy as np

from aquila import bayes, common, detect

RHO, C, H = 0.02, 0.01, 500
SEEDS = 5
N_SEL = 3000
N_TEST = 10000
STEP = 0.25
PAIRS = [(0.5, 1.7), (0.6, 1.7), (0.7, 1.7), (0.5, 2.0), (0.7, 2.0)]
WS = [0.5, 0.7, 0.85, 0.95]


def curve(dp, mus, pis, MS, z, tau):
    on = np.arange(1, H + 1)[None, :] >= tau[:, None]
    R, fa_l, dl_l = [], [], []
    for m in MS:
        x = z + m * on
        a, b = detect.mixture(x, mus, pis, RHO)
        T = detect.first_alarm(bayes.bilinear(dp["g"], dp["D"], a, b) >= 0)
        fa, dl, _ = detect.costs(T, tau, C)
        fa_l.append(fa.mean())
        dl_l.append(dl.mean())
        R.append(fa.mean() + C * m * m * dl.mean())
    return np.array(R), fa_l, dl_l


def main():
    t0 = time.time()
    MS = np.array(common.load_json("game.json")["ms"])
    rng = np.random.default_rng([70, 0])
    z = rng.standard_normal((N_SEL, H))
    tau = rng.geometric(RHO, N_SEL)
    cands = []
    for lo, hi in PAIRS:
        for w in WS:
            mus, pis = (lo, hi), (1 - w, w)
            dp = bayes.solve_mixture(mus, pis, RHO, C, step=STEP, gs=(lo * lo, hi * hi))
            R, _, _ = curve(dp, mus, pis, MS, z, tau)
            cands.append(dict(mus=[lo, hi], w=w, sel_worst=float(R.max()),
                              sel_br=float(MS[int(np.argmax(R))]), bayes_risk=dp["risk"]))
            print(lo, hi, w, round(R.max(), 4), MS[int(np.argmax(R))], round(time.time() - t0, 1), flush=True)
    best = min(cands, key=lambda d: d["sel_worst"])
    mus, pis = tuple(best["mus"]), (1 - best["w"], best["w"])
    lo, hi = mus
    dp = bayes.solve_mixture(mus, pis, RHO, C, step=STEP, gs=(lo * lo, hi * hi))
    seeds = []
    for seed in range(SEEDS):
        rng = np.random.default_rng([71, seed])
        zs = rng.standard_normal((N_TEST, H))
        taus = rng.geometric(RHO, N_TEST)
        R, fa, dl = curve(dp, mus, pis, MS, zs, taus)
        seeds.append(dict(seed=seed, R=R.tolist(), fa=fa, delay=dl))
        print("seed", seed, round(R.max(), 4), MS[int(np.argmax(R))], flush=True)
    out = dict(ms=MS.tolist(), step=STEP, candidates=cands, best=best, seeds=seeds,
               n_sel=N_SEL, n_test=N_TEST, sec=time.time() - t0)
    common.save_json(out, "game_upper.json")
    print("done", round(out["sec"], 1), "s")


if __name__ == "__main__":
    main()
