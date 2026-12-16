import time

import numpy as np

from aquila import bayes, common, detect, rl

MS = np.round(np.arange(0.5, 2.001, 0.1), 2)
RHO, C, H = 0.02, 0.01, 500
SEEDS = 5
N_TUNE = 5000
N_TEST = 10000
MU_NOM = 1.0
B_GRID = np.round(np.arange(1.0, 6.001, 0.1), 2)


def worst_1d(mu_hat, b):
    pfa, dl = bayes.eval_threshold(mu_hat, RHO, b, MS, RHO)
    return pfa, dl, pfa + C * MS ** 2 * dl


def minimax_threshold(mu_hat):
    best = None
    for b in B_GRID:
        pfa, dl, R = worst_1d(mu_hat, b)
        if best is None or R.max() < best[0]:
            best = (R.max(), b, pfa, dl, R)
    return best


def two_point(m0, m1, step, iters=14):
    def r(w):
        return bayes.solve_mixture((m0, m1), (w, 1 - w), RHO, C, step=step,
                                   gs=(m0 * m0, m1 * m1))["risk"]
    lo, hi = 0.0, 1.0
    gr = (np.sqrt(5) - 1) / 2
    a, b = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fa, fb = r(a), r(b)
    for _ in range(iters):
        if fa < fb:
            lo, a, fa = a, b, fb
            b = lo + gr * (hi - lo)
            fb = r(b)
        else:
            hi, b, fb = b, a, fa
            a = hi - gr * (hi - lo)
            fa = r(a)
    w = 0.5 * (lo + hi)
    return w, r(w)


def exact_part():
    out = dict(ms=MS.tolist(), rho=RHO, c=C)
    known = [bayes.solve_known(m, RHO, C * m * m) for m in MS]
    out["known_risk"] = [k["risk"] for k in known]
    i0 = int(np.argmax(out["known_risk"]))
    m0 = float(MS[i0])
    out["mu0"] = m0
    pfa, dl = bayes.eval_threshold(m0, RHO, known[i0]["ustar"], MS, RHO)
    R0 = pfa + C * MS ** 2 * dl
    out["point_rule"] = dict(b=known[i0]["ustar"], pfa=pfa, delay=dl.tolist(), R=R0.tolist())
    m1 = float(MS[int(np.argmax(R0))])
    out["mu1"] = m1
    print("mu0", m0, "r", round(out["known_risk"][i0], 5), "reply", m1, round(R0.max(), 5), flush=True)
    wr, b, pfa, dl, R = minimax_threshold(MU_NOM)
    out["nominal"] = dict(mu_hat=MU_NOM, b=float(b), pfa=pfa, delay=dl.tolist(), R=R.tolist())
    kb = bayes.solve_known(MU_NOM, RHO, C)
    pfa, dl, R = worst_1d(MU_NOM, kb["ustar"])
    out["nominal_bayes"] = dict(mu_hat=MU_NOM, b=kb["ustar"], pfa=pfa, delay=dl.tolist(), R=R.tolist())
    fam = []
    for mh in MS:
        wr, b, pfa, dl, R = minimax_threshold(float(mh))
        fam.append(dict(mu_hat=float(mh), b=float(b), worst=float(wr), pfa=pfa, delay=dl.tolist(), R=R.tolist()))
    out["family"] = fam
    out["best_1d"] = min(fam, key=lambda d: d["worst"])
    print("nominal worst", round(max(out["nominal"]["R"]), 5), "best 1-D", out["best_1d"]["mu_hat"],
          out["best_1d"]["b"], round(out["best_1d"]["worst"], 5), flush=True)
    if m1 != m0:
        w, rc = two_point(m0, m1, step=0.25)
        dp = bayes.solve_mixture((m0, m1), (w, 1 - w), RHO, C, gs=(m0 * m0, m1 * m1))
        out["lfp"] = dict(mus=[m0, m1], w=w, risk=dp["risk"], risk_coarse=rc)
        out["lfp_grid"] = dp["g"].tolist()
        out["lfp_D"] = dp["D"].tolist()
        print("lfp", m0, m1, "w", round(w, 4), "r", round(dp["risk"], 5), flush=True)
    return out, (dp if m1 != m0 else None)


def mc_part(ex, dp):
    m0, m1 = ex["lfp"]["mus"]
    w = ex["lfp"]["w"]
    t_nom = ex["nominal"]["b"]
    b1 = ex["best_1d"]
    seeds = []
    for seed in range(SEEDS):
        t0 = time.time()
        rng = np.random.default_rng([60, seed])
        zt, yt = rng.standard_normal((N_TUNE, H)), rng.standard_normal((N_TUNE, H))
        taut = rng.geometric(RHO, N_TUNE)
        zs, ys = rng.standard_normal((N_TEST, H)), rng.standard_normal((N_TEST, H))
        taus = rng.geometric(RHO, N_TEST)
        on_t = np.arange(1, H + 1)[None, :] >= taut[:, None]
        on_s = np.arange(1, H + 1)[None, :] >= taus[:, None]
        bgrid = np.linspace(2, 40, 381)
        Rt = []
        for m in MS:
            xt = zt + m * on_t
            fa, dl, _ = detect.sweep(xt * xt + yt * yt, bgrid, taut, 0.0)
            Rt.append(fa + C * m * m * dl)
        b_chi = float(bgrid[int(np.argmin(np.max(Rt, axis=0)))])
        sd = 6000 + seed
        agents = {}
        for name, ft, mus, pis in (
                ("ewma_nom", rl.Ewma2(), [MU_NOM], [1.0]),
                ("ewma_lfp", rl.Ewma2(), [m0, m1], [w, 1 - w]),
                ("ewma_uni", rl.Ewma2(), list(MS), [1.0 / len(MS)] * len(MS)),
                ("belief_lfp", rl.Belief2((m0, m1), (w, 1 - w), RHO), [m0, m1], [w, 1 - w])):
            Qs, Qc, N = rl.train(ft, C, RHO, mus, pis, seed=sd, damage=True)
            agents[name] = (ft, rl.policy(Qs, Qc, N))
        res = {k: dict(fa=[], delay=[]) for k in
               ["lfp_rule", "nominal", "best_1d", "chi2"] + list(agents)}
        for m in MS:
            xs = zs + m * on_s
            T = {}
            a, b = detect.mixture(xs, (m0, m1), (w, 1 - w), RHO)
            T["lfp_rule"] = detect.first_alarm(bayes.bilinear(dp["g"], dp["D"], a, b) >= 0)
            T["nominal"] = detect.first_alarm(detect.shiryaev(xs, MU_NOM, RHO) >= t_nom)
            T["best_1d"] = detect.first_alarm(detect.shiryaev(xs, b1["mu_hat"], RHO) >= b1["b"])
            T["chi2"] = detect.first_alarm(xs * xs + ys * ys >= b_chi)
            F = rl.Ewma2().path(xs)
            n, Hh, d = F.shape
            se = rl.Ewma2().grid.index(F.reshape(n * Hh, d)).reshape(n, Hh)
            for name, (ft, pol) in agents.items():
                if name.startswith("ewma"):
                    T[name] = detect.first_alarm(pol[se])
                else:
                    T[name] = rl.alarm_times(ft, pol, xs)
            for k, Tk in T.items():
                fa, dl, _ = detect.costs(Tk, taus, C)
                res[k]["fa"].append(fa.mean())
                res[k]["delay"].append(dl.mean())
        for k in res:
            res[k]["R"] = (np.array(res[k]["fa"]) + C * MS ** 2 * np.array(res[k]["delay"])).tolist()
        res["chi2"]["b"] = b_chi
        res["seed"] = seed
        seeds.append(res)
        print("seed", seed, {k: round(max(v["R"]), 4) for k, v in res.items() if isinstance(v, dict)},
              round(time.time() - t0, 1), "s", flush=True)
    return seeds


def main():
    t0 = time.time()
    ex, dp = exact_part()
    ex["exact_sec"] = time.time() - t0
    ex["seeds"] = mc_part(ex, dp)
    ex["n_test"] = N_TEST
    ex["n_tune"] = N_TUNE
    ex["sec"] = time.time() - t0
    common.save_json(ex, "game.json")
    print("done", round(ex["sec"], 1), "s")


if __name__ == "__main__":
    main()
