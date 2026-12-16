import numpy as np

from aquila import bayes, common, detect, plant

MU, RHO, C = 1.0, 0.02, 0.01
H = 500
N = 4000
SEEDS = 5


def main():
    dp = bayes.solve_known(MU, RHO, C)
    out = dict(mu=MU, rho=RHO, c=C, n=N, H=H, exact_risk=dp["risk"], seeds=[])
    for seed in range(SEEDS):
        rng = np.random.default_rng([99, seed])
        tau = rng.geometric(RHO, N)
        z, e, err, info = plant.simulate(N, H, tau, MU, rng)
        t = np.arange(1, H + 1)
        pre = t[None, :] < tau[:, None]
        zp = z[pre]
        both = pre[:, 1:] & pre[:, :-1]
        ac = np.mean(z[:, 1:][both] * z[:, :-1][both], axis=0)
        j = t[None, :] - tau[:, None]
        early = (j >= 0) & (j < 3)
        late = (j >= 20) & (j < 60)
        x = z @ e
        res = dict(seed=seed,
                   pre_mean=zp.mean(axis=0).tolist(),
                   pre_cov=np.cov(zp.T).tolist(),
                   pre_lag1=ac.tolist(),
                   post_mean_early=z[early].mean(axis=0).tolist(),
                   post_mean_late=z[late].mean(axis=0).tolist(),
                   target=(MU * e).tolist(),
                   err_bias_late=err[late].mean(axis=0).tolist())
        T = detect.first_alarm(detect.shiryaev(x, MU, RHO) >= dp["ustar"])
        res["risk_plant"] = float(detect.costs(T, tau, C)[2].mean())
        xi, _, taui, _ = common.episodes(N, H, RHO, [MU], [1.0], rng)
        Ti = detect.first_alarm(detect.shiryaev(xi, MU, RHO) >= dp["ustar"])
        res["risk_iid"] = float(detect.costs(Ti, taui, C)[2].mean())
        out["seeds"].append(res)
        print(seed, res["pre_mean"], res["post_mean_late"], res["target"],
              res["risk_plant"], res["risk_iid"], flush=True)
    out["d_inf"] = (MU * info["d_inf"]).tolist()
    out["S"] = info["S"].tolist()
    out["K"] = info["K"].tolist()
    out["e"] = e.tolist()
    common.save_json(out, "plant.json")


if __name__ == "__main__":
    main()
