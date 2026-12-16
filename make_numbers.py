import os

import numpy as np

from aquila.common import RESULTS, load_json

KNOWN = {"m1_c01": "Base", "m1_c003": "LowC", "m1_c03": "HighC", "m05_c01": "Small", "m2_c01": "Large"}
UNKNOWN = {"mix_c01": "Mix", "mix_c003": "MixLowC"}
NAMES = {"shiryaev": "Shir", "cusum": "Cusum", "sr": "Sr", "glr": "Glr", "chi": "Chi",
         "chiw": "ChiW", "rl_post": "RlPost", "rl_ewma": "RlEwma", "rl_belief": "RlBelief",
         "mix_post": "MixPost", "shiryaev_nom": "ShirNom", "cusum_lo": "CusumLo",
         "cusum_nom": "CusumNom", "cusum_hi": "CusumHi", "exact": "Exact"}


def key(d):
    return NAMES[d.replace("chi2w", "chiw").replace("chi2", "chi")]


def ms(v, fmt="%.1f"):
    v = np.asarray(v, float)
    m = fmt % v.mean()
    if float(m) == 0.0:
        m = m.lstrip("-")
    return ("$%s \\pm " + fmt + "$") % (m, v.std(ddof=1))


def m1(v, fmt="%.1f"):
    return fmt % np.mean(v)


def excess(seeds, d):
    return [100.0 * (s[d]["risk"] - s["exact"]["risk"]) / s["exact"]["risk"] for s in seeds]


def boundary(g, D):
    a, b = [], []
    for i in range(len(g)):
        js = np.flatnonzero(D[i] >= 0)
        if len(js) == 0 or js[0] == 0:
            continue
        j = js[0]
        a.append(g[i])
        b.append(g[j - 1] + (g[j] - g[j - 1]) * D[i, j - 1] / (D[i, j - 1] - D[i, j]))
    return np.array(a), np.array(b)


def structure(r, put):
    g = np.array(r["dp_grid"])
    D = np.array(r["dp_D"])
    S = D >= 0
    put("PropMonoViol", "%d" % ((S[1:] < S[:-1]).sum() + (S[:, 1:] < S[:, :-1]).sum()))
    a, b = boundary(g, D)
    O1, O2 = np.exp(a), np.exp(b)
    sl = np.diff(O2) / np.diff(O1)
    put("PropSlopeMin", "%.1f" % sl.min())
    put("PropSlopeMax", "%.1f" % sl.max())
    hull = []
    for pt in zip(O1, O2):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (pt[1] - y1) - (y2 - y1) * (pt[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(pt)
    hx, hy = np.array(hull).T
    gap = (O2 - np.interp(O1, hx, hy)) / O2
    put("PropHullGap", "%.2f" % (100 * gap.max()))
    tot = O1 + O2
    put("PropTotMin", "%.1f" % tot.min())
    put("PropTotMax", "%.1f" % tot.max())
    put("PropAxisOne", "%.1f" % O1.max())
    put("PropAxisTwo", "%.1f" % O2.max())
    put("PropLoBound", "%g" % (r["rho"] / r["c"]))
    put("PropHiBound", "%g" % (1 / r["c"]))


def robust(r, put):
    M = r["misspec"]["seeds"]

    def ex(seeds, get):
        return [100.0 * (get(s) - s["exact"]["risk"]) / s["exact"]["risk"] for s in seeds]

    put("RobNTest", "%d" % r["n_test"])
    put("RobEps", "%g" % r["eps"])
    tags = {"true": "True", "rho_lo": "RhoLo", "rho_hi": "RhoHi", "mu_lo": "MuLo", "mu_hi": "MuHi"}
    for name, tag in tags.items():
        m, rh = r["misspec"]["configs"][name]
        put("Ms" + tag + "Mu", "%g" % m)
        put("Ms" + tag + "Rho", "%g" % rh)
        for kind, kt in (("plugin", "Plug"), ("tuned", "Tuned"), ("rl", "Rl")):
            put("Ms" + tag + kt + "Ex", ms(ex(M, lambda s: s[name][kind]["risk"])))
    put("MsExactRisk", ms([s["exact"]["risk"] for s in M], "%.4f"))
    put("MsEwmaEx", ms(ex(M, lambda s: s["rl_ewma"]["risk"])))
    put("NlPostEx", ms(ex(M, lambda s: s["rl_post_eg"]["risk"])))
    put("NlEwmaEx", ms(ex(M, lambda s: s["rl_ewma_eg"]["risk"])))
    N = r["nolabel_mix"]["seeds"]
    for d, tag in (("rl_belief", "NlMixBeliefLab"), ("rl_belief_eg", "NlMixBelief"),
                   ("rl_ewma", "NlMixEwmaLab"), ("rl_ewma_eg", "NlMixEwma")):
        put(tag + "Ex", ms(ex(N, lambda s: s[d]["risk"])))
    pairs = [(M, lambda s: s["rl_post_eg"]["risk"], lambda s: s["true"]["rl"]["risk"]),
             (M, lambda s: s["rl_ewma_eg"]["risk"], lambda s: s["rl_ewma"]["risk"]),
             (N, lambda s: s["rl_belief_eg"]["risk"], lambda s: s["rl_belief"]["risk"]),
             (N, lambda s: s["rl_ewma_eg"]["risk"], lambda s: s["rl_ewma"]["risk"])]
    put("NlMaxGap", "%.1f" % max(np.mean(ex(S, eg)) - np.mean(ex(S, lab)) for S, eg, lab in pairs))
    for i, R in enumerate(r["rho"]):
        tag = "RhoA" if i == 0 else "RhoB"
        S = R["seeds"]
        put(tag + "Rho", "%g" % R["rho"])
        put(tag + "H", "%d" % R["H"])
        put(tag + "DP", "%.4f" % R["exact_risk"])
        put(tag + "MC", ms([s["exact"]["risk"] for s in S], "%.4f"))
        put(tag + "MCdev", "%.1f" % (100 * abs(np.mean([s["exact"]["risk"] for s in S]) - R["exact_risk"]) / R["exact_risk"]))
        for d, dt in (("rl_post", "RlPost"), ("rl_ewma", "RlEwma"), ("cusum", "Cusum")):
            put(tag + dt + "Ex", ms(ex(S, lambda s: s[d]["risk"])))


def main():
    lines = ["% written by make_numbers.py from results/*.json; do not edit"]

    def put(name, val):
        lines.append("\\newcommand{\\%s}{%s}" % (name, val))

    for fname, tag in KNOWN.items():
        path = os.path.join(RESULTS, "known_%s.json" % fname)
        if not os.path.exists(path):
            continue
        r = load_json("known_%s.json" % fname)
        S = r["seeds"]
        put(tag + "NSeeds", str(len(S)))
        put(tag + "Mu", "%g" % r["mu"])
        put(tag + "C", "%g" % r["c"])
        put(tag + "DP", "%.4f" % r["exact"]["risk"])
        put(tag + "Pstar", "%.3f" % r["exact"]["pstar"])
        put(tag + "Ustar", "%.2f" % r["exact"]["ustar"])
        put(tag + "MC", ms([s["exact"]["risk"] for s in S], "%.4f"))
        put(tag + "MCdev", "%.2f" % (100 * abs(np.mean([s["exact"]["risk"] for s in S]) - r["exact"]["risk"]) / r["exact"]["risk"]))
        put(tag + "ExactFA", ms([100 * s["exact"]["fa"] for s in S], "%.2f"))
        put(tag + "ExactDelay", ms([s["exact"]["delay"] for s in S], "%.2f"))
        put(tag + "ExactCondDelay", ms([s["exact"]["cond_delay"] for s in S], "%.2f"))
        for d in ["shiryaev", "cusum", "sr", "glr", "chi2", "chi2w", "rl_post", "rl_ewma"]:
            put(tag + key(d) + "Ex", ms(excess(S, d)))
            put(tag + key(d) + "Risk", ms([s[d]["risk"] for s in S], "%.4f"))
            put(tag + key(d) + "FA", ms([100 * s[d]["fa"] for s in S], "%.2f"))
            put(tag + key(d) + "Delay", ms([s[d]["delay"] for s in S], "%.2f"))
        thr = np.array([s["rl_post"]["thr"] for s in S])
        put(tag + "RlThr", ms(thr, "%.2f"))
        put(tag + "RlThrP", "%.3f" % (1 / (1 + np.exp(-thr.mean()))))
        put(tag + "RlUpper", "%d" % sum(bool(s["rl_post"]["upper"]) for s in S))
        put(tag + "RlTrainSec", "%.1f" % np.mean([s["rl_post"]["train_sec"] for s in S]))
        put(tag + "EwmaTrainSec", "%.1f" % np.mean([s["rl_ewma"]["train_sec"] for s in S]))
        put(tag + "Iters", "%d" % r["exact"]["iters"])

    files = [f for f in KNOWN if os.path.exists(os.path.join(RESULTS, "known_%s.json" % f))]
    if files:
        allS = [load_json("known_%s.json" % f)["seeds"] for f in files]
        for d, tag in [("rl_ewma", "Ewma"), ("cusum", "Cusum"), ("glr", "Glr"), ("sr", "Sr"), ("rl_post", "RlPost")]:
            ex = [np.mean(excess(S, d)) for S in allS]
            put(tag + "ExMin", "%.1f" % min(ex))
            put(tag + "ExMax", "%.1f" % max(ex))
        put("RlPostExMaxAbs", "%.1f" % max(abs(np.mean(excess(S, "rl_post"))) for S in allS))
        for d, tag in [("chi2", "Chi"), ("chi2w", "ChiW")]:
            ratio = [np.mean([s[d]["risk"] / s["exact"]["risk"] for s in S]) for S in allS]
            put(tag + "RatioMin", "%.1f" % min(ratio))
            put(tag + "RatioMax", "%.1f" % max(ratio))
        put("NKnown", str(len(files)))
        dev = [100 * abs(np.mean([s["exact"]["risk"] for s in load_json("known_%s.json" % f)["seeds"]])
                         - load_json("known_%s.json" % f)["exact"]["risk"]) / load_json("known_%s.json" % f)["exact"]["risk"]
               for f in files]
        put("MCdevMax", "%.1f" % max(dev))

    for fname, tag in UNKNOWN.items():
        path = os.path.join(RESULTS, "unknown_%s.json" % fname)
        if not os.path.exists(path):
            continue
        r = load_json("unknown_%s.json" % fname)
        S = r["seeds"]
        put(tag + "NSeeds", str(len(S)))
        put(tag + "C", "%g" % r["c"])
        put(tag + "DP", "%.4f" % r["exact"]["risk"])
        put(tag + "MC", ms([s["exact"]["risk"] for s in S], "%.4f"))
        put(tag + "MCdev", "%.1f" % (100 * abs(np.mean([s["exact"]["risk"] for s in S]) - r["exact"]["risk"]) / r["exact"]["risk"]))
        put(tag + "Oracle", "%.4f" % r["exact"]["oracle_known_mu"])
        put(tag + "VoI", "%.1f" % (100 * (r["exact"]["risk"] - r["exact"]["oracle_known_mu"]) / r["exact"]["oracle_known_mu"]))
        for d in ["mix_post", "shiryaev_nom", "cusum_lo", "cusum_nom", "cusum_hi", "glr", "chi2",
                  "chi2w", "rl_post", "rl_belief", "rl_ewma"]:
            put(tag + key(d) + "Ex", ms(excess(S, d)))
            put(tag + key(d) + "Risk", ms([s[d]["risk"] for s in S], "%.4f"))
            put(tag + key(d) + "DelayLo", ms([s[d]["delay_mu0"] for s in S], "%.2f"))
            put(tag + key(d) + "DelayHi", ms([s[d]["delay_mu1"] for s in S], "%.2f"))
        for d in ["exact"]:
            put(tag + key(d) + "DelayLo", ms([s[d]["delay_mu0"] for s in S], "%.2f"))
            put(tag + key(d) + "DelayHi", ms([s[d]["delay_mu1"] for s in S], "%.2f"))
        cls = ["shiryaev_nom", "cusum_nom", "glr", "chi2", "chi2w"]
        ex = {d: np.mean(excess(S, d)) for d in cls}
        put(tag + "NomBestEx", "%.1f" % min(ex.values()))
        put(tag + "EwmaVsCusumNom", ms([100 * (s["cusum_nom"]["risk"] - s["rl_ewma"]["risk"]) / s["cusum_nom"]["risk"] for s in S]))

    p = os.path.join(RESULTS, "unknown_mix_c01.json")
    if os.path.exists(p):
        structure(load_json("unknown_mix_c01.json"), put)

    p = os.path.join(RESULTS, "robust.json")
    if os.path.exists(p):
        robust(load_json("robust.json"), put)

    p = os.path.join(RESULTS, "grid.json")
    if os.path.exists(p):
        r = load_json("grid.json")
        k = {round(e["step"], 4): e["risk"] for e in r["known"]}
        fine = k[min(k)]
        put("GridKnownFine", "%.5f" % fine)
        put("GridKnownUsed", "%.5f" % k[0.01])
        put("GridKnownCoarseDev", "%.2f" % (100 * abs(k[0.25] - fine) / fine))
        put("GridKnownUsedDev", "%.3f" % (100 * abs(k[0.01] - fine) / fine))
        put("GridKnownSec", "%.1f" % [e["sec"] for e in r["known"] if abs(e["step"] - 0.01) < 1e-9][0])
        put("GridMixSec", "%.1f" % [e["sec"] for e in r["mixture"] if abs(e["step"] - 0.125) < 1e-9][0])
        m = {round(e["step"], 4): e["risk"] for e in r["mixture"]}
        mf = m[min(m)]
        put("GridMixFine", "%.4f" % mf)
        put("GridMixFineStep", "%g" % min(m))
        put("GridMixUsedDev", "%.2f" % (100 * abs(m[0.125] - mf) / mf))
        put("GridMixCoarseDev", "%.2f" % (100 * abs(m[0.25] - mf) / mf))

    p = os.path.join(RESULTS, "plant.json")
    if os.path.exists(p):
        r = load_json("plant.json")
        S = r["seeds"]
        put("PlantNSeeds", str(len(S)))
        put("PlantN", "%d" % r["n"])
        put("PlantPreMean", "%.3f" % max(abs(np.array(s["pre_mean"])).max() for s in S))
        put("PlantPreCov", "%.3f" % max(abs(np.array(s["pre_cov"]) - np.eye(2)).max() for s in S))
        put("PlantLag", "%.3f" % max(abs(np.array(s["pre_lag1"])).max() for s in S))
        put("PlantPostErr", "%.3f" % max(abs(np.array(s["post_mean_early"]) - np.array(s["target"])).max() for s in S))
        put("PlantPostErrLate", "%.3f" % max(abs(np.array(s["post_mean_late"]) - np.array(s["target"])).max() for s in S))
        put("PlantRiskPlant", ms([s["risk_plant"] for s in S], "%.4f"))
        put("PlantRiskIid", ms([s["risk_iid"] for s in S], "%.4f"))
        put("PlantDinf", "%.2f" % np.linalg.norm(r["d_inf"]))
    with open(os.path.join(RESULTS, "numbers.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", len(lines) - 1, "macros")


if __name__ == "__main__":
    main()
