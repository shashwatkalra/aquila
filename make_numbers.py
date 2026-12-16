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

    put("RobNTest", "{:,}".format(r["n_test"]))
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


def game(r, put):
    MS = np.array(r["ms"])
    put("GameMuMin", "%g" % MS.min())
    put("GameMuMax", "%g" % MS.max())
    put("GameNMu", "%d" % len(MS))
    put("GameNTest", "{:,}".format(r["n_test"]))
    kr = np.array(r["known_risk"])
    put("GameKnownMax", "%.4f" % kr.max())
    put("GameKnownMin", "%.4f" % kr.min())
    put("GameMuZero", "%g" % r["mu0"])
    put("GameMuOne", "%g" % r["mu1"])
    put("GamePointWorst", "%.4f" % max(r["point_rule"]["R"]))
    low = r["lfp"]["risk"]
    put("GameLow", "%.4f" % low)
    put("GameLfpW", "%.3f" % r["lfp"]["w"])
    put("GameLfpWlo", "%.3f" % (1 - r["lfp"]["w"]))
    put("GamePointGain", "%.2f" % (100 * (low - kr.max()) / kr.max()))

    def ex_exact(R):
        return "%.1f" % (100 * (max(R) - low) / low)

    for key_, tag in (("nominal", "Nom"), ("nominal_bayes", "NomBayes"), ("best_1d", "Best")):
        d = r[key_]
        R = np.array(d["R"])
        put("Game" + tag + "Worst", "%.4f" % R.max())
        put("Game" + tag + "Ex", ex_exact(R))
        put("Game" + tag + "Br", "%g" % MS[int(np.argmax(R))])
        put("Game" + tag + "Thr", "%.2f" % d["b"])
        put("Game" + tag + "Pfa", "%.3f" % d["pfa"])
    put("GameBestMu", "%g" % r["best_1d"]["mu_hat"])
    put("GamePointEx", ex_exact(r["point_rule"]["R"]))
    put("GameBestMin", "%.4f" % min(r["best_1d"]["R"]))
    put("GameNomAtOne", "%.4f" % r["nominal_bayes"]["R"][int(np.argmin(abs(MS - 1.0)))])
    put("GamePointRuleBr", "%g" % MS[int(np.argmax(r["point_rule"]["R"]))])
    S = r["seeds"]
    names = {"lfp_rule": "Lfp", "nominal": "NomMC", "best_1d": "BestMC", "chi2": "Chi",
             "ewma_nom": "EwmaNom", "ewma_lfp": "EwmaLfp", "ewma_uni": "EwmaUni",
             "belief_lfp": "BeliefLfp"}
    for d, tag in names.items():
        W = [max(s[d]["R"]) for s in S]
        put("Game" + tag + "Worst", ms(W, "%.4f"))
        put("Game" + tag + "Ex", ms([100 * (x - low) / low for x in W]))
        Rm = np.mean([s[d]["R"] for s in S], axis=0)
        put("Game" + tag + "Br", "%g" % MS[int(np.argmax(Rm))])
        br = sorted(set(float(MS[int(np.argmax(s[d]["R"]))]) for s in S))
        put("Game" + tag + "BrSeeds", "%g" % br[0] if len(br) == 1 else "%g--%g" % (br[0], br[-1]))
    i1 = int(np.argmin(abs(MS - 1.0)))
    put("GameEwmaNomAtOne", ms([s["ewma_nom"]["R"][i1] for s in S], "%.4f"))
    for m, tag in ((r["lfp"]["mus"][0], "Hi"), (r["lfp"]["mus"][1], "Lo")):
        i = int(np.argmin(abs(MS - m)))
        put("GameLfpAt" + tag, ms([s["lfp_rule"]["R"][i] for s in S], "%.4f"))
    dev = []
    for d in ("nominal", "best_1d"):
        mc = np.mean([s[d]["R"] for s in S], axis=0)
        dev.append(np.max(np.abs(mc - np.array(r[d]["R"])) / np.array(r[d]["R"])))
    put("GameExactMCdev", "%.1f" % (100 * max(dev)))
    p = os.path.join(RESULTS, "game_upper.json")
    if os.path.exists(p):
        u = load_json("game_upper.json")
        W = [max(s["R"]) for s in u["seeds"]]
        put("GameUpWorst", ms(W, "%.4f"))
        put("GameUpEx", ms([100 * (x - low) / low for x in W]))
        Rm = np.mean([s["R"] for s in u["seeds"]], axis=0)
        put("GameUpBr", "%g" % MS[int(np.argmax(Rm))])
        put("GameUpMuLo", "%g" % u["best"]["mus"][0])
        put("GameUpMuHi", "%g" % u["best"]["mus"][1])
        put("GameUpW", "%g" % u["best"]["w"])
        put("GameUpNCand", "%d" % len(u["candidates"]))
        put("GameUpStep", "%g" % u["step"])
        best = min(np.mean(W), max(r["best_1d"]["R"]))
        put("GameUp", "%.4f" % best)
        put("GameGap", "%.1f" % (100 * (best - low) / low))
    ewma = ["ewma_nom", "ewma_lfp", "ewma_uni"]
    p = os.path.join(RESULTS, "game_robust.json")
    if os.path.exists(p):
        g = load_json("game_robust.json")
        G = g["seeds"]
        put("GameRobPairDev", "%g" % max(s["pair_dev"] for s in G))
        for d, tag in (("rule_rob", "Rule"), ("belief_rob", "Belief"), ("ewma_rob", "Ewma")):
            W = [max(s[d]["R"]) for s in G]
            put("GameRob" + tag + "Worst", ms(W, "%.4f"))
            put("GameRob" + tag + "Ex", ms([100 * (x - low) / low for x in W]))
            put("GameRob" + tag + "ExMean", m1([100 * (x - low) / low for x in W]))
            br = sorted(set(float(MS[int(np.argmax(s[d]["R"]))]) for s in G))
            put("GameRob" + tag + "BrSeeds", "%g" % br[0] if len(br) == 1 else "%g--%g" % (br[0], br[-1]))
        put("GameRobBeliefVsRule", ms([100 * (max(s["belief_rob"]["R"]) - max(s["rule_rob"]["R"]))
                                        / max(s["rule_rob"]["R"]) for s in G]))
    exs = [np.mean([100 * (max(s[d]["R"]) - low) / low for s in S]) for d in ewma]
    if os.path.exists(p):
        exs.append(np.mean([100 * (max(s["ewma_rob"]["R"]) - low) / low for s in G]))
    put("GameEwmaExMin", "%.1f" % min(exs))
    put("GameEwmaExMax", "%.1f" % max(exs))
    put("GameNEwma", "%d" % len(exs))


def kurt(r, put):
    for name, tag in (("known", "Known"), ("mix", "Mix")):
        S = r["settings"][name]["seeds"]
        for d, dt in (("kurt", ""), ("kurt_eg", "Eg"), ("kurt8", "Eight"), ("signed", "Signed"),
                      ("enorm", "Enorm"), ("enorm_eg", "EnormEg")):
            if d not in S[0]:
                continue
            put("Kurt" + tag + dt + "Ex", ms(excess(S, d)))
            put("Kurt" + tag + dt + "ExMean", m1(excess(S, d)))
            put("Kurt" + tag + dt + "Ratio", "%.1f" % np.mean([s[d]["risk"] / s["exact"]["risk"] for s in S]))
            put("Kurt" + tag + dt + "Fa", "%.1f" % (100 * np.mean([s[d]["fa"] for s in S])))
            put("Kurt" + tag + dt + "Delay", "%.0f" % np.mean([s[d]["delay"] for s in S]))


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

    p = os.path.join(RESULTS, "game.json")
    if os.path.exists(p):
        game(load_json("game.json"), put)

    p = os.path.join(RESULTS, "kurt.json")
    if os.path.exists(p):
        kurt(load_json("kurt.json"), put)

    p = os.path.join(RESULTS, "robust.json")
    if os.path.exists(p):
        r = load_json("robust.json")
        rh = r["misspec"]["configs"]["rho_lo"][1]
        rt = r["misspec"]["rho"]
        put("MsShift", "%.2f" % np.log(rt / rh))
        put("MsDrift", "%.4f" % np.log((1 - rh) / (1 - rt)))
        kb = os.path.join(RESULTS, "known_m1_c01.json")
        if os.path.exists(kb):
            cd = np.mean([s["exact"]["cond_delay"] for s in load_json("known_m1_c01.json")["seeds"]])
            put("MsEpsEst", "%.2f" % (np.log((1 - rh) / (1 - rt)) * (cd + 1)))
        put("MsDriftHi", "%.2f" % np.log((1 - rt) / (1 - r["misspec"]["configs"]["rho_hi"][1])))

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
