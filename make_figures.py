import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aquila.common import FIGURES, load_json

COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
GREY = "#666666"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY,
                     "ytick.color": GREY, "legend.frameon": False, "lines.linewidth": 1.5})


def fig_known():
    base = load_json("known_m1_c01.json")
    S = base["seeds"]
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.45))
    a = ax[0]
    labels = [("shiryaev", "Shiryaev (optimal family)", INK, "-"), ("cusum", "CUSUM", COL[0], "-"),
              ("sr", "Shiryaev-Roberts", COL[1], "--"), ("glr", "window GLR", COL[2], "-"),
              ("chi2w", r"$\chi^2$, window 10", COL[3], "-"), ("chi2", r"$\chi^2$, memoryless", COL[4], "-")]
    for d, lab, col, ls in labels:
        fa = np.mean([s[d]["curve_fa"] for s in S], axis=0)
        dl = np.mean([s[d]["curve_delay"] for s in S], axis=0)
        ok = (fa > 2e-3) & (fa < 0.6)
        a.plot(fa[ok], dl[ok], ls, color=col, label=lab, lw=1.5 if d != "shiryaev" else 2.0)
    for i, (fn, cc) in enumerate([("m1_c003", 0.003), ("m1_c01", 0.01), ("m1_c03", 0.03)]):
        r = load_json("known_%s.json" % fn)
        for d, mk, col, lab in (("exact", "o", INK, "exact Bayes rule"), ("rl_post", "s", COL[6], "Q-learning, posterior"),
                                ("rl_ewma", "D", COL[7], "Q-learning, EWMA")):
            fa = np.array([s[d]["fa"] for s in r["seeds"]])
            dl = np.array([s[d]["delay"] for s in r["seeds"]])
            a.errorbar(fa.mean(), dl.mean(), xerr=fa.std(ddof=1), yerr=dl.std(ddof=1), fmt=mk,
                       ms=4 if d != "exact" else 7, color=col, mfc="none" if d == "exact" else col,
                       mew=1.2, label=lab if i == 0 else None, zorder=5)
        a.annotate("c=%g" % cc, (np.mean([s["exact"]["fa"] for s in r["seeds"]]),
                                 np.mean([s["exact"]["delay"] for s in r["seeds"]])),
                   xytext=(-4, -14), textcoords="offset points", fontsize=7, color=INK)
    a.set_xscale("log")
    a.set_xlim(2e-3, 0.6)
    a.set_ylim(0, 40)
    a.set_xlabel("P(false alarm)")
    a.set_ylabel(r"E[(T-$\tau$)$^+$] (steps)")
    a.set_title(r"(a) trade-off, $\mu$=1, $\rho$=0.02 (5 seeds)", fontsize=8)
    b = ax[1]
    u = np.array(base["exact"]["bins"])
    adv = np.array([s["rl_post"]["adv_bins"] for s in S])
    vis = np.array([s["rl_post"]["visits"] for s in S]).min(axis=0) > 0
    b.axhline(0, color=GREY, lw=0.8)
    m, sd = adv.mean(axis=0), adv.std(axis=0, ddof=1)
    b.fill_between(u[vis], (m - sd)[vis], (m + sd)[vis], color=COL[6], alpha=0.25, lw=0)
    b.plot(u[vis], m[vis], "s", color=COL[6], ms=3.5, label="Q-learning (mean of 5 seeds)")
    b.plot(u, base["exact"]["adv_bins"], "-", color=INK, lw=1.5, label="exact (DP)", zorder=6)
    b.axvline(base["exact"]["ustar"], color=GREY, ls=":", lw=1)
    b.text(base["exact"]["ustar"] + 0.15, -0.035, "exact threshold", fontsize=7, color=INK)
    b.set_xlim(-2, 8)
    b.set_ylim(-0.1, 0.02)
    b.set_xlabel(r"posterior log-odds $\log(p_k/(1-p_k))$")
    b.set_ylabel(r"$Q$(continue) $-$ $Q$(stop)")
    b.set_title("(b) learned vs exact advantage of stopping", fontsize=8)
    b.legend(fontsize=6.5, loc="lower right")
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.5, columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(os.path.join(FIGURES, "fig_known.pdf"))
    fig.savefig(os.path.join(FIGURES, "fig_known.png"), dpi=150)
    plt.close(fig)


def fig_unknown():
    r = load_json("unknown_mix_c01.json")
    S = r["seeds"]
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.3), gridspec_kw=dict(width_ratios=[1, 1.35]))
    a = ax[0]
    g = np.array(r["dp_grid"])
    D = np.array(r["dp_D"])
    keep = (g >= -6) & (g <= 10)
    gg = g[keep]
    a.contourf(gg, gg, (D[np.ix_(keep, keep)] >= 0).T.astype(float), levels=[-0.5, 0.5, 1.5],
               colors=["#ffffff", "#dbe9fa"])
    a.contour(gg, gg, D[np.ix_(keep, keep)].T, levels=[0], colors=[INK], linewidths=1.5)
    votes = np.sum([np.array(s["rl_belief"]["policy"]) for s in S], axis=0)
    cen = np.array(r["rl_belief_centers"])
    ii, jj = np.nonzero(votes * 2 > len(S))
    a.plot(cen[ii], cen[jj], "s", ms=2.2, color=COL[6], alpha=0.85,
           label="Q-learning stops (majority of %d seeds)" % len(S))
    ii, jj = np.nonzero((votes > 0) & (votes * 2 <= len(S)))
    a.plot(cen[ii], cen[jj], "s", ms=2.2, mfc="none", mec=COL[6], mew=0.6,
           label="Q-learning stops (minority of seeds)")
    thr = np.mean([s["mix_post"]["thr"] for s in S])
    xa = np.linspace(-6, 10, 400)
    with np.errstate(invalid="ignore"):
        yb = np.log(np.exp(thr) - np.exp(xa))
    a.plot(xa, yb, "--", color=COL[1], lw=1.5, label="tuned threshold on total posterior")
    a.plot([], [], "-", color=INK, label="exact boundary (2-D DP)")
    a.set_xlim(-6, 10)
    a.set_ylim(-6, 10)
    a.set_xlabel(r"$\log O_1$ (attack with $\mu$=%g)" % r["mus"][0])
    a.set_ylabel(r"$\log O_2$ (attack with $\mu$=%g)" % r["mus"][1])
    a.set_title("(a) stopping region, unknown magnitude", fontsize=8)
    a.legend(fontsize=5.5, loc="lower left", frameon=True, framealpha=0.92, facecolor="white", edgecolor="none")
    b = ax[1]
    names = [("rl_belief", "Q-learn, 2-D belief"), ("mix_post", "total posterior"),
             ("cusum_lo", r"CUSUM $\mu$=0.5"), ("rl_ewma", "Q-learn, EWMA"),
             ("shiryaev_nom", r"Shiryaev $\mu$=1"), ("rl_post", r"Q-learn, post. $\mu$=1"),
             ("glr", "window GLR"), ("cusum_nom", r"CUSUM $\mu$=1"), ("cusum_hi", r"CUSUM $\mu$=2"),
             ("chi2w", r"$\chi^2$, window 10"), ("chi2", r"$\chi^2$, memoryless")]
    ex = np.array([[100 * (s[d]["risk"] - s["exact"]["risk"]) / s["exact"]["risk"] for s in S] for d, _ in names])
    y = np.arange(len(names))[::-1]
    rl = [d.startswith("rl") for d, _ in names]
    b.barh(y, ex.mean(axis=1), xerr=ex.std(axis=1, ddof=1), height=0.7,
           color=[COL[6] if k else COL[0] for k in rl], error_kw=dict(lw=0.8, ecolor=GREY))
    for yi, v in zip(y, ex.mean(axis=1)):
        b.text(max(v, 0) + 3, yi, "%.1f%%" % v, va="center", fontsize=6, color=INK)
    b.set_yticks(y)
    b.set_yticklabels([n for _, n in names], fontsize=6.5)
    b.set_xscale("symlog", linthresh=10)
    b.set_xlim(-1, 600)
    b.set_xlabel("excess Bayes risk over exact optimum (%, symlog axis)")
    b.set_title(r"(b) $\mu\in\{0.5, 2\}$, $c$=0.01 (5 seeds; purple = RL)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_unknown.pdf"))
    fig.savefig(os.path.join(FIGURES, "fig_unknown.png"), dpi=150)
    plt.close(fig)


def fig_game():
    r = load_json("game.json")
    MS = np.array(r["ms"])
    S = r["seeds"]
    fig, a = plt.subplots(1, 1, figsize=(3.3, 2.35))
    a.plot(MS, r["known_risk"], ":", color=GREY, lw=1.2, label=r"Bayes risk if $\mu$ were known")
    a.axhline(r["lfp"]["risk"], color=INK, ls="--", lw=1.0, label="lower bound on game value")
    a.plot(MS, r["nominal"]["R"], "-", color=COL[0], label=r"Shiryaev $\hat\mu$=1, minimax thr. (exact)")
    a.plot(MS, r["best_1d"]["R"], "-", color=COL[1],
           label=r"best 1-D rule, $\hat\mu$=%g (exact)" % r["best_1d"]["mu_hat"])
    if os.path.exists(os.path.join(os.path.dirname(FIGURES), "results", "game_upper.json")):
        u = load_json("game_upper.json")
        R = np.array([s["R"] for s in u["seeds"]])
        a.errorbar(MS, R.mean(axis=0), yerr=R.std(axis=0, ddof=1), fmt="-", color=COL[2], lw=1.5,
                   elinewidth=0.6, label="robust 2-D Bayes rule (MC)")
    for d, col, ls, lab in (("ewma_nom", COL[6], "-", r"Q-learn EWMA, trained $\mu$=1"),
                            ("ewma_lfp", COL[7], "--", "Q-learn EWMA, trained on LFP"),
                            ("ewma_uni", COL[4], "-.", "Q-learn EWMA, trained uniform")):
        R = np.array([s[d]["R"] for s in S])
        a.errorbar(MS, R.mean(axis=0), yerr=R.std(axis=0, ddof=1), fmt=ls, color=col, lw=1.2,
                   elinewidth=0.6, label=lab)
    if os.path.exists(os.path.join(os.path.dirname(FIGURES), "results", "game_robust.json")):
        g = load_json("game_robust.json")
        R = np.array([s["belief_rob"]["R"] for s in g["seeds"]])
        a.errorbar(MS, R.mean(axis=0), yerr=R.std(axis=0, ddof=1), fmt=":", color=COL[5], lw=1.5,
                   elinewidth=0.6, label="Q-learn, robust 2-D belief")
    a.set_xlabel(r"attack magnitude $\mu$ chosen by the attacker")
    a.set_ylabel(r"$R(T,\mu)$")
    a.set_ylim(0.08, 0.2)
    a.set_title(r"(5 seeds; $\rho$=%g, $c$=%g, damage $\propto\mu^2$)" % (r["rho"], r["c"]), fontsize=7)
    a.legend(fontsize=5, loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_game.pdf"))
    fig.savefig(os.path.join(FIGURES, "fig_game.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    fig_known()
    fig_unknown()
    if os.path.exists(os.path.join(os.path.dirname(FIGURES), "results", "game.json")):
        fig_game()
    print("figures written")
