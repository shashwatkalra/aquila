import time

from aquila import bayes, common


def main():
    out = dict(known=[], mixture=[])
    for step in (0.25, 0.125, 0.05, 0.01, 0.005):
        t = time.time()
        r = bayes.solve_known(1.0, 0.02, 0.01, step=step)
        out["known"].append(dict(step=step, risk=r["risk"], ustar=r["ustar"], sec=time.time() - t))
        print("1-D", step, r["risk"], flush=True)
    for step in (0.25, 0.1667, 0.125, 0.1):
        t = time.time()
        r = bayes.solve_mixture((0.5, 2.0), (0.5, 0.5), 0.02, 0.01, step=step)
        out["mixture"].append(dict(step=step, risk=r["risk"], sec=time.time() - t))
        print("2-D", step, r["risk"], round(time.time() - t, 1), flush=True)
    common.save_json(out, "grid.json")


if __name__ == "__main__":
    main()
