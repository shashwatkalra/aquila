import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")


def episodes(n, H, rho, mus, pis, rng):
    tau = rng.geometric(rho, n)
    mu = np.asarray(mus, float)[rng.choice(len(mus), n, p=pis)]
    t = np.arange(1, H + 1)
    x = rng.standard_normal((n, H)) + mu[:, None] * (t[None, :] >= tau[:, None])
    y = rng.standard_normal((n, H))
    return x, y, tau, mu


def save_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def load_json(name):
    with open(os.path.join(RESULTS, name)) as fh:
        return json.load(fh)
