"""Bootstrap confidence intervals for the relative error of evaluate.py (review: test-set sampling error).

Their relative error of a type is sum|e| / sum|u| over the masked points of all its prompts. The prompts of each type
are resampled with replacement (independently per type); the 2.5 and 97.5 percentiles of the resampled per-type,
mean-over-type and median-over-type errors give 95% intervals. This covers the sampling of the 500 test prompts per
type, not the variation between training runs.

usage: python bootstrap_ci.py <eval dir with result_dict.pkl> [n_resamples]   -> <eval dir>/bootstrap.json
"""
import json
import os
import pickle
import sys

import numpy as np


def prompt_sums(pred, gt, mask):
    m = mask.astype(bool)
    return (np.sum(np.linalg.norm(pred - gt, axis=-1) * m, axis=-1), np.sum(np.linalg.norm(gt, axis=-1) * m, axis=-1))


def bootstrap(rd, n_boot=2000, seed=0):
    types = sorted({k[0] for k in rd})
    demos = sorted({k[2] for k in rd if len(k) == 4 and k[1] == "pred"})
    rng = np.random.default_rng(seed)
    out = {"n_resamples": n_boot, "interval": "percentile 95%", "per_type": {}, "mean_over_types": {},
           "median_over_types": {}}
    for n in demos:
        boot, point = np.zeros((n_boot, len(types))), np.zeros(len(types))
        for j, t in enumerate(types):
            e, u = prompt_sums(rd[(t, "pred", n, -1)], rd[(t, "ground_truth")], rd[(t, "mask")])
            point[j] = e.sum() / u.sum()
            ii = rng.integers(0, len(e), size=(n_boot, len(e)))
            boot[:, j] = e[ii].sum(1) / u[ii].sum(1)
            out["per_type"].setdefault(t, {})[str(n)] = {"point": float(point[j]),
                                                         "ci": [float(x) for x in np.percentile(boot[:, j], [2.5, 97.5])]}
        out["mean_over_types"][str(n)] = {"point": float(point.mean()),
                                          "ci": [float(x) for x in np.percentile(boot.mean(1), [2.5, 97.5])]}
        out["median_over_types"][str(n)] = {"point": float(np.median(point)),
                                            "ci": [float(x) for x in np.percentile(np.median(boot, 1), [2.5, 97.5])]}
    return out


if __name__ == "__main__":
    d = sys.argv[1]
    rd = pickle.load(open(os.path.join(d, "result_dict.pkl"), "rb"))
    res = bootstrap(rd, int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
    json.dump(res, open(os.path.join(d, "bootstrap.json"), "w"), indent=1)
    print(d, {n: (round(v["point"], 4), [round(x, 4) for x in v["ci"]]) for n, v in res["mean_over_types"].items()})
