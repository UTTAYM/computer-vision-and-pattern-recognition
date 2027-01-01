"""Recount seed 42 and seed 43 from the matched detections and compare the two seeds.

Independent of the Kaggle cell. Outputs go to evidence/derived/.
Runs: (42, best), (43, best), (43, epoch50). Recall is matched inside each run and image subset to the
same-seed baseline at confidence 0.25.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
E42, E43, OUT = ROOT / "evidence/seed42", ROOT / "evidence/seed43", ROOT / "evidence/derived"
LABEL = {"E1": "baseline", "E2": "random", "E3_R": "global", "E4_v2": "fire_first", "Retained": "retained"}
A42, A43 = ["E1", "E2", "E3_R", "E4_v2"], ["E1", "E3_R", "E4_v2", "Retained"]
RUNS = {
    (42, "best"): {LABEL[a]: E42 / f"{a}.csv.gz" for a in A42},
    (43, "best"): {LABEL[a]: E43 / f"best_{a}.csv.gz" for a in A43},
    (43, "epoch50"): {LABEL[a]: E43 / f"last_{a}.csv.gz" for a in A43},
}
inv = pd.read_csv(E42 / "inventory.csv").set_index("image")
SUB = {"low_risk": inv[inv.risk_subset == "provisional_low_risk"],
       "similarity_flagged": inv[inv.risk_subset == "similarity_flagged"], "full": inv}
det = {r: {a: pd.read_csv(p) for a, p in d.items()} for r, d in RUNS.items()}


def arrays(run, view):
    pos = {im: i for i, im in enumerate(view.index)}
    out = {}
    for arm, q in det[run].items():
        q = q[q.image.isin(view.index)]
        ids, conf, tp = q.image.map(pos).to_numpy(), q.confidence.to_numpy(), q.is_tp.to_numpy() == 1
        peak = np.zeros(len(view))
        np.maximum.at(peak, ids, conf)
        o = np.argsort(-conf[tp], kind="stable")
        out[arm] = (ids[tp][o], conf[tp][o], peak)
    return out


def folds(bg, rng):
    f = np.empty(len(bg), int)
    for m in (bg, ~bg):
        k = np.flatnonzero(m)
        f[rng.permutation(k)] = np.arange(len(k)) % 2
    return f


def crossfit(data, bg, f):
    rid, rconf, _ = data["baseline"]
    res = {}
    for arm, (ids, conf, peak) in data.items():
        alarms = 0
        for j in (0, 1):
            target = int(((f[rid] != j) & (rconf >= .25)).sum())
            t = .25 if arm == "baseline" else conf[f[ids] != j][target - 1]
            alarms += int((bg & (f == j) & (peak >= t)).sum())
        res[arm] = alarms
    return res


count, tests, stab, flags, curve = [], [], [], {}, []
for run in RUNS:
    for s, view in SUB.items():
        bg, boxes = view.total_boxes.eq(0).to_numpy(), int(view.total_boxes.sum())
        data = arrays(run, view)
        target = int((data["baseline"][1] >= .25).sum())
        for arm, (ids, conf, peak) in data.items():
            for mode in ("fixed", "matched"):
                t = .25 if mode == "fixed" or arm == "baseline" else conf[target - 1]
                f = peak[bg] >= t
                flags[run, s, mode, arm] = f
                tp = int((conf >= t).sum())
                count.append([*run, s, mode, arm, t, int(f.sum()), len(f), 100 * f.mean(), tp, boxes, 100 * tp / boxes])
            for k in range(int(.50 * boxes), int(.82 * boxes) + 1, 2):
                if k <= len(conf):
                    curve.append([*run, s, arm, 100 * k / boxes, 100 * (peak[bg] >= conf[k - 1]).mean()])
        # image bootstrap, threshold estimated again in every resample
        rng = np.random.default_rng(7)
        bi, pi, far = np.flatnonzero(bg), np.flatnonzero(~bg), []
        for _ in range(4000):
            w = np.bincount(np.r_[rng.choice(bi, len(bi)), rng.choice(pi, len(pi))], minlength=len(bg)).astype(float)
            tt = w[data["baseline"][0]][data["baseline"][1] >= .25].sum()
            row = []
            for arm, (ids, conf, peak) in data.items():
                c = np.cumsum(w[ids])
                t = .25 if arm == "baseline" else conf[min(np.searchsorted(c, tt), len(conf) - 1)]
                row.append(100 * w[bg & (peak >= t)].sum() / len(bi))
            far.append(row)
        far = pd.DataFrame(far, columns=list(data))
        flags[run, s, "boot"] = far
        arms = list(data)
        for x in range(len(arms)):
            for y in range(x):
                a, b = arms[x], arms[y]
                fa, fb = flags[run, s, "matched", a], flags[run, s, "matched", b]
                i, k = int((fa & ~fb).sum()), int((~fa & fb).sum())
                lo, hi = np.percentile(far[a] - far[b], [2.5, 97.5])
                tests.append([*run, s, a, b, int(fa.sum()), int(fb.sum()), int((fa & fb).sum()), i, k,
                              100 * (fa.mean() - fb.mean()), lo, hi, binomtest(i, i + k, .5).pvalue if i + k else 1.])
        rng = np.random.default_rng(20270102)
        d = pd.DataFrame([crossfit(data, bg, folds(bg, rng)) for _ in range(2000)])
        g = d.fire_first - d["global"]
        for arm in data:
            stab.append([*run, s, arm, d[arm].mean(), d[arm].quantile(.025), d[arm].quantile(.975),
                         100 * (d[arm] < d.baseline).mean(), 100 * (g < 0).mean(), 100 * (g > 0).mean()])

C = pd.DataFrame(count, columns="seed checkpoint subset mode arm threshold alarms backgrounds FAR_pct tp boxes recall_pct".split())
T = pd.DataFrame(tests, columns="seed checkpoint subset arm reference alarms_arm alarms_ref shared only_arm only_ref diff_pp lo95 hi95 exact_p".split())


def holm(x):
    x = np.asarray(x)
    i, o = np.argsort(x), np.empty(len(x))
    o[i] = np.minimum(1, np.maximum.accumulate(x[i] * np.arange(len(x), 0, -1)))
    return o


T["holm_within_subset"] = T.groupby(["seed", "checkpoint", "subset"]).exact_p.transform(holm)
C.to_csv(OUT / "alarms_by_seed.csv", index=False)
T.to_csv(OUT / "contrasts_by_seed.csv", index=False)
pd.DataFrame(stab, columns="seed checkpoint subset arm mean_alarms q2_5 q97_5 pct_splits_below_baseline pct_firefirst_below_global pct_firefirst_above_global".split()).to_csv(
    OUT / "crossfit_stability_by_seed.csv", index=False)
pd.DataFrame(curve, columns="seed checkpoint subset arm recall_pct FAR_pct".split()).round(4).to_csv(OUT / "far_recall_curves.csv.gz", index=False)

# Same arm, different seed: how many alarm images are shared, and the mean difference over the two runs
rows, mean = [], []
for ck in ("best", "epoch50"):
    for s in SUB:
        for arm in ("baseline", "global", "fire_first"):
            a, b = flags[(42, "best"), s, "matched", arm], flags[(43, ck), s, "matched", arm]
            rows.append([ck, s, arm, int(a.sum()), int(b.sum()), int((a & b).sum())])
        for arm, ref in (("global", "baseline"), ("fire_first", "baseline"), ("fire_first", "global")):
            f = [flags[r, s, "matched", arm].astype(int) - flags[r, s, "matched", ref].astype(int) for r in ((42, "best"), (43, ck))]
            v = sum(f) / 2
            rng = np.random.default_rng(11)
            b = [100 * v[rng.integers(0, len(v), len(v))].mean() for _ in range(10000)]
            mean.append([ck, s, arm, ref, 100 * f[0].mean(), 100 * f[1].mean(), 100 * v.mean(), *np.percentile(b, [2.5, 97.5])])
pd.DataFrame(rows, columns="seed43_checkpoint subset arm alarms_42 alarms_43 shared".split()).to_csv(OUT / "alarm_overlap_between_seeds.csv", index=False)
pd.DataFrame(mean, columns="seed43_checkpoint subset arm reference diff42_pp diff43_pp mean_pp lo95_images hi95_images".split()).to_csv(
    OUT / "mean_difference_two_runs.csv", index=False)
print("done")
