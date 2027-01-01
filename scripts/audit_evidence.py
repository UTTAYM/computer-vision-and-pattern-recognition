"""Recompute the seed 42 evidence from the matched detections, with code independent of scripts/metrics.py.

Inputs : evidence/seed42/*.csv.gz, inventory.csv, quota646_scores.csv, the two epoch-50 tables
Outputs: evidence/derived/*.csv
Arms   : E1 baseline, E2 random replay, E3_R global replay, E4_v2 fire-first replay
Run    : python scripts/audit_evidence.py   (NumPy, pandas, SciPy)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
S42, S43 = ROOT / "evidence/seed42", ROOT / "evidence/seed43"
OUT = ROOT / "evidence/derived"
OUT.mkdir(exist_ok=True)
ARMS = ["E1", "E2", "E3_R", "E4_v2"]

inv = pd.read_csv(S42 / "inventory.csv").set_index("image")
det = {a: pd.read_csv(S42 / f"{a}.csv.gz", float_precision="round_trip") for a in ARMS}
SUBSETS = {
    "low_risk": inv[inv.risk_subset == "provisional_low_risk"],
    "similarity_flagged": inv[inv.risk_subset == "similarity_flagged"],
    "full": inv,
}


def arrays(view):
    """Per arm: sorted true-positive confidences with image ids, and the maximum confidence per image."""
    pos = {im: i for i, im in enumerate(view.index)}
    out = {}
    for arm, q in det.items():
        q = q[q.image.isin(view.index)]
        ids, conf, tp = q.image.map(pos).to_numpy(), q.confidence.to_numpy(), q.is_tp.to_numpy() == 1
        peak = np.zeros(len(view))
        np.maximum.at(peak, ids, conf)
        order = np.argsort(-conf[tp], kind="stable")
        out[arm] = (ids[tp][order], conf[tp][order], peak)
    return out, view.total_boxes.eq(0).to_numpy()


# 1. Alarm counts at fixed confidence and at recall matched inside each subset
rows, flags = [], {}
for name, view in SUBSETS.items():
    data, bg = arrays(view)
    target = int((data["E1"][1] >= 0.25).sum())
    for arm in ARMS:
        ids, conf, peak = data[arm]
        for mode in ["fixed", "matched"]:
            t = 0.25 if mode == "fixed" or arm == "E1" else conf[target - 1]
            f = peak[bg] >= t
            flags[name, mode, arm] = f
            tp, boxes = int((conf >= t).sum()), int(view.total_boxes.sum())
            rows.append([name, mode, arm, t, int(f.sum()), len(f), 100 * f.mean(), tp, boxes, 100 * tp / boxes])
pd.DataFrame(rows, columns="subset mode arm threshold alarms backgrounds FAR_pct tp boxes recall_pct".split()).to_csv(
    OUT / "alarms_by_subset.csv", index=False)

# 2. All six paired contrasts, exact two-sided McNemar, unadjusted
rows = []
for name in SUBSETS:
    for mode in ["matched", "fixed"]:
        for new, ref in [("E4_v2", "E3_R"), ("E4_v2", "E2"), ("E4_v2", "E1"), ("E3_R", "E2"), ("E3_R", "E1"), ("E2", "E1")]:
            a, b = flags[name, mode, new], flags[name, mode, ref]
            i, s = int((a & ~b).sum()), int((~a & b).sum())
            p = binomtest(i, i + s, 0.5).pvalue if i + s else 1.0
            rows.append([name, mode, new, ref, int(a.sum()), int(b.sum()), int((a & b).sum()), i, s, 100 * (a.mean() - b.mean()), p])
pd.DataFrame(rows, columns="subset mode arm reference alarms_arm alarms_ref shared only_arm only_ref diff_pp exact_p".split()).to_csv(
    OUT / "paired_all_contrasts.csv", index=False)


# 3. Two-fold cross-fitting repeated over random splits (the kit uses one split, seed 6101)
def crossfit(data, bg, fold):
    res = []
    for arm in ARMS:
        ids, conf, peak = data[arm]
        alarms = tp = 0
        for j in (0, 1):
            rid, rconf, _ = data["E1"]
            target = int(((fold[rid] != j) & (rconf >= 0.25)).sum())
            t = 0.25 if arm == "E1" else conf[fold[ids] != j][target - 1]
            alarms += int((bg & (fold == j) & (peak >= t)).sum())
            tp += int(((fold[ids] == j) & (conf >= t)).sum())
        res += [alarms, tp]
    return res


summary = []
for name in ["low_risk", "full"]:
    view = SUBSETS[name]
    data, bg = arrays(view)
    rng = np.random.default_rng(20270102)
    draws = []
    for _ in range(2000):
        fold = np.empty(len(view), int)
        for mask in (bg, ~bg):
            k = np.flatnonzero(mask)
            fold[rng.permutation(k)] = np.arange(len(k)) % 2
        draws.append(crossfit(data, bg, fold))
    d = pd.DataFrame(draws, columns=[f"{a}_{m}" for a in ARMS for m in ("alarms", "tp")])
    d.to_csv(OUT / f"crossfit_2000_splits_{name}.csv", index=False)
    for a in ARMS:
        x = d[f"{a}_alarms"]
        summary.append([name, a, x.mean(), x.min(), x.quantile(.025), x.median(), x.quantile(.975), x.max(),
                        100 * d[f"{a}_tp"].mean() / view.total_boxes.sum()])
    gap = d.E4_v2_alarms - d.E3_R_alarms
    print(name, "fire-first minus global:", "fewer %.1f%%, equal %.1f%%, more %.1f%% of splits" % (
        100 * (gap < 0).mean(), 100 * (gap == 0).mean(), 100 * (gap > 0).mean()))
pd.DataFrame(summary, columns="subset arm mean min q2_5 median q97_5 max mean_recall_pct".split()).to_csv(
    OUT / "crossfit_stability.csv", index=False)

# 4. Image bootstrap with the matched threshold estimated again in every resample
rows = []
for name in ["low_risk", "full"]:
    data, bg = arrays(SUBSETS[name])
    rng = np.random.default_rng(7)
    n, bi, pi = len(bg), np.flatnonzero(bg), np.flatnonzero(~bg)
    far = []
    for _ in range(4000):
        w = np.bincount(np.r_[rng.choice(bi, len(bi)), rng.choice(pi, len(pi))], minlength=n).astype(float)
        target = w[data["E1"][0]][data["E1"][1] >= 0.25].sum()
        row = []
        for arm in ARMS:
            ids, conf, peak = data[arm]
            t = 0.25 if arm == "E1" else conf[np.searchsorted(np.cumsum(w[ids]), target)]
            row.append(100 * w[bg & (peak >= t)].sum() / len(bi))
        far.append(row)
    far = pd.DataFrame(far, columns=ARMS)
    for new, ref in [("E4_v2", "E3_R"), ("E4_v2", "E2"), ("E4_v2", "E1"), ("E3_R", "E1"), ("E2", "E1")]:
        lo, hi = np.percentile(far[new] - far[ref], [2.5, 97.5])
        rows.append([name, new, ref, lo, hi])
pd.DataFrame(rows, columns="subset arm reference lo95_pp hi95_pp".split()).to_csv(
    OUT / "bootstrap_threshold_reestimated.csv", index=False)

# 5. Fire quota statistics that follow from the 646 stored fire scores
q = pd.read_csv(ROOT / "evidence/quota646_scores.csv")
f = np.sort(q[q.assigned_class == "fire"].assigned_class_confidence.to_numpy())[::-1]
pd.DataFrame([[k, f[k - 1], np.median(f[:k]), f[:k].mean(), int((f[:k] < .01).sum())] for k in (74, 200, 646)],
             columns="fire_quota min median mean below_0_01".split()).to_csv(OUT / "fire_quota_check.csv", index=False)

# 6. Epoch-50 training-log metrics by seed, in percentage points relative to the same-seed baseline
a = pd.read_csv(S42 / "Table_Epoch50_Ablation.csv").set_index("experiment")
b = pd.read_csv(S43 / "epoch50_reported.csv").set_index("arm")[["precision", "recall", "mAP50", "mAP50_95"]]
a.columns = b.columns
t = pd.concat({42: a, 43: b}, names=["seed", "arm"])
for c in b.columns:
    t[c + "_minus_baseline_pp"] = 100 * (t[c] - t[c].groupby("seed").transform("first"))
t.round(5).to_csv(OUT / "epoch50_by_seed.csv")
print("written to", OUT)
