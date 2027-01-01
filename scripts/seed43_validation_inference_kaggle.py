# CELL 61L: SEED 43 VALIDATION INFERENCE. No training. No test images. GPU T4 and Internet ON.
import os, json, glob, hashlib, zipfile, shutil, logging, subprocess, sys, gc
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest

W = Path('/kaggle/working'); OUT = W/'Seed43_Validation'; OUT.mkdir(exist_ok=True)
PRIVATE = 'uttampanday11223344/firesmoke-review-61-79bd31'
DFIRE = 'sayedgamal99/smoke-fire-detection-yolo'
ARMS = ['E1', 'E3_R', 'E4_v2', 'Retained']
LOGGED = {'E1': (.74293, .67487, .74191, .43088), 'E3_R': (.75576, .68090, .74683, .43460),
          'E4_v2': (.76322, .67191, .74625, .42984), 'Retained': (.76929, .66341, .74252, .42997)}
INV_SHA = '1caf1c813df50370974da7d08de19f4e3a903d6ada8f0b463cbf8391f63e2e51'
LINES = []
def say(*a):
    t = ' '.join(str(x) for x in a); LINES.append(t); print(t, flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
say('===== COPY FROM HERE =====')

# 1. Find the FireSmoke61 project: working folder, attached inputs, then the private dataset
def walk(base):
    for d, sub, files in os.walk(base):
        sub[:] = [s for s in sub if s not in ('images', 'labels')]
        yield Path(d), files
def project(base):
    zips = []
    for d, files in walk(base):
        if d.name == 'seed_43' and d.parent.name == 'training':
            r = d.parents[1]
            if all((r/'training/seed_43'/a/'weights/last.pt').is_file() for a in ARMS) and (r/'inputs').is_dir(): return r
        zips += [d/f for f in files if f.endswith('.zip') and 'FireSmoke61' in f]
    for z in zips:
        with zipfile.ZipFile(z) as q:
            keep = [n for n in q.namelist() if 'training/seed_43/' in n or 'inputs/' in n or n.endswith('checksums.json')]
            if any(n.endswith('seed_43/E1/weights/last.pt') for n in keep):
                dest = W/'FS61_restored'; shutil.rmtree(dest, ignore_errors=True); q.extractall(dest, keep)
                return project(dest)
root = project(W) or project('/kaggle/input')
if root is None:
    import kagglehub
    root = project(kagglehub.dataset_download(PRIVATE))
assert root, 'FireSmoke61 not found. Add your private dataset with + Add Input, then run again.'
say('Project:', root)

# 2. Verify checkpoints, logs and validation records
D = root/'training/seed_43'; F = root/'inputs'
H = json.loads((root/'checksums.json').read_text()) if (root/'checksums.json').is_file() else {}
def check(p):
    k = p.relative_to(root).as_posix()
    if k in H: assert sha(p) == H[k], 'Hash mismatch: ' + k
    return k in H
covered = 0; weights = {}
for a in ARMS:
    pr = json.loads((D/a/'progress.json').read_text())
    assert (pr['arm'], pr['seed'], pr['epoch']) == (a, 43, 50), a
    for k in ('last', 'best'):
        p = D/a/'weights'/(k + '.pt'); assert sha(p) == pr[k + '_sha256'], (a, k)
        weights[k, a] = p; covered += check(p)
    t = pd.read_csv(D/a/'results.csv'); t.columns = t.columns.str.strip(); covered += check(D/a/'results.csv')
    assert t.epoch.tolist() == list(range(1, 51)), a
    m = t[['metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)']]
    assert np.allclose(m.iloc[-1], LOGGED[a], rtol=0, atol=6e-6), ('log differs', a)
    t.to_csv(OUT/(a + '_history.csv'), index=False)
    say(a, '| 50 epochs | best epoch', int(t.epoch[m.iloc[:, 3].idxmax()]), '| last', pr['last_sha256'][:12], '| best', pr['best_sha256'][:12])
inv = pd.read_csv(F/'validation_inventory_recovered.csv').sort_values('image').set_index('image')
gt = pd.read_csv(F/'validation_ground_truth_boxes.csv'); names = json.loads((F/'validation_source_mapping.json').read_text())
for f in ('validation_inventory_recovered.csv', 'validation_ground_truth_boxes.csv', 'validation_source_mapping.json'): covered += check(F/f)
key = '\n'.join(f'{a},{int(b)},{c}' for a, b, c in zip(inv.index, inv.total_boxes, inv.risk_subset))
assert hashlib.sha256(key.encode()).hexdigest() == INV_SHA, 'Inventory differs from seed 42'
assert (gt.groupby('image').size().reindex(inv.index, fill_value=0) == inv.total_boxes).all()
say('Validation:', len(inv), 'images,', len(gt), 'boxes,', int(inv.total_boxes.eq(0).sum()), 'backgrounds, same inventory as seed 42 | files in checksum list:', covered, 'of 15')

# 3. Validation images and Ultralytics 8.4.201
found = [p for n in range(5) for p in glob.glob('/kaggle/input/' + '*/'*n + 'data/val/images')]
if not found:
    import kagglehub
    found = [str(Path(kagglehub.dataset_download(DFIRE))/'data/val/images')]
V = Path(found[0]); ids = inv.index.tolist()
assert all((V/names[i]).is_file() for i in ids), 'Validation images missing in ' + str(V)
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.201'])
import torch, ultralytics
from ultralytics import YOLO
logging.getLogger('ultralytics').setLevel(logging.ERROR)
assert torch.cuda.is_available(), 'Turn on the GPU: Settings, Accelerator, GPU T4'
say('Ultralytics', ultralytics.__version__, '| PyTorch', torch.__version__, '|', torch.cuda.get_device_name(0))

# 4. Inference and greedy class-aware matching at IoU 0.50, same settings and batches as seed 42
for s, w in (('x', 'width'), ('y', 'height')):
    gt[s + '1'] = gt[s + '_center'] - gt[w]/2; gt[s + '2'] = gt[s + '_center'] + gt[w]/2
boxes = {k: g[['x1', 'y1', 'x2', 'y2']].to_numpy(float) for k, g in gt.groupby(['image', 'class_id'])}
def match(im, r):
    b = r.boxes.cpu(); xy = b.xyxyn.numpy().astype(float); cl = b.cls.numpy().astype(int); cf = b.conf.numpy()
    used = {0: set(), 1: set()}; rows = []
    for i in np.argsort(-cf, kind='stable'):
        c = int(cl[i]); g = boxes.get((im, c)); hit = 0
        if g is not None:
            p = xy[i]; wh = np.maximum(0, np.minimum(g[:, 2:], p[2:]) - np.maximum(g[:, :2], p[:2])).prod(1)
            iou = wh/np.maximum(1e-12, (g[:, 2:] - g[:, :2]).prod(1) + (p[2:] - p[:2]).prod() - wh)
            iou[list(used[c])] = -1; j = int(iou.argmax())
            if iou[j] >= .5: used[c].add(j); hit = 1
        rows.append([im, float(cf[i]), hit, c])
    return rows
def predict(kind, arm):
    f = OUT/f'{kind}_{arm}.csv.gz'; tag = OUT/f'{kind}_{arm}.sha'
    if f.is_file() and tag.is_file() and tag.read_text() == sha(weights[kind, arm]): return pd.read_csv(f)
    model = YOLO(str(weights[kind, arm])); assert list(model.names.values()) == ['smoke', 'fire']
    rows = []
    for i in range(0, len(ids), 16):
        g = ids[i:i + 16]
        res = model.predict([str(V/names[n]) for n in g], device=0, batch=16, conf=.001, iou=.7, max_det=300, imgsz=512, augment=False, agnostic_nms=False, verbose=False, save=False)
        assert [Path(r.path).name for r in res] == [names[n] for n in g]
        for n, r in zip(g, res): rows += match(n, r)
    q = pd.DataFrame(rows, columns=['image', 'confidence', 'is_tp', 'class_id'])
    q.to_csv(f, index=False); tag.write_text(sha(weights[kind, arm]))
    del model; gc.collect(); torch.cuda.empty_cache()
    print('done', kind, arm, len(q), 'detections', flush=True)
    return pd.read_csv(f)

# 5. Alarm counts: fixed 0.25, matched recall, two-fold cross-fitting (fold seed 6101, as for seed 42)
SUB = {'low': inv[inv.risk_subset == 'provisional_low_risk'], 'flagged': inv[inv.risk_subset == 'similarity_flagged'], 'full': inv}
PAIRS = [('E4_v2', 'E3_R'), ('E4_v2', 'Retained'), ('E4_v2', 'E1'), ('E3_R', 'Retained'), ('E3_R', 'E1'), ('Retained', 'E1')]
def evaluate(pred):
    rows, tests = [], []
    for s, v in SUB.items():
        fold = pd.Series(-1, index=v.index); rng = np.random.default_rng(6101)
        for _, g in v.groupby(v.total_boxes.eq(0)): fold.loc[rng.permutation(g.index.to_numpy())] = np.arange(len(g)) % 2
        for mode in ('fixed', 'matched', 'crossfit'):
            flag = {}
            for a, q in pred.items():
                parts, tp, cuts = [], 0, []
                for j in ((0, 1) if mode == 'crossfit' else (None,)):
                    cal, ev = (v, v) if j is None else (v[fold != j], v[fold == j])
                    e = pred['E1']; n = int(e[e.image.isin(cal.index) & (e.confidence >= .25)].is_tp.sum())
                    c = .25
                    if mode != 'fixed' and a != 'E1':
                        c = np.sort(q[q.image.isin(cal.index) & q.is_tp.eq(1)].confidence.to_numpy())[::-1][n - 1]
                    d = q[q.image.isin(ev.index) & (q.confidence >= c)]; bg = ev.index[ev.total_boxes == 0]
                    parts.append(pd.Series(bg.isin(d.image), index=bg)); tp += int(d.is_tp.sum()); cuts.append(round(float(c), 4))
                flag[a] = pd.concat(parts).sort_index(); nb = int(v.total_boxes.sum())
                rows.append([s, mode, a, int(flag[a].sum()), len(flag[a]), round(100*flag[a].mean(), 3), tp, nb, round(100*tp/nb, 2), '/'.join(map(str, cuts))])
            for a, b in PAIRS:
                if a in flag and b in flag:
                    x, y = int((flag[a] & ~flag[b]).sum()), int((~flag[a] & flag[b]).sum())
                    tests.append([s, mode, a, b, x, y, round(binomtest(x, x + y, .5).pvalue, 4) if x + y else 1.0])
    return (pd.DataFrame(rows, columns=['subset', 'mode', 'arm', 'alarms', 'backgrounds', 'FAR_pct', 'tp', 'boxes', 'recall_pct', 'threshold']),
            pd.DataFrame(tests, columns=['subset', 'mode', 'arm', 'reference', 'only_arm', 'only_ref', 'exact_p']))
for kind, label in (('last', 'EPOCH 50 CHECKPOINTS (planned analysis)'), ('best', 'BEST CHECKPOINTS (same rule as seed 42)')):
    pred = {a: predict(kind, a) for a in ARMS}
    m, t = evaluate(pred); m.to_csv(OUT/f'{kind}_metrics.csv', index=False); t.to_csv(OUT/f'{kind}_paired.csv', index=False)
    say('\n' + label); say('detections:', {a: len(q) for a, q in pred.items()})
    say(m.to_string(index=False)); say(t[t['mode'] != 'fixed'].to_string(index=False))

# 6. Save everything in one ZIP
say('\nSTATUS: COMPLETE | training: no | test images: no'); say('===== COPY UNTIL HERE =====')
(OUT/'report.txt').write_text('\n'.join(LINES))
z = shutil.make_archive(str(W/'Seed43_Validation'), 'zip', OUT)
from IPython.display import FileLink, display
print('Download and upload this file to Claude:', z, sha(z)); os.chdir(W); display(FileLink('Seed43_Validation.zip'))
