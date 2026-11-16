"""Noise report of utils/utils_gt_clean.py on the raw ego_pose body annotations of one split:
takes dropped, bad-frame share (bone > 15 cm off the take median) before/after, bone-length std, smoothing shift.
usage (repo root): python -W ignore tools/gt_clean_report.py train|val
"""
import json, os, sys, copy, numpy as np
sys.path.insert(0, os.getcwd())
from utils.utils_gt_clean import gt_clean_config, clean_annotation, summarize_stats, JOINT_NAMES, BONES
split = sys.argv[1]
root = f'/home/jmk445/datasets/egodataset/dataset/annotations/ego_pose/{split}/body/annotation'
meta = {t['take_uid']: t['take_name'] for t in json.load(open('/home/jmk445/datasets/egodataset/dataset/takes.json'))}
cfg = gt_clean_config(True)
def arr(anno):
    fr = sorted((f for f in anno if len(anno[f])), key=int)
    X = np.full((len(fr), 17, 3), np.nan)
    for t, f in enumerate(fr):
        j = anno[f][0]['annotation3D']
        for k, n in enumerate(JOINT_NAMES):
            if n in j: X[t, k] = [j[n]['x'], j[n]['y'], j[n]['z']]
    return X
def badfrac(X):
    a, b = np.array(BONES).T; L = np.linalg.norm(X[:, a]-X[:, b], axis=-1)
    with np.errstate(invalid='ignore'):
        return np.nanmean((np.abs(L-np.nanmedian(L, 0)) > 0.15).any(1)) if len(L) else np.nan, np.nanmean(np.nanstd(L, 0))*100
rows, stats = [], []
for fn in sorted(os.listdir(root)):
    raw = json.load(open(os.path.join(root, fn))); X0 = arr(raw)
    anno, s = clean_annotation(copy.deepcopy(raw), cfg); stats.append(s)
    b0, sd0 = badfrac(X0)
    if anno is None: rows.append((meta.get(fn[:-5], fn), len(X0), b0, sd0, None, None, None, s)); continue
    X1 = arr(anno); b1, sd1 = badfrac(X1)
    both = ~np.isnan(X0).any(-1) & ~np.isnan(X1).any(-1)
    change = np.linalg.norm(X1-X0, axis=-1)[both]*100
    rows.append((meta.get(fn[:-5], fn), len(X0), b0, sd0, b1, sd1, np.median(change), s))
print(summarize_stats(stats))
b0 = np.array([r[2] for r in rows]); kept = [r for r in rows if r[4] is not None]
print(f'{split}: takes {len(rows)}, dropped {len(rows)-len(kept)}')
print('bad-frame frac (bone >15cm off median) median/p90/max  before: %.3f %.3f %.3f' % (np.nanmedian(b0), np.nanpercentile(b0, 90), np.nanmax(b0)))
b1 = np.array([r[4] for r in kept]); print('                                         after (kept): %.3f %.3f %.3f' % (np.nanmedian(b1), np.nanpercentile(b1, 90), np.nanmax(b1)))
print('mean bone-length std [cm] before/after (kept): %.2f / %.2f' % (np.nanmean([r[3] for r in kept]), np.nanmean([r[5] for r in kept])))
print('median joint shift from smoothing [cm], kept takes: median %.2f, p90 %.2f' % (np.nanmedian([r[6] for r in kept]), np.nanpercentile([r[6] for r in kept], 90)))
dr=[(r[0].replace("takes/",""), round(r[2],2), r[1]) for r in rows if r[4] is None and "bouldering" not in r[0]]; print("dropped (non-bouldering):", len(dr), sorted(dr, key=lambda x:-x[1]))
print('kept, worst after:', sorted(((r[0], round(r[2], 2), round(r[4], 2), r[7]['outliers']) for r in kept), key=lambda x: -x[2])[:5])
