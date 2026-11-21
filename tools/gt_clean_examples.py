"""Before/after figures of utils/utils_gt_clean.py on noisy train takes (kept by the cleaner), one per activity.
usage (repo root): python -W ignore tools/gt_clean_examples.py docs/gt_clean [num]"""
import copy, json, os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.getcwd())
from utils.utils_gt_clean import gt_clean_config, clean_annotation, JOINT_NAMES, BONES
from visualize_results import draw_skeleton, style_axes, COLORS

warnings.simplefilter('ignore')
out_dir, num = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
os.makedirs(out_dir, exist_ok=True)
data = '/home/jmk445/datasets/egodataset/dataset'
root = f'{data}/annotations/ego_pose/train/body/annotation'
_takes = json.load(open(f'{data}/takes.json'))
names = {t['take_uid']: t['take_name'].replace('takes/', '') for t in _takes}
tasks = {t['take_uid']: t['parent_task_name'] for t in _takes}
cfg = gt_clean_config(True)
RAW, CLEAN, FILL = '#d0453a', COLORS['pred'], '#1baf7a'


def to_arr(anno):
    frames = sorted((f for f in anno if len(anno[f])), key=int)
    X = np.full((len(frames), 17, 3), np.nan)
    filled = np.zeros((len(frames), 17), bool)
    for t, f in enumerate(frames):
        j = anno[f][0]['annotation3D']
        for k, n in enumerate(JOINT_NAMES):
            if n in j:
                X[t, k] = [j[n]['x'], j[n]['y'], j[n]['z']]
                filled[t, k] = j[n].get('filled', False)
    return np.array([int(f) for f in frames]), X, filled


def bones(X):
    a, b = np.array(BONES).T
    return np.linalg.norm(X[:, a] - X[:, b], axis=-1)


def bad_frac(X):
    L = bones(X)
    return np.nanmean((np.abs(L - np.nanmedian(L, 0)) > 0.15).any(1))


# candidates: kept, non-bouldering, long enough, noisy before and clearly better after
cands = []
for fn in sorted(os.listdir(root)):
    name = names.get(fn[:-5], fn)
    if 'bouldering' in name:
        continue
    raw = json.load(open(os.path.join(root, fn)))
    if len(raw) < 95:
        continue
    clean, stats = clean_annotation(copy.deepcopy(raw), cfg)
    if clean is None:
        continue
    ids, X0, _ = to_arr(raw)
    _, X1, F1 = to_arr(clean)
    b0, b1 = bad_frac(X0), bad_frac(X1)
    if b0 > 0.1:
        cands.append((b0 - b1, name, ids, X0, X1, F1, b0, b1, stats, tasks.get(fn[:-5], '?')))
cands.sort(key=lambda c: -c[0])
picked, acts = [], set()
for c in cands:  # one take per activity first
    act = c[-1]
    if act not in acts:
        picked.append(c); acts.add(act)
    if len(picked) == num:
        break
picked += [c for c in cands if c not in picked][:num - len(picked)]


def up_rotate(X):
    """Rotate world coordinates so the body's up direction (ankles -> nose, median) is +z."""
    v = np.nanmedian(X[:, 0] - np.nanmean(X[:, [15, 16]], 1), 0)
    up = v / np.linalg.norm(v)
    a = np.cross(up, [0, 0, 1.0]); s, c = np.linalg.norm(a), up[2]
    if s < 1e-8:
        return lambda P: P
    k = a / s; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Rm = np.eye(3) + s * K + (1 - c) * K @ K
    return lambda P: P @ Rm.T


for n, (_, name, ids, X0, X1, F1, b0, b1, stats, task) in enumerate(picked):
    L0, L1 = bones(X0), bones(X1)
    med = np.nanmedian(L0, 0)
    dev = np.abs(L0 - med)
    # worst raw frame that still exists after cleaning (not masked as a whole)
    score = np.nanmax(np.where(np.isnan(dev), -1, dev), 1)
    score[(~np.isnan(X1).any(-1)).sum(1) < 10] = -1
    t = int(np.argmax(score)); k = int(np.nanargmax(dev[t]))
    rot = up_rotate(X0)
    P0, P1 = rot(X0[t]), rot(X1[t])
    # shared 3D bounds around the cleaned pose (raw outliers may fly out of view: that's the point)
    ref = P1 if np.isfinite(P1).any() else P0
    center = np.nanmedian(ref, 0); half = max(0.9, np.nanmax(np.abs(ref - center)) * 1.1)

    fig = plt.figure(figsize=(15, 5.2), facecolor=COLORS['surface'])
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.5], left=0.01, right=0.98, top=0.82, bottom=0.12, wspace=0.12)
    for c, (P, color, title) in enumerate(((P0, RAW, 'Raw annotation'), (P1, CLEAN, 'After gt_clean'))):
        ax = fig.add_subplot(gs[0, c], projection='3d', facecolor=COLORS['surface'])
        draw_skeleton(ax, P, color, lw=2.4, ms=16)
        if c == 1:
            masked = ~np.isnan(P0).any(-1) & np.isnan(P1).any(-1)
            if masked.any():  # masked outliers: their raw position as an x
                ax.scatter(*P0[masked].T, marker='x', s=50, color=RAW, alpha=0.8, depthshade=False)
            if F1[t].any():
                ax.scatter(*P1[F1[t]].T, s=60, facecolors='none', edgecolors=FILL, linewidths=1.8, depthshade=False)
        a, b = BONES[k]
        ax.plot(*zip(P0[a], P0[b]), color=RAW, lw=4, alpha=0.25 if c else 0.0)
        ax.set_xlim(center[0] - half, center[0] + half); ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=12, azim=-60); ax.set_axis_off()
        ax.set_title(title, color=COLORS['text'], fontsize=12, loc='left')

    # bone length over time (±40 frames) for the worst bone
    ax = fig.add_subplot(gs[0, 2], facecolor=COLORS['surface'])
    lo, hi = max(0, t - 40), min(len(ids), t + 41)
    sec = (ids[lo:hi] - ids[t]) / 30.0
    ax.axhline(med[k] * 100, color=COLORS['muted'], lw=1, ls=(0, (3, 2)), label='take median')
    ax.plot(sec, L0[lo:hi, k] * 100, color=RAW, lw=1.6, marker='o', ms=3, label='raw')
    ax.plot(sec, L1[lo:hi, k] * 100, color=CLEAN, lw=2, label='after gt_clean')
    ax.axvline(0, color=COLORS['grid'], lw=1)
    a, b = BONES[k]
    ax.set_title(f'{JOINT_NAMES[a]} – {JOINT_NAMES[b]} length (cm)', color=COLORS['text'], fontsize=12, loc='left')
    ax.set_xlabel('time from shown frame (s)', color=COLORS['muted'])
    ax.legend(frameon=False, fontsize=9, loc='upper right', labelcolor=COLORS['text'])
    style_axes(ax)

    fig.legend(handles=[Line2D([], [], color=RAW, marker='x', ls='', label='masked outlier (raw position)'),
                        Line2D([], [], color=FILL, marker='o', mfc='none', ls='', label='filled by interpolation'),
                        Line2D([], [], color=RAW, lw=4, alpha=0.25, label='worst raw bone (for reference)')],
               loc='lower left', ncol=3, frameon=False, fontsize=9, labelcolor=COLORS['text'], bbox_to_anchor=(0.01, 0.0))
    fig.suptitle(f'{name} ({task})  ·  frame {ids[t]}', x=0.01, y=0.97, ha='left', fontsize=14, fontweight='bold',
                 color=COLORS['text'])
    fig.text(0.01, 0.89, f'bad-frame share {b0:.0%} → {b1:.0%}  ·  outlier joints {stats["outliers"]:,d} / '
             f'{stats["joints"]:,d}  ·  filled {stats["filled"]:,d}  ·  worst raw bone {L0[t, k] * 100:.0f} cm '
             f'(median {med[k] * 100:.0f} cm)', fontsize=10, color=COLORS['muted'])
    path = os.path.join(out_dir, f'{n + 1}_{name}_frame{ids[t]}.png')
    fig.savefig(path, dpi=110, facecolor=COLORS['surface'])
    plt.close(fig)
    print(path, f'{b0:.2f}->{b1:.2f}')
