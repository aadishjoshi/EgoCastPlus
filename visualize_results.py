"""Visualize EgoCast 3D body-pose predictions.

Reads the {split}_pred.json / {split}_gt.json / {split}_baseline.json files written by
main_test_egocast.py and renders, per take:
  * one PNG per frame: ego (Aria) RGB frame | orbiting 3D view (GT vs prediction, baseline
    ghost, joint-error tethers, floor shadows, head trails) | bird's-eye trajectory | MPJPE timeline
  * an animated GIF of those frames
and a summary/ folder with per-joint and per-take error charts plus metrics.json.

Example:
    python visualize_results.py --num_takes 4 --select worst
    python visualize_results.py --takes uniandes_dance_016_42 --stride 2 --no_gif
"""
import os
import json
import warnings
import argparse
from functools import partial
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings('ignore', category=RuntimeWarning)  # nanmean over fully-invisible frames

JOINT_NAMES = ['nose', 'left-eye', 'right-eye', 'left-ear', 'right-ear', 'left-shoulder', 'right-shoulder',
               'left-elbow', 'right-elbow', 'left-wrist', 'right-wrist', 'left-hip', 'right-hip',
               'left-knee', 'right-knee', 'left-ankle', 'right-ankle']
# (joint_a, joint_b, side) -- side: 'c' center, 'l' left, 'r' right
BONES = [(0, 1, 'c'), (0, 2, 'c'), (1, 3, 'l'), (2, 4, 'r'),
         (5, 6, 'c'), (11, 12, 'c'), (5, 11, 'l'), (6, 12, 'r'),
         (5, 7, 'l'), (7, 9, 'l'), (6, 8, 'r'), (8, 10, 'r'),
         (11, 13, 'l'), (13, 15, 'l'), (12, 14, 'r'), (14, 16, 'r')]
L_HIP, R_HIP, L_ANKLE, R_ANKLE, NOSE = 11, 12, 15, 16, 0

# Validated categorical slots 1-3 (blue / orange / aqua) + neutral ink for GT.
COLORS = {
    'gt': '#52514e',
    'pred': '#2a78d6',
    'baseline': '#eb6834',
    'tether': '#a3a29c',
    'surface': '#fcfcfb',
    'grid': '#d9d8d4',
    'text': '#0b0b0b',
    'muted': '#7a7974',
}
# Left limbs drawn slightly lighter so left/right reads without a second hue.
SIDE_ALPHA = {'c': 1.0, 'l': 0.65, 'r': 1.0}

ACTIVITIES = ['dance', 'basketball', 'soccer', 'cooking', 'bike', 'music', 'piano', 'guitar', 'violin',
              'covid', 'climbing', 'bouldering', 'health', 'cpr']


def activity_of(take_name):
    name = take_name.lower()
    for a in ACTIVITIES:
        if a in name:
            return a
    return 'other'


def to_array(frames):
    """list of 17x3 (possibly None/NaN) -> float array (T, 17, 3) with NaN for invisible joints."""
    out = np.full((len(frames), len(JOINT_NAMES), 3), np.nan)
    for t, joints in enumerate(frames):
        for j, p in enumerate(joints):
            if p is not None:
                out[t, j] = [np.nan if v is None else v for v in p]
    return out


def to_display(x):
    """Data frame has -X as up. Map (x, y, z) -> (z, y, -x): right-handed, display Z up."""
    return np.stack([x[..., 2], x[..., 1], -x[..., 0]], axis=-1)


def hip_mid(x):
    return 0.5 * (x[..., L_HIP, :] + x[..., R_HIP, :])


def mpjpe(a, b):
    """Per-frame mean joint error over joints visible in both (NaN if none)."""
    d = np.linalg.norm(a - b, axis=-1)
    with np.errstate(invalid='ignore'):
        return np.nanmean(d, axis=-1) if d.ndim > 1 else d


def root_align(src, ref, fallback):
    """Translate src so its hip-center matches ref's (or fallback's when ref hips are invisible)."""
    target = hip_mid(ref)
    missing = np.isnan(target).any(-1)
    target[missing] = hip_mid(fallback)[missing]
    return src - hip_mid(src)[:, None] + target[:, None]


def load_take(uid, data, has_baseline):
    gt_take = data['gt'][uid]
    keys = sorted(gt_take['body'], key=int)
    take = {
        'uid': uid,
        'name': gt_take['take_name'].replace('takes/', ''),
        'frames': keys,
        'gt': to_display(to_array([gt_take['body'][k] for k in keys])),
        'pred': to_display(to_array([data['pred'][uid]['body'][k] for k in keys])),
    }
    take['err_pred'] = mpjpe(take['pred'], take['gt'])
    take['err_pred_ra'] = mpjpe(root_align(take['pred'], take['gt'], take['pred']), take['gt'])
    if has_baseline:
        raw = to_display(to_array([data['baseline'][uid]['body'][k] for k in keys]))
        take['baseline'] = root_align(raw, take['gt'], take['pred'])
        take['err_base'] = mpjpe(take['baseline'], take['gt'])
    return take


def nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float('nan')


# ----------------------------------------------------------------------------- drawing

def draw_skeleton(ax, pose, color, lw=2.0, alpha=1.0, ms=18, zorder=3):
    for a, b, side in BONES:
        p, q = pose[a], pose[b]
        if np.isnan(p).any() or np.isnan(q).any():
            continue
        ax.plot(*zip(p, q), color=color, lw=lw, alpha=alpha * SIDE_ALPHA[side], solid_capstyle='round', zorder=zorder)
    vis = ~np.isnan(pose).any(-1)
    if vis.any():
        ax.scatter(*pose[vis].T, s=ms, color=color, alpha=alpha, edgecolors=COLORS['surface'], linewidths=0.8,
                   depthshade=False, zorder=zorder + 1)


def draw_shadow(ax, pose, floor_z, color):
    shadow = pose.copy()
    shadow[:, 2] = floor_z
    for a, b, _ in BONES:
        p, q = shadow[a], shadow[b]
        if np.isnan(p).any() or np.isnan(q).any():
            continue
        ax.plot(*zip(p, q), color=color, lw=3.0, alpha=0.12, solid_capstyle='round', zorder=1)


def draw_floor(ax, center, half, floor_z, step=0.5):
    lo, hi = center[:2] - half, center[:2] + half
    for x in np.arange(np.floor(lo[0] / step) * step, hi[0] + 1e-6, step):
        ax.plot([x, x], [lo[1], hi[1]], [floor_z, floor_z], color=COLORS['grid'], lw=0.6, zorder=0)
    for y in np.arange(np.floor(lo[1] / step) * step, hi[1] + 1e-6, step):
        ax.plot([lo[0], hi[0]], [y, y], [floor_z, floor_z], color=COLORS['grid'], lw=0.6, zorder=0)


def draw_trail(ax, track, color, t, length):
    seg = track[max(0, t - length):t + 1]
    seg = seg[~np.isnan(seg).any(-1)]
    for i in range(1, len(seg)):
        ax.plot(*zip(seg[i - 1], seg[i]), color=color, lw=1.5, alpha=0.1 + 0.6 * i / len(seg), zorder=2)


def take_bounds(take):
    pts = np.concatenate([take['gt'].reshape(-1, 3), take['pred'].reshape(-1, 3)])
    pts = pts[~np.isnan(pts).any(-1)]
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    center = 0.5 * (lo + hi)
    half = max(0.9, 0.5 * float((hi - lo).max()) + 0.1)
    # GT ankles are often unannotated (e.g. seated takes), so use GT and predicted ankles together
    feet = np.concatenate([take[k][:, [L_ANKLE, R_ANKLE], 2].ravel() for k in ('gt', 'pred')])
    feet = feet[np.isfinite(feet)]
    floor_z = min(np.percentile(feet, 2) if len(feet) else lo[2], lo[2]) - 0.05
    half = max(half, 0.5 * (hi[2] - floor_z) + 0.05)  # z-range [floor, floor + 2*half] must fit the head
    return center, half, floor_z


def render_take(take, out_dir, image_root, stride, max_frames, trail, orbit, dpi, show_baseline):
    take_dir = os.path.join(out_dir, take['name'])
    os.makedirs(take_dir, exist_ok=True)
    center, half, floor_z = take_bounds(take)
    has_base = show_baseline and 'baseline' in take
    T = len(take['frames'])
    idxs = list(range(0, T, stride))[:max_frames] if max_frames else list(range(0, T, stride))
    frame_ids = np.array([int(f) for f in take['frames']])
    gt_head, pr_head = take['gt'][:, NOSE], take['pred'][:, NOSE]
    gt_root, pr_root = hip_mid(take['gt']), hip_mid(take['pred'])
    roots = np.concatenate([gt_root, pr_root])[:, :2]
    roots = roots[~np.isnan(roots).any(-1)]
    top_c = 0.5 * (roots.min(0) + roots.max(0)) if len(roots) else center[:2]
    top_half = max(0.4, 0.5 * float((roots.max(0) - roots.min(0)).max()) + 0.15) if len(roots) else half
    y_max = np.nanmax([np.nanmax(take['err_pred']) if np.isfinite(take['err_pred']).any() else 0.5,
                       np.nanmax(take['err_base']) if has_base and np.isfinite(take['err_base']).any() else 0]) * 1.1

    paths = []
    for n, t in enumerate(idxs):
        fig = plt.figure(figsize=(16, 7), dpi=dpi, facecolor=COLORS['surface'])
        gs = GridSpec(2, 3, figure=fig, width_ratios=[0.9, 1.6, 0.9], height_ratios=[1, 1],
                      left=0.02, right=0.98, top=0.86, bottom=0.08, wspace=0.08, hspace=0.4)

        # --- ego view
        ax_img = fig.add_subplot(gs[:, 0])
        img_path = os.path.join(image_root, take['uid'], f"{take['frames'][t]}.png") if image_root else None
        if img_path and os.path.exists(img_path):
            ax_img.imshow(Image.open(img_path))
        else:
            ax_img.text(0.5, 0.5, 'ego frame\nnot found', ha='center', va='center', color=COLORS['muted'],
                        transform=ax_img.transAxes)
        ax_img.set_title('Ego view (Aria RGB)', fontsize=11, color=COLORS['text'], loc='left')
        ax_img.axis('off')

        # --- 3D view
        ax = fig.add_subplot(gs[:, 1], projection='3d', facecolor=COLORS['surface'])
        draw_floor(ax, center, half, floor_z)
        draw_shadow(ax, take['gt'][t], floor_z, COLORS['gt'])
        draw_shadow(ax, take['pred'][t], floor_z, COLORS['pred'])
        draw_trail(ax, gt_head, COLORS['gt'], t, trail)
        draw_trail(ax, pr_head, COLORS['pred'], t, trail)
        if has_base:
            draw_skeleton(ax, take['baseline'][t], COLORS['baseline'], lw=1.5, alpha=0.45, ms=8, zorder=2)
        for j in range(len(JOINT_NAMES)):  # error tethers: GT joint -> predicted joint
            g, p = take['gt'][t, j], take['pred'][t, j]
            if not (np.isnan(g).any() or np.isnan(p).any()):
                ax.plot(*zip(g, p), color=COLORS['tether'], lw=0.8, ls=(0, (2, 2)), alpha=0.7, zorder=2)
        draw_skeleton(ax, take['gt'][t], COLORS['gt'], lw=2.2, alpha=0.9)
        draw_skeleton(ax, take['pred'][t], COLORS['pred'], lw=2.2, alpha=1.0)
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(floor_z, floor_z + 2 * half)
        ax.set_box_aspect((1, 1, 1), zoom=1.25)
        ax.view_init(elev=18, azim=-60 + orbit * n / max(1, len(idxs) - 1))
        ax.set_axis_off()
        handles = [Line2D([], [], color=COLORS['gt'], lw=2.2, marker='o', label='Ground truth'),
                   Line2D([], [], color=COLORS['pred'], lw=2.2, marker='o', label='EgoCast prediction')]
        if has_base:
            handles.append(Line2D([], [], color=COLORS['baseline'], lw=1.5, alpha=0.6, label='Baseline (root-aligned)'))
        handles.append(Line2D([], [], color=COLORS['tether'], lw=0.8, ls=(0, (2, 2)), label='Joint error'))
        ax.legend(handles=handles, loc='upper left', frameon=False, fontsize=9, labelcolor=COLORS['text'])
        ax.set_title('3D body pose', fontsize=11, color=COLORS['text'], loc='left')

        # --- bird's-eye trajectory
        ax_top = fig.add_subplot(gs[0, 2], facecolor=COLORS['surface'])
        ax_top.plot(gt_root[:, 0], gt_root[:, 1], color=COLORS['gt'], lw=1, alpha=0.3)
        ax_top.plot(pr_root[:, 0], pr_root[:, 1], color=COLORS['pred'], lw=1, alpha=0.3)
        ax_top.plot(gt_root[:t + 1, 0], gt_root[:t + 1, 1], color=COLORS['gt'], lw=2)
        ax_top.plot(pr_root[:t + 1, 0], pr_root[:t + 1, 1], color=COLORS['pred'], lw=2)
        for track, c in ((gt_root, COLORS['gt']), (pr_root, COLORS['pred'])):
            if not np.isnan(track[t]).any():
                ax_top.scatter(*track[t, :2], s=50, color=c, edgecolors=COLORS['surface'], linewidths=2, zorder=5)
        ax_top.set_xlim(top_c[0] - top_half, top_c[0] + top_half)
        ax_top.set_ylim(top_c[1] - top_half, top_c[1] + top_half)
        ax_top.set_aspect('equal')
        ax_top.set_title("Bird's-eye root trajectory (m)", fontsize=10, color=COLORS['text'], loc='left')
        style_axes(ax_top)

        # --- MPJPE timeline
        ax_err = fig.add_subplot(gs[1, 2], facecolor=COLORS['surface'])
        ax_err.plot(frame_ids, take['err_pred'] * 100, color=COLORS['pred'], lw=2, label='EgoCast')
        if has_base:
            ax_err.plot(frame_ids, take['err_base'] * 100, color=COLORS['baseline'], lw=2, label='Baseline (root-aligned)')
        ax_err.axvline(frame_ids[t], color=COLORS['muted'], lw=1)
        ax_err.set_ylim(0, y_max * 100)
        ax_err.set_xlim(frame_ids[0], frame_ids[-1])
        ax_err.set_title('MPJPE over the take (cm)', fontsize=10, color=COLORS['text'], loc='left')
        ax_err.set_xlabel('frame', fontsize=9, color=COLORS['muted'])
        ax_err.legend(frameon=False, fontsize=8, loc='upper right', labelcolor=COLORS['text'])
        style_axes(ax_err)

        cur = take['err_pred'][t]
        cur_txt = f'{cur * 100:.1f} cm' if np.isfinite(cur) else 'n/a (no visible GT)'
        fig.suptitle(take['name'], x=0.02, y=0.97, ha='left', fontsize=14, fontweight='bold', color=COLORS['text'])
        fig.text(0.02, 0.915, f"frame {take['frames'][t]}  ·  MPJPE {cur_txt}  ·  take mean "
                 f"{nanmean(take['err_pred']) * 100:.1f} cm", fontsize=10, color=COLORS['muted'])

        path = os.path.join(take_dir, f'{n:05d}_frame{take["frames"][t]}.png')
        fig.savefig(path, facecolor=COLORS['surface'])
        plt.close(fig)
        paths.append(path)
    return take['name'], paths


def style_axes(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(COLORS['grid'])
    ax.tick_params(colors=COLORS['muted'], labelsize=8)
    ax.grid(color=COLORS['grid'], lw=0.5, alpha=0.6)
    ax.set_axisbelow(True)


def save_gif(paths, out_path, fps):
    if not paths:
        return
    frames = [Image.open(p).convert('P', palette=Image.ADAPTIVE, colors=256) for p in paths]
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)


# ----------------------------------------------------------------------------- summary

def summarize(takes, out_dir, has_baseline):
    os.makedirs(out_dir, exist_ok=True)
    gt = np.concatenate([t['gt'] for t in takes])
    pred = np.concatenate([t['pred'] for t in takes])
    pred_ra = np.concatenate([root_align(t['pred'], t['gt'], t['pred']) for t in takes])
    per_joint = {'EgoCast': np.nanmean(np.linalg.norm(pred - gt, axis=-1), 0),
                 'EgoCast (root-aligned)': np.nanmean(np.linalg.norm(pred_ra - gt, axis=-1), 0)}
    colors = {'EgoCast': COLORS['pred'], 'EgoCast (root-aligned)': '#1baf7a', 'Baseline (root-aligned)': COLORS['baseline']}
    if has_baseline:
        base = np.concatenate([t['baseline'] for t in takes])
        per_joint['Baseline (root-aligned)'] = np.nanmean(np.linalg.norm(base - gt, axis=-1), 0)

    # per-joint grouped horizontal bars
    fig, ax = plt.subplots(figsize=(9, 8), facecolor=COLORS['surface'])
    n, h = len(per_joint), 0.8 / len(per_joint)
    y = np.arange(len(JOINT_NAMES))
    for i, (label, vals) in enumerate(per_joint.items()):
        ax.barh(y + (i - (n - 1) / 2) * h, vals * 100, height=h - 0.03, color=colors[label], label=label,
                edgecolor=COLORS['surface'], linewidth=1)
    ax.set_yticks(y, JOINT_NAMES)
    ax.invert_yaxis()
    ax.set_xlabel('MPJPE (cm)', color=COLORS['muted'])
    ax.set_title(f'Per-joint error  ·  {len(takes)} takes', loc='left', color=COLORS['text'], fontweight='bold')
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 1), ncol=3, labelcolor=COLORS['text'])
    style_axes(ax)
    ax.grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'per_joint_mpjpe.png'), dpi=150, facecolor=COLORS['surface'])
    plt.close(fig)

    # per-take dot plot, sorted, grouped by activity
    rows = sorted(({'name': t['name'], 'uid': t['uid'], 'activity': activity_of(t['name']),
                    'mpjpe': nanmean(t['err_pred']), 'mpjpe_root_aligned': nanmean(t['err_pred_ra']),
                    'baseline_root_aligned': nanmean(t['err_base']) if has_baseline else None,
                    'frames': len(t['frames'])} for t in takes), key=lambda r: r['mpjpe'])
    fig, ax = plt.subplots(figsize=(10, max(4, 0.12 * len(rows) + 1.5)), facecolor=COLORS['surface'])
    yy = np.arange(len(rows))
    if has_baseline:
        ax.hlines(yy, [r['mpjpe'] * 100 for r in rows], [r['baseline_root_aligned'] * 100 for r in rows],
                  color=COLORS['grid'], lw=1)
        ax.scatter([r['baseline_root_aligned'] * 100 for r in rows], yy, s=14, color=COLORS['baseline'],
                   label='Baseline (root-aligned)', zorder=3)
    ax.scatter([r['mpjpe'] * 100 for r in rows], yy, s=14, color=COLORS['pred'], label='EgoCast', zorder=4)
    if len(rows) <= 60:
        ax.set_yticks(yy, [r['name'] for r in rows], fontsize=7)
    else:
        ax.set_yticks([])
        ax.set_ylabel('takes (sorted by EgoCast MPJPE)', color=COLORS['muted'])
    ax.set_xlabel('MPJPE (cm)', color=COLORS['muted'])
    ax.set_title('Per-take error', loc='left', color=COLORS['text'], fontweight='bold')
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 1), ncol=3, labelcolor=COLORS['text'])
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'per_take_mpjpe.png'), dpi=150, facecolor=COLORS['surface'])
    plt.close(fig)

    # per-activity summary
    acts = {}
    for r in rows:
        acts.setdefault(r['activity'], []).append(r)
    act_rows = sorted(((a, nanmean([r['mpjpe'] for r in rs]),
                        nanmean([r['baseline_root_aligned'] for r in rs]) if has_baseline else None, len(rs))
                       for a, rs in acts.items()), key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(act_rows) + 1.5), facecolor=COLORS['surface'])
    ya = np.arange(len(act_rows))
    h = 0.38 if has_baseline else 0.7
    ax.barh(ya - (h / 2 if has_baseline else 0), [a[1] * 100 for a in act_rows], height=h - 0.03,
            color=COLORS['pred'], label='EgoCast')
    if has_baseline:
        ax.barh(ya + h / 2, [a[2] * 100 for a in act_rows], height=h - 0.03, color=COLORS['baseline'],
                label='Baseline (root-aligned)')
    for yi, a in zip(ya, act_rows):
        ax.text(a[1] * 100, yi - (h / 2 if has_baseline else 0), f' {a[1] * 100:.1f}', va='center', fontsize=8,
                color=COLORS['text'])
    ax.set_yticks(ya, [f'{a[0]}  (n={a[3]})' for a in act_rows])
    ax.invert_yaxis()
    ax.set_xlabel('mean MPJPE (cm)', color=COLORS['muted'])
    ax.set_title('Error by activity', loc='left', color=COLORS['text'], fontweight='bold')
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 1), ncol=3, labelcolor=COLORS['text'])
    style_axes(ax)
    ax.grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'per_activity_mpjpe.png'), dpi=150, facecolor=COLORS['surface'])
    plt.close(fig)

    metrics = {
        'num_takes': len(takes),
        'num_frames': int(sum(len(t['frames']) for t in takes)),
        'mpjpe_m': float(np.nanmean(np.linalg.norm(pred - gt, axis=-1))),
        'mpjpe_root_aligned_m': float(np.nanmean(np.linalg.norm(pred_ra - gt, axis=-1))),
        'per_joint_m': {k: dict(zip(JOINT_NAMES, map(float, v))) for k, v in per_joint.items()},
        'per_take': rows,
    }
    if has_baseline:
        metrics['baseline_root_aligned_mpjpe_m'] = float(np.nanmean(np.linalg.norm(base - gt, axis=-1)))
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as fp:
        json.dump(metrics, fp, indent=2)
    return metrics


# ----------------------------------------------------------------------------- main

def select_takes(takes, args):
    if args.takes:
        wanted = [w.lower() for w in args.takes]
        return [t for t in takes if t['uid'] in args.takes or any(w in t['name'].lower() for w in wanted)]
    if args.num_takes <= 0:
        return takes
    if args.select == 'best':
        return sorted(takes, key=lambda t: nanmean(t['err_pred']))[:args.num_takes]
    if args.select == 'worst':
        return sorted(takes, key=lambda t: -np.nan_to_num(nanmean(t['err_pred']), nan=-1))[:args.num_takes]
    if args.select == 'random':
        rng = np.random.default_rng(args.seed)
        return [takes[i] for i in rng.choice(len(takes), min(args.num_takes, len(takes)), replace=False)]
    if args.select == 'diverse':  # one take per activity, round-robin
        by_act = {}
        for t in takes:
            by_act.setdefault(activity_of(t['name']), []).append(t)
        picked, i = [], 0
        while len(picked) < min(args.num_takes, len(takes)):
            for group in by_act.values():
                if i < len(group) and len(picked) < args.num_takes:
                    picked.append(group[i])
            i += 1
        return picked
    return takes[:args.num_takes]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results_dir', default='results/EgoCast_Video/EgoCast/videos',
                        help='folder holding {split}_pred.json / {split}_gt.json / {split}_baseline.json')
    parser.add_argument('--split', default='val')
    parser.add_argument('--image_root', default='/home/jmk445/datasets/egodataset/dataset/image_takes/aria_214',
                        help='ego frames as <image_root>/<take_uid>/<frame>.png (from video2frame.py); "" to skip')
    parser.add_argument('--out_dir', default='results/EgoCast_Video/EgoCast/visualizations')
    parser.add_argument('--takes', nargs='*', help='take uids or substrings of take names to render')
    parser.add_argument('--num_takes', type=int, default=4, help='takes to render (<=0: all)')
    parser.add_argument('--select', default='diverse', choices=['first', 'best', 'worst', 'random', 'diverse'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--stride', type=int, default=1, help='render every Nth annotated frame')
    parser.add_argument('--max_frames', type=int, default=0, help='cap frames per take (0: no cap)')
    parser.add_argument('--trail', type=int, default=15, help='head-trail length in frames')
    parser.add_argument('--orbit', type=float, default=90, help='degrees the 3D camera orbits over a take')
    parser.add_argument('--dpi', type=int, default=100)
    parser.add_argument('--fps', type=float, default=10, help='GIF fps (annotations are ~10 Hz)')
    parser.add_argument('--no_gif', action='store_true')
    parser.add_argument('--no_baseline', action='store_true')
    parser.add_argument('--summary_only', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    files = {k: os.path.join(args.results_dir, f'{args.split}_{k}.json') for k in ('pred', 'gt', 'baseline')}
    has_baseline = os.path.exists(files['baseline']) and not args.no_baseline
    data = {}
    for k, f in files.items():
        if k == 'baseline' and not has_baseline:
            continue
        print(f'loading {f}')
        with open(f) as fp:
            data[k] = json.load(fp)

    uids = [u for u in data['gt'] if u in data['pred'] and (not has_baseline or u in data['baseline'])]
    takes = [load_take(u, data, has_baseline) for u in tqdm(uids, desc='parsing takes')]
    del data

    metrics = summarize(takes, os.path.join(args.out_dir, 'summary'), has_baseline)
    print(f"MPJPE {metrics['mpjpe_m'] * 100:.2f} cm | root-aligned {metrics['mpjpe_root_aligned_m'] * 100:.2f} cm"
          + (f" | baseline (root-aligned) {metrics['baseline_root_aligned_mpjpe_m'] * 100:.2f} cm" if has_baseline else '')
          + f" | {metrics['num_takes']} takes, {metrics['num_frames']} frames")
    print(f"summary -> {os.path.join(args.out_dir, 'summary')}")
    if args.summary_only:
        return

    chosen = select_takes(takes, args)
    if not chosen:
        print('no takes matched')
        return
    print('rendering:', ', '.join(t['name'] for t in chosen))
    render = partial(render_take, out_dir=args.out_dir, image_root=args.image_root, stride=args.stride,
                     max_frames=args.max_frames, trail=args.trail, orbit=args.orbit, dpi=args.dpi,
                     show_baseline=has_baseline)
    with Pool(min(args.workers, len(chosen))) as pool:
        for name, paths in tqdm(pool.imap_unordered(render, chosen), total=len(chosen), desc='rendering takes'):
            if not args.no_gif:
                save_gif(paths, os.path.join(args.out_dir, name, f'{name}.gif'), args.fps)
            print(f'  {name}: {len(paths)} frames -> {os.path.join(args.out_dir, name)}')


if __name__ == '__main__':
    main()
