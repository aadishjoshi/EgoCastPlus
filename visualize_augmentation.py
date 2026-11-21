"""Before/after figures for the forecasting training augmentations (datasets.train.aug_rot, aug_noise)
on one real val window.

The figures call the dataset's own Dataset_EgoExo_forecast.augment, so they show exactly what training does:
  aug_rot_example.png    the whole sample (input pose, target pose, head path, camera orientation) rotated
                         around the vertical axis through the last camera position
  aug_noise_example.png  the past stage-1 joints with and without the Gaussian noise (input frames t-1 and t)

Example:
    python visualize_augmentation.py -opt options/jinhee_experiments/train_egocast_forecasting_velocity_aug.json
    python visualize_augmentation.py -opt <option file> --out_dir docs/jh_extensions/figures
"""
import os
import math
import random
import logging
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial.transform import Rotation as R
from utils import utils_option as option
from utils.utils_stage1 import prepare_stage1
from data.select_dataset import define_Dataset
from visualize_results import COLORS, BONES, draw_skeleton, style_axes

ORIG, AUG, CAM = '#a3a29c', COLORS['pred'], COLORS['baseline']


def pick_sample(ds):
    """A window where the person moves 0.8-2 m during the future frames and every future joint is annotated."""
    for task_pref in ('Basketball', 'Soccer', None):
        for uid, a in ds.anchors[::5]:
            if task_pref and ds.takes_metadata[uid]['parent_task_name'] != task_pref:
                continue
            take = ds.takes[uid]
            move = float(np.linalg.norm(take['aria'][a + ds.future, :3] - take['aria'][a, :3]))
            if 0.8 < move < 2.0 and take['visible'][a + 1:a + 1 + ds.future].all():
                return uid, a
    raise RuntimeError('no suitable window found')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-opt', type=str, required=True, help='Path to a forecasting option JSON file.')
    parser.add_argument('--out_dir', default=None, help='default: <path.root>/<task>/augmentation_examples')
    parser.add_argument('--noise', type=float, default=None,
                        help='aug_noise std [m] to show (default: datasets.train.aug_noise, else 0.02)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    opt = option.dict_to_nonedict(option.parse(args.opt, is_train=True))
    out_dir = args.out_dir or os.path.join(opt['path']['task'], 'augmentation_examples')
    os.makedirs(out_dir, exist_ok=True)
    noise_std = args.noise or opt['datasets']['train']['aug_noise'] or 0.02
    plt.rcParams.update({'font.family': ['Segoe UI', 'DejaVu Sans'], 'text.color': COLORS['text']})

    test_opt = opt['datasets']['test']
    if opt['stage1'] and test_opt['pred_input']:
        prepare_stage1(opt, 'visualize_augmentation', phases=['test'])
    ds = define_Dataset(test_opt)               # val split: augmentation stays off unless switched on below
    W, F = ds.window, ds.future

    uid, a = pick_sample(ds)
    take = ds.takes[uid]
    past, future = slice(a - W + 1, a + 1), slice(a + 1, a + 1 + F)
    task = ds.takes_metadata[uid]['parent_task_name']
    print('sample: {} {} (last observed frame index {})'.format(task, uid, a))
    original = (take['skel_in'][past], take['gt'][future], take['aria'][past], take['aria'][future])

    # aug_rot only: a seed whose random angle is large enough to see, then the real augment
    ds.aug_rot, ds.aug_noise = True, 0
    for seed in range(1000):
        random.seed(seed)
        angle = math.degrees(random.uniform(-math.pi, math.pi))
        if 60 <= abs(angle) <= 120:
            break
    random.seed(seed)
    rotated = ds.augment(take, past, future, a)

    # aug_noise only
    ds.aug_rot, ds.aug_noise = False, noise_std
    torch.manual_seed(0)
    noisy = ds.augment(take, past, future, a)

    # display frame: the last camera position (pivot) at the origin, the take's vertical axis as display z
    pivot = take['aria'][a, :3].numpy()
    align = R.align_vectors([[0, 0, 1]], [take['up'].numpy()])[0]

    def disp(p):
        p = np.asarray(p, dtype=float)
        return align.apply((p - pivot).reshape(-1, 3)).reshape(p.shape)

    def cam_forward(aria_row):
        """Viewing direction (camera +z) of an aria pose row (x, y, z, qx, qy, qz, qw), in display coordinates."""
        return align.apply(R.from_quat(np.asarray(aria_row[3:7], dtype=float)).apply([0, 0, 1]))

    def unpack(sample):
        skel_in, gt, aria_p, aria_f = sample
        return {'pose_t': disp(skel_in[-1]), 'pose_f': disp(gt[-1]), 'head_p': disp(aria_p[-11:, :3]),  # last 1 s
                'head_f': disp(aria_f[:, :3]), 'fwd': cam_forward(aria_p[-1])}

    def draw_3d(ax, s, color):
        ax.plot(*s['head_p'].T, color=CAM, lw=1.5, alpha=0.6)
        ax.plot(*np.r_[s['head_p'][-1:], s['head_f']].T, color=color, lw=1.5, ls=(0, (3, 2)))
        draw_skeleton(ax, s['pose_t'], CAM, lw=2.0, ms=10)
        draw_skeleton(ax, s['pose_f'], color, lw=2.0, ms=10)
        ax.quiver(*s['head_p'][-1], *(0.5 * s['fwd']), color=CAM, lw=2, arrow_length_ratio=0.25)
        ax.scatter(0, 0, 0, marker='*', s=160, color=COLORS['text'], zorder=5)

    def set_3d(ax, pts, title):
        pts = pts[~np.isnan(pts).any(-1)]
        c = 0.5 * (pts.min(0) + pts.max(0))
        h = 0.55 * float((pts.max(0) - pts.min(0)).max())
        ax.set_xlim(c[0] - h, c[0] + h)
        ax.set_ylim(c[1] - h, c[1] + h)
        ax.set_zlim(c[2] - h, c[2] + h)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=20, azim=-60)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.set_title(title, loc='left', fontsize=12, color=COLORS['text'])

    # ------------------------------------------------------------- aug_rot
    o, r = unpack(original), unpack(rotated)
    all_pts = np.concatenate([np.concatenate([v.reshape(-1, 3) for k, v in s.items() if k != 'fwd']) for s in (o, r)])
    fig = plt.figure(figsize=(17, 5.8), facecolor=COLORS['surface'])
    ax1 = fig.add_subplot(1, 3, 1, projection='3d', facecolor=COLORS['surface'])
    draw_3d(ax1, o, ORIG)
    set_3d(ax1, all_pts, 'Before (original sample)')
    ax2 = fig.add_subplot(1, 3, 2, projection='3d', facecolor=COLORS['surface'])
    draw_3d(ax2, r, AUG)
    set_3d(ax2, all_pts, 'After aug_rot (random angle {:+.0f}°)'.format(angle))

    ax3 = fig.add_subplot(1, 3, 3, facecolor=COLORS['surface'])
    top_pts = [np.zeros((1, 2))]
    for s, col in ((o, ORIG), (r, AUG)):
        ax3.plot(*s['head_p'][:, :2].T, color=col, lw=1.5, alpha=0.5)
        ax3.plot(*np.r_[s['head_p'][-1:], s['head_f']][:, :2].T, color=col, lw=2.2, ls=(0, (3, 2)))
        for pose, lw, al in ((s['pose_t'], 1.0, 0.45), (s['pose_f'], 1.8, 0.95)):
            for a_, b_, _ in BONES:
                ax3.plot(*zip(pose[a_, :2], pose[b_, :2]), color=col, lw=lw, alpha=al)
        tip = 0.5 * s['fwd'][:2] / max(1e-6, np.linalg.norm(s['fwd'][:2]))
        ax3.annotate('', xy=tip, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=col, lw=2),
                     annotation_clip=False)
        top_pts += [s['head_p'][:, :2], s['head_f'][:, :2], s['pose_t'][:, :2], s['pose_f'][:, :2], tip[None]]
    ax3.scatter(0, 0, marker='*', s=200, color=COLORS['text'], zorder=5)
    top_pts = np.concatenate(top_pts)
    lo, hi = top_pts.min(0) - 0.15, top_pts.max(0) + 0.15
    ax3.set_xlim(lo[0], hi[0])
    ax3.set_ylim(lo[1], hi[1])
    ax3.set_aspect('equal')
    ax3.set_title("Bird's-eye view (m), before vs after", loc='left', fontsize=12, color=COLORS['text'])
    ax3.legend(handles=[Line2D([], [], color=ORIG, lw=2, label='before'),
                        Line2D([], [], color=AUG, lw=2, label='after aug_rot'),
                        Line2D([], [], color=COLORS['muted'], lw=2, ls=(0, (3, 2)), label='future head path'),
                        Line2D([], [], color=COLORS['muted'], lw=0, marker='$\\rightarrow$', ms=12,
                               label='camera view direction'),
                        Line2D([], [], marker='*', color=COLORS['text'], ls='', ms=12,
                               label='pivot = last camera position')],
               frameon=False, fontsize=9, loc='best')
    style_axes(ax3)
    fig.legend(handles=[Line2D([], [], color=CAM, lw=2, marker='o',
                               label='input pose at t (stage-1) + last 1 s head path + camera view direction'),
                        Line2D([], [], color=ORIG, lw=2, marker='o',
                               label='target pose at t+{:.1f} s (GT) + future head path, before'.format(F / 10)),
                        Line2D([], [], color=AUG, lw=2, marker='o', label='same, after aug_rot')],
               loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle('aug_rot: the whole sample turns around the vertical axis through the last camera position  ·  '
                 + task, x=0.01, ha='left', fontsize=13, fontweight='bold')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.08)
    fig.savefig(os.path.join(out_dir, 'aug_rot_example.png'), dpi=150, facecolor=COLORS['surface'])
    plt.close(fig)

    # ------------------------------------------------------------- aug_noise
    skel0, skeln = disp(original[0]), disp(noisy[0])
    fig = plt.figure(figsize=(12, 5.8), facecolor=COLORS['surface'])
    shifts = []
    for c, (k, name) in enumerate(((-2, 't-1'), (-1, 't (last)'))):
        ax = fig.add_subplot(1, 2, c + 1, projection='3d', facecolor=COLORS['surface'])
        p0, pn = skel0[k], skeln[k]
        shift = np.linalg.norm(pn - p0, axis=-1) * 100
        shifts.append(shift)
        for j in range(len(p0)):
            ax.plot(*zip(p0[j], pn[j]), color=COLORS['tether'], lw=1.0)
        draw_skeleton(ax, p0, ORIG, lw=2.2, ms=14)
        draw_skeleton(ax, pn, AUG, lw=2.2, ms=14)
        set_3d(ax, np.concatenate([p0, pn]),
               'Input frame {}\njoint shift: mean {:.1f} cm, max {:.1f} cm'.format(name, shift.mean(), shift.max()))
    fig.legend(handles=[Line2D([], [], color=ORIG, lw=2, marker='o', label='stage-1 input, before'),
                        Line2D([], [], color=AUG, lw=2, marker='o',
                               label='after aug_noise (std {:.0f} cm per x, y, z)'.format(noise_std * 100)),
                        Line2D([], [], color=COLORS['tether'], lw=1, label='shift per joint')],
               loc='lower center', ncol=3, frameon=False, fontsize=10)
    fig.suptitle('aug_noise: random jitter on the past stage-1 joints only (camera input and targets unchanged)',
                 x=0.01, ha='left', fontsize=13, fontweight='bold')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.1, wspace=0.05)
    fig.savefig(os.path.join(out_dir, 'aug_noise_example.png'), dpi=150, facecolor=COLORS['surface'])
    plt.close(fig)

    # checks
    unchanged = all(torch.equal(x, y) for x, y in zip(original[1:], noisy[1:]))
    d0 = np.linalg.norm(disp(original[1][-1]) - disp(original[0][-1]), axis=-1).mean()
    d1 = np.linalg.norm(disp(rotated[1][-1]) - disp(rotated[0][-1]), axis=-1).mean()
    dh = np.abs(disp(original[1][-1])[:, 2] - disp(rotated[1][-1])[:, 2]).max()
    print('aug_rot: angle {:+.1f} deg; mean joint distance t -> t+{} before {:.2f} cm, after {:.2f} cm; '
          'max height change {:.4f} cm'.format(angle, F, d0 * 100, d1 * 100, dh * 100))
    print('aug_noise: mean joint shift {:.2f} cm; targets and camera unchanged: {}'.format(
        np.concatenate(shifts).mean(), unchanged))
    print('saved to', out_dir)


if __name__ == '__main__':
    main()
