"""Visualize EgoCast forecasts (stage 2).

Reads the {split}_forecast*.json written by main_train_egocast.py (latest validation) or
main_test_forecast.py (any checkpoint, e.g. best_G.pth) and renders:
  * per take, one PNG per saved window + a GIF sliding along the take: ego frame at the last observed
    frame | 3D view with the observed past, the forecast t+1..t+F against the ground truth and the
    head paths | bird's-eye camera trajectory | MPJPE vs horizon of that window
  * per take, clips/<frame>.gif for a few windows played frame by frame: the observed window (ego frame +
    ground-truth pose) plays first, then the ego frame freezes at the last observed frame while the ground
    truth and the forecast keep playing over the future t+1..t+F
  * summary/: MPJPE vs horizon and per activity (model vs the hold-last-pose baseline), filmstrips of
    the best and worst windows, metrics.json

Example:
    python visualize_forecast.py
    python visualize_forecast.py --forecast_json results/results_EgoCast_15Frames/EgoExo/videos/val_forecast_best_G.json
    python visualize_forecast.py --select worst --num_takes 3 --stride 2
    python visualize_forecast.py --clips 5 --clip_fps 10      # 5 playback clips per take at 10 fps
"""
import os
import json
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

from visualize_results import (COLORS, JOINT_NAMES, NOSE, to_array, to_display, mpjpe, nanmean, draw_skeleton,
                               draw_shadow, draw_floor, take_bounds, style_axes, save_gif)

PAST_GHOSTS = 4   # earlier observed poses drawn as ghosts in the 3D view
PAST_TRAIL = 20   # observed frames in the head path of the 3D view
LABELS = {'pred': 'Forecast', 'gt': 'Ground truth', 'baseline': 'Last observed pose (baseline)'}


# ----------------------------------------------------------------------------- data

def load_take(uid, take, meta):
    display = (lambda x: x) if meta['coord'] == 'global' else to_display
    anchors = sorted(take['forecasts'], key=int)
    window, future = meta['window_size'], meta['future_frames']
    t = {
        'uid': uid,
        'name': take['take_name'],
        'task': take['task_name'],
        'frames': take['frames'],
        'input': display(to_array(take['input'])),
        'gt': display(to_array(take['gt'])),
        'aria': display(np.array(take['aria'])[:, :3]),
        'anchors': np.array([int(a) for a in anchors]),
        'pred': display(np.array([take['forecasts'][a]['pred'] for a in anchors], dtype=float)),
        'pred_aria': display(np.array([take['forecasts'][a]['aria'] for a in anchors], dtype=float)[..., :3]),
        'window': window,
        'future': future,
    }
    future_gt = np.stack([t['gt'][a + 1:a + 1 + future] for a in t['anchors']])
    last_input = t['input'][t['anchors']][:, None]
    t['err'] = mpjpe(t['pred'], future_gt)                                       # windows x future
    t['err_base'] = mpjpe(np.broadcast_to(last_input, future_gt.shape), future_gt)
    return t


def windows(takes):
    """Every saved window as (take, index into take['anchors'])."""
    return [(t, i) for t in takes for i in range(len(t['anchors']))]


# ----------------------------------------------------------------------------- drawing

def draw_path(ax, track, color, lw=2.0, alpha=1.0, ls='-'):
    track = track[~np.isnan(track).any(-1)]
    if len(track) > 1:
        ax.plot(*track.T, color=color, lw=lw, alpha=alpha, ls=ls, zorder=2)


def draw_window_3d(ax, take, i, k, bounds, azim):
    """Window i of the take at future frame k (1..F): observed past, forecast and ground truth."""
    center, half, floor_z = bounds
    a, F = take['anchors'][i], take['future']
    past = take['input'][a - take['window'] + 1:a + 1]
    future_gt = take['gt'][a + 1:a + 1 + F]
    pred = take['pred'][i]
    draw_floor(ax, center, half, floor_z)
    # observed past: full-skeleton ghosts fading in towards the anchor, the head path of the last
    # PAST_TRAIL frames (the whole window would wrap into a swirl) and the last observed pose (= the baseline)
    trail = past[-min(len(past), PAST_TRAIL):]
    ghosts = np.linspace(0, len(past) - 1, PAST_GHOSTS + 1).round().astype(int)[:-1]
    for n, g in enumerate(ghosts):
        draw_skeleton(ax, past[g], COLORS['baseline'], lw=1.0, alpha=0.12 + 0.25 * n / max(1, len(ghosts) - 1),
                      ms=0, zorder=2)
    draw_path(ax, trail[:, NOSE], COLORS['baseline'], lw=1.2, alpha=0.5, ls=(0, (1, 1.5)))
    draw_skeleton(ax, past[-1], COLORS['baseline'], lw=2.0, alpha=0.85, ms=10, zorder=2)
    # head paths over the horizon
    draw_path(ax, np.concatenate([past[-1:, NOSE], future_gt[:k, NOSE]]), COLORS['gt'], alpha=0.8)
    draw_path(ax, np.concatenate([past[-1:, NOSE], pred[:k, NOSE]]), COLORS['pred'], alpha=0.8)
    # intermediate forecast poses as ghosts
    for j in range(0, k - 1, max(1, F // 3)):
        draw_skeleton(ax, pred[j], COLORS['pred'], lw=1.0, alpha=0.15, ms=0, zorder=2)
    g, p = future_gt[k - 1], pred[k - 1]
    draw_shadow(ax, g, floor_z, COLORS['gt'])
    draw_shadow(ax, p, floor_z, COLORS['pred'])
    for j in range(len(JOINT_NAMES)):  # error tethers: GT joint -> forecast joint
        if not (np.isnan(g[j]).any() or np.isnan(p[j]).any()):
            ax.plot(*zip(g[j], p[j]), color=COLORS['tether'], lw=0.8, ls=(0, (2, 2)), alpha=0.7, zorder=2)
    draw_skeleton(ax, g, COLORS['gt'], lw=2.2, alpha=0.9)
    draw_skeleton(ax, p, COLORS['pred'], lw=2.2, alpha=1.0)
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(floor_z, floor_z + 2 * half)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.view_init(elev=18, azim=azim)
    ax.set_axis_off()


def legend_handles():
    return [Line2D([], [], color=COLORS['gt'], lw=2.2, marker='o', label=LABELS['gt']),
            Line2D([], [], color=COLORS['pred'], lw=2.2, marker='o', label=LABELS['pred']),
            Line2D([], [], color=COLORS['baseline'], lw=2.0, alpha=0.85, marker='o', label='Last observed pose (baseline)'),
            Line2D([], [], color=COLORS['baseline'], lw=1.0, alpha=0.3, label='Earlier observed poses'),
            Line2D([], [], color=COLORS['baseline'], lw=1.2, alpha=0.5, ls=(0, (1, 1.5)), label='Observed head path'),
            Line2D([], [], color=COLORS['tether'], lw=0.8, ls=(0, (2, 2)), label='Joint error')]


def chart_title(ax, title, ncol):
    """Title on the left with the legend in a row under it, so the two never overlap."""
    ax.set_title(title, loc='left', color=COLORS['text'], fontweight='bold', pad=26)
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=ncol, labelcolor=COLORS['text'])


def horizon_axis(ax, future, fps):
    ax.set_xlim(0.5, future + 0.5)
    ax.set_xlabel('forecast horizon (s)', fontsize=9, color=COLORS['muted'])
    ticks = [k for k in range(1, future + 1) if k == 1 or k % max(1, future // 5) == 0]
    ax.set_xticks(ticks, [f'{k / fps:.1f}' for k in ticks])


def end_label(ax, x, y, text):
    if np.isfinite(y):
        ax.annotate(text, (x, y), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8,
                    color=COLORS['text'])


def load_image(image_root, take, a):
    path = os.path.join(image_root, take['uid'], f"{take['frames'][a]}.png") if image_root else None
    return Image.open(path).convert('RGB') if path and os.path.exists(path) else None


def draw_observed_3d(ax, take, a, t, bounds, azim):
    """Observed phase at frame t (a-W+1 <= t <= a): ground truth so far, head path from the window start."""
    center, half, floor_z = bounds
    start = a - take['window'] + 1
    g, inp = take['gt'][t], take['input'][t]
    draw_floor(ax, center, half, floor_z)
    draw_path(ax, take['gt'][start:t + 1, NOSE], COLORS['gt'], alpha=0.8)
    if not np.allclose(np.nan_to_num(inp), np.nan_to_num(g)):  # model input differs from GT (e.g. stage-1 poses)
        draw_skeleton(ax, inp, COLORS['baseline'], lw=1.5, alpha=0.4, ms=8, zorder=2)
    draw_shadow(ax, g, floor_z, COLORS['gt'])
    draw_skeleton(ax, g, COLORS['gt'], lw=2.2, alpha=0.9)
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(floor_z, floor_z + 2 * half)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.view_init(elev=18, azim=azim)
    ax.set_axis_off()


def render_clip(take, i, clip_dir, image_root, bounds, cam_view, y_max, dpi, fps, val_curve, hold):
    """Window i played frame by frame: W observed frames, then F future frames with the ego view frozen."""
    a, W, F = take['anchors'][i], take['window'], take['future']
    os.makedirs(clip_dir, exist_ok=True)
    top_c, top_half = cam_view
    cam, pred_cam = take['aria'], take['pred_aria'][i]
    ks = np.arange(1, F + 1)
    last_img = load_image(image_root, take, a)
    paths = []
    for step, s in enumerate(range(-W + 1, F + 1)):  # s <= 0: observed frame a+s, s > 0: future t+s
        observed = s <= 0
        t = a + s
        fig = plt.figure(figsize=(16, 7), dpi=dpi, facecolor=COLORS['surface'])
        gs = GridSpec(2, 3, figure=fig, width_ratios=[0.9, 1.6, 0.9], height_ratios=[1, 1],
                      left=0.02, right=0.97, top=0.86, bottom=0.08, wspace=0.1, hspace=0.45)

        # --- ego view: plays during the observed window, frozen at the last observed frame afterwards
        ax_img = fig.add_subplot(gs[:, 0])
        img = load_image(image_root, take, t) if observed else last_img
        if img is not None:
            ax_img.imshow(img, alpha=1.0 if observed else 0.45)
            if not observed:
                ax_img.text(0.5, 0.5, f'no ego frames in the future\n(frozen at frame {take["frames"][a]})',
                            ha='center', va='center', color=COLORS['text'], fontsize=11, fontweight='bold',
                            transform=ax_img.transAxes)
        else:
            ax_img.text(0.5, 0.5, 'ego frame\nnot found', ha='center', va='center', color=COLORS['muted'],
                        transform=ax_img.transAxes)
        ax_img.set_title(f'Ego view · frame {take["frames"][t]}' if observed else 'Ego view · last observed frame',
                         fontsize=11, color=COLORS['text'], loc='left')
        ax_img.axis('off')

        # --- 3D: GT over the observed window, then GT vs forecast over the future
        ax = fig.add_subplot(gs[:, 1], projection='3d', facecolor=COLORS['surface'])
        if observed:
            draw_observed_3d(ax, take, a, t, bounds, -60)
            ax.legend(handles=legend_handles()[:1], loc='upper left', frameon=False, fontsize=9, labelcolor=COLORS['text'])
            ax.set_title(f'Observed · t{s / fps:+.1f} s ({W + s}/{W})', fontsize=11, color=COLORS['text'], loc='left')
        else:
            draw_window_3d(ax, take, i, s, bounds, -60)
            ax.legend(handles=legend_handles(), loc='upper left', frameon=False, fontsize=9, labelcolor=COLORS['text'])
            ax.set_title(f'Forecast · t+{s / fps:.1f} s ({s}/{F})  ·  {take["err"][i, s - 1] * 100:.0f} cm',
                         fontsize=11, color=COLORS['pred'], loc='left')

        # --- bird's-eye camera trajectory up to the current frame
        ax_top = fig.add_subplot(gs[0, 2], facecolor=COLORS['surface'])
        ax_top.plot(cam[:, 0], cam[:, 1], color=COLORS['grid'], lw=1)
        ax_top.plot(cam[a - W + 1:min(t, a) + 1, 0], cam[a - W + 1:min(t, a) + 1, 1], color=COLORS['baseline'],
                    lw=2, alpha=0.6, label='observed')
        if not observed:
            ax_top.plot(cam[a:t + 1, 0], cam[a:t + 1, 1], color=COLORS['gt'], lw=2, label=LABELS['gt'].lower())
            ax_top.plot(np.r_[cam[a, 0], pred_cam[:s, 0]], np.r_[cam[a, 1], pred_cam[:s, 1]], color=COLORS['pred'],
                        lw=2, label=LABELS['pred'].lower())
            ax_top.scatter(*pred_cam[s - 1, :2], s=30, color=COLORS['pred'], zorder=5)
        if t < len(cam):
            ax_top.scatter(*cam[t, :2], s=40, color=COLORS['gt'] if not observed else COLORS['baseline'],
                           edgecolors=COLORS['surface'], linewidths=2, zorder=5)
        ax_top.set_xlim(top_c[0] - top_half, top_c[0] + top_half)
        ax_top.set_ylim(top_c[1] - top_half, top_c[1] + top_half)
        ax_top.set_aspect('equal')
        ax_top.set_title("Bird's-eye camera trajectory (m)", fontsize=10, color=COLORS['text'], loc='left')
        ax_top.legend(frameon=False, fontsize=8, loc='best', labelcolor=COLORS['text'])
        style_axes(ax_top)

        # --- error vs horizon, revealed up to the current future frame
        ax_err = fig.add_subplot(gs[1, 2], facecolor=COLORS['surface'])
        if val_curve is not None:
            ax_err.plot(ks, val_curve * 100, color=COLORS['muted'], lw=1, ls=(0, (3, 2)), label='forecast, val mean')
        n = max(0, s)
        ax_err.plot(ks[:n], take['err_base'][i, :n] * 100, color=COLORS['baseline'], lw=2, label='baseline')
        ax_err.plot(ks[:n], take['err'][i, :n] * 100, color=COLORS['pred'], lw=2, label='forecast')
        if not observed:
            ax_err.axvline(s, color=COLORS['tether'], lw=0.8, ls=(0, (2, 2)))
        ax_err.set_ylim(0, y_max)
        horizon_axis(ax_err, F, fps)
        ax_err.set_title('MPJPE of this window (cm)', fontsize=10, color=COLORS['text'], loc='left')
        ax_err.legend(frameon=False, fontsize=8, loc='upper left', labelcolor=COLORS['text'])
        style_axes(ax_err)

        fig.suptitle(take['name'], x=0.02, y=0.97, ha='left', fontsize=14, fontweight='bold', color=COLORS['text'])
        phase = (f'OBSERVED {W + s}/{W}' if observed else f'FUTURE {s}/{F}')
        fig.text(0.02, 0.915, f"{take['task']}  ·  observed frames {take['frames'][a - W + 1]}–{take['frames'][a]}"
                 f"  ·  {phase}", fontsize=10, color=COLORS['muted'])
        path = os.path.join(clip_dir, f'{step:04d}.png')
        fig.savefig(path, facecolor=COLORS['surface'])
        plt.close(fig)
        paths.append(path)
    return paths + paths[-1:] * hold  # linger on the last forecast frame before looping


def render_take(take, out_dir, image_root, stride, max_windows, orbit, dpi, fps, val_curve, clips=0, clip_fps=None,
                no_gif=False):
    take_dir = os.path.join(out_dir, take['name'])
    os.makedirs(take_dir, exist_ok=True)
    F = take['future']
    bounds = take_bounds({'gt': take['gt'], 'pred': np.concatenate([take['input'], take['pred'].reshape(-1, 17, 3)])})
    idxs = list(range(0, len(take['anchors']), stride))
    idxs = idxs[:max_windows] if max_windows else idxs
    cams = np.concatenate([take['aria'], take['pred_aria'].reshape(-1, 3)])[:, :2]
    cams = cams[~np.isnan(cams).any(-1)]
    top_c = 0.5 * (cams.min(0) + cams.max(0))
    top_half = max(0.4, 0.5 * float((cams.max(0) - cams.min(0)).max()) + 0.15)
    y_max = np.nanmax([np.nanmax(take['err']), np.nanmax(take['err_base'])]) * 110
    ks = np.arange(1, F + 1)

    paths = []
    for n, i in enumerate(idxs):
        a = take['anchors'][i]
        fig = plt.figure(figsize=(16, 7), dpi=dpi, facecolor=COLORS['surface'])
        gs = GridSpec(2, 3, figure=fig, width_ratios=[0.9, 1.6, 0.9], height_ratios=[1, 1],
                      left=0.02, right=0.97, top=0.86, bottom=0.08, wspace=0.1, hspace=0.45)

        # --- ego view at the last observed frame
        ax_img = fig.add_subplot(gs[:, 0])
        img_path = os.path.join(image_root, take['uid'], f"{take['frames'][a]}.png") if image_root else None
        if img_path and os.path.exists(img_path):
            ax_img.imshow(Image.open(img_path))
        else:
            ax_img.text(0.5, 0.5, 'ego frame\nnot found', ha='center', va='center', color=COLORS['muted'],
                        transform=ax_img.transAxes)
        ax_img.set_title('Ego view at the last observed frame', fontsize=11, color=COLORS['text'], loc='left')
        ax_img.axis('off')

        # --- 3D view at the end of the horizon
        ax = fig.add_subplot(gs[:, 1], projection='3d', facecolor=COLORS['surface'])
        draw_window_3d(ax, take, i, F, bounds, -60 + orbit * n / max(1, len(idxs) - 1))
        ax.legend(handles=legend_handles(), loc='upper left', frameon=False, fontsize=9, labelcolor=COLORS['text'])
        ax.set_title(f'3D body pose at t+{F / fps:.1f} s', fontsize=11, color=COLORS['text'], loc='left')

        # --- bird's-eye camera trajectory
        ax_top = fig.add_subplot(gs[0, 2], facecolor=COLORS['surface'])
        cam, pred_cam = take['aria'], take['pred_aria'][i]
        ax_top.plot(cam[:, 0], cam[:, 1], color=COLORS['grid'], lw=1)
        ax_top.plot(cam[a - take['window'] + 1:a + 1, 0], cam[a - take['window'] + 1:a + 1, 1], color=COLORS['baseline'],
                    lw=2, alpha=0.6, label='observed')
        ax_top.plot(cam[a:a + 1 + F, 0], cam[a:a + 1 + F, 1], color=COLORS['gt'], lw=2, label=LABELS['gt'].lower())
        ax_top.plot(np.r_[cam[a, 0], pred_cam[:, 0]], np.r_[cam[a, 1], pred_cam[:, 1]], color=COLORS['pred'], lw=2,
                    label=LABELS['pred'].lower())
        ax_top.scatter(*cam[a, :2], s=40, color=COLORS['baseline'], edgecolors=COLORS['surface'], linewidths=2, zorder=5)
        ax_top.set_xlim(top_c[0] - top_half, top_c[0] + top_half)
        ax_top.set_ylim(top_c[1] - top_half, top_c[1] + top_half)
        ax_top.set_aspect('equal')
        ax_top.set_title("Bird's-eye camera trajectory (m)", fontsize=10, color=COLORS['text'], loc='left')
        ax_top.legend(frameon=False, fontsize=8, loc='best', labelcolor=COLORS['text'])
        style_axes(ax_top)

        # --- error vs horizon of this window
        ax_err = fig.add_subplot(gs[1, 2], facecolor=COLORS['surface'])
        if val_curve is not None:
            ax_err.plot(ks, val_curve * 100, color=COLORS['muted'], lw=1, ls=(0, (3, 2)), label='forecast, val mean')
        ax_err.plot(ks, take['err_base'][i] * 100, color=COLORS['baseline'], lw=2, label='baseline')
        ax_err.plot(ks, take['err'][i] * 100, color=COLORS['pred'], lw=2, label='forecast')
        end_label(ax_err, F, take['err'][i, -1] * 100, f"{take['err'][i, -1] * 100:.0f}")
        end_label(ax_err, F, take['err_base'][i, -1] * 100, f"{take['err_base'][i, -1] * 100:.0f}")
        ax_err.set_ylim(0, y_max)
        horizon_axis(ax_err, F, fps)
        ax_err.set_title('MPJPE of this window (cm)', fontsize=10, color=COLORS['text'], loc='left')
        ax_err.legend(frameon=False, fontsize=8, loc='best', labelcolor=COLORS['text'])
        style_axes(ax_err)

        fig.suptitle(take['name'], x=0.02, y=0.97, ha='left', fontsize=14, fontweight='bold', color=COLORS['text'])
        fig.text(0.02, 0.915, f"{take['task']}  ·  observed frames {take['frames'][a - take['window'] + 1]}–{take['frames'][a]}"
                 f"  ·  window MPJPE {nanmean(take['err'][i]) * 100:.1f} cm (baseline {nanmean(take['err_base'][i]) * 100:.1f} cm)",
                 fontsize=10, color=COLORS['muted'])
        path = os.path.join(take_dir, f'{n:05d}_frame{take["frames"][a]}.png')
        fig.savefig(path, facecolor=COLORS['surface'])
        plt.close(fig)
        paths.append(path)

    # --- playback clips: observed window then the future, for a few evenly spaced windows
    if clips > 0 and len(take['anchors']):
        clip_fps = clip_fps or fps
        for i in sorted({int(round(x)) for x in np.linspace(0, len(take['anchors']) - 1, min(clips, len(take['anchors'])))}):
            frame = take['frames'][take['anchors'][i]]
            clip_dir = os.path.join(take_dir, 'clips', f'frame{frame}')
            clip_paths = render_clip(take, i, clip_dir, image_root, bounds, (top_c, top_half), y_max, dpi, fps,
                                     val_curve, hold=int(clip_fps))
            if not no_gif:
                save_gif(clip_paths, os.path.join(take_dir, 'clips', f'frame{frame}.gif'), clip_fps)
    return take['name'], paths


def filmstrip(take, i, path, fps, dpi, title):
    """Window i at a few horizons: the forecast playing out against the ground truth."""
    F = take['future']
    ks = sorted({1, max(1, F // 3), max(1, 2 * F // 3), F})
    bounds = take_bounds({'gt': take['gt'], 'pred': np.concatenate([take['input'], take['pred'].reshape(-1, 17, 3)])})
    fig = plt.figure(figsize=(4 * len(ks), 4.6), dpi=dpi, facecolor=COLORS['surface'])
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.86, wspace=0)
    for c, k in enumerate(ks):
        ax = fig.add_subplot(1, len(ks), c + 1, projection='3d', facecolor=COLORS['surface'])
        draw_window_3d(ax, take, i, k, bounds, -60)
        ax.set_title(f't+{k / fps:.1f} s  ·  {take["err"][i, k - 1] * 100:.0f} cm', fontsize=10, color=COLORS['text'])
    fig.legend(handles=legend_handles(), loc='upper right', ncol=3, frameon=False, fontsize=9, labelcolor=COLORS['text'])
    a = take['anchors'][i]
    fig.suptitle(f"{title}: {take['name']}, last observed frame {take['frames'][a]}  ·  "
                 f"window MPJPE {nanmean(take['err'][i]) * 100:.1f} cm", x=0.01, y=0.99, ha='left', fontsize=12,
                 color=COLORS['text'])
    fig.savefig(path, facecolor=COLORS['surface'], bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------- summary

def summarize(takes, meta, out_dir, fps, num_windows, dpi):
    os.makedirs(out_dir, exist_ok=True)
    F = meta['future_frames']
    ks = np.arange(1, F + 1)
    err = np.concatenate([t['err'] for t in takes])
    err_base = np.concatenate([t['err_base'] for t in takes])
    curve, curve_base = np.nanmean(err, 0), np.nanmean(err_base, 0)

    # MPJPE vs horizon
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=COLORS['surface'])
    ax.plot(ks, curve_base * 100, color=COLORS['baseline'], lw=2, marker='o', ms=4, label=LABELS['baseline'])
    ax.plot(ks, curve * 100, color=COLORS['pred'], lw=2, marker='o', ms=4, label=LABELS['pred'])
    end_label(ax, F, curve[-1] * 100, f'{curve[-1] * 100:.1f}')
    end_label(ax, F, curve_base[-1] * 100, f'{curve_base[-1] * 100:.1f}')
    ax.set_ylim(0, None)
    horizon_axis(ax, F, fps)
    ax.set_ylabel('MPJPE (cm)', color=COLORS['muted'])
    chart_title(ax, f'Error vs forecast horizon  ·  {len(err):,d} windows', ncol=2)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'horizon_mpjpe.png'), dpi=150, facecolor=COLORS['surface'])
    plt.close(fig)

    # per activity
    acts = {}
    for t in takes:
        acts.setdefault(t['task'], []).append(t)
    act_rows = sorted(((task, nanmean(np.concatenate([t['err'] for t in ts])), nanmean(np.concatenate([t['err_base'] for t in ts])),
                        sum(len(t['anchors']) for t in ts)) for task, ts in acts.items()), key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(act_rows) + 1.5), facecolor=COLORS['surface'])
    ya, h = np.arange(len(act_rows)), 0.38
    ax.barh(ya - h / 2, [r[1] * 100 for r in act_rows], height=h - 0.03, color=COLORS['pred'], label=LABELS['pred'])
    ax.barh(ya + h / 2, [r[2] * 100 for r in act_rows], height=h - 0.03, color=COLORS['baseline'], label=LABELS['baseline'])
    for yi, r in zip(ya, act_rows):
        ax.text(r[1] * 100, yi - h / 2, f' {r[1] * 100:.1f}', va='center', fontsize=8, color=COLORS['text'])
    ax.set_yticks(ya, [f'{r[0]}  (n={r[3]})' for r in act_rows])
    ax.invert_yaxis()
    ax.set_xlabel('mean MPJPE over the horizon (cm)', color=COLORS['muted'])
    chart_title(ax, 'Error by activity', ncol=2)
    style_axes(ax)
    ax.grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'per_activity_mpjpe.png'), dpi=150, facecolor=COLORS['surface'])
    plt.close(fig)

    # best / worst windows
    ranked = sorted((w for w in windows(takes) if np.isfinite(nanmean(w[0]['err'][w[1]]))),
                    key=lambda w: nanmean(w[0]['err'][w[1]]))
    def describe(w):
        t, i = w
        return {'take_name': t['name'], 'take_uid': t['uid'], 'task': t['task'],
                'last_observed_frame': t['frames'][t['anchors'][i]], 'mpjpe_m': nanmean(t['err'][i]),
                'baseline_mpjpe_m': nanmean(t['err_base'][i])}
    for title, chosen in (('best', ranked[:num_windows]), ('worst', ranked[::-1][:num_windows])):
        for r, (t, i) in enumerate(chosen):
            filmstrip(t, i, os.path.join(out_dir, f'{title}_window_{r + 1}.png'), fps, dpi, f'{title.capitalize()} window #{r + 1}')

    metrics = {
        'source': meta,
        'num_takes': len(takes),
        'num_windows': int(len(err)),
        'mpjpe_m': nanmean(err),
        'baseline_mpjpe_m': nanmean(err_base),
        'mpjpe_per_horizon_m': dict(zip([f'{k / fps:.1f}s' for k in ks], map(float, curve))),
        'baseline_mpjpe_per_horizon_m': dict(zip([f'{k / fps:.1f}s' for k in ks], map(float, curve_base))),
        'per_activity': {r[0]: {'mpjpe_m': r[1], 'baseline_mpjpe_m': r[2], 'windows': r[3]} for r in act_rows},
        'per_take': sorted(({'take_name': t['name'], 'take_uid': t['uid'], 'task': t['task'], 'windows': len(t['anchors']),
                             'mpjpe_m': nanmean(t['err']), 'baseline_mpjpe_m': nanmean(t['err_base'])} for t in takes),
                           key=lambda r: r['mpjpe_m']),
        'best_windows': [describe(w) for w in ranked[:num_windows]],
        'worst_windows': [describe(w) for w in ranked[::-1][:num_windows]],
    }
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as fp:
        json.dump(metrics, fp, indent=2)
    return metrics, curve


# ----------------------------------------------------------------------------- main

def select_takes(takes, args):
    if args.takes:
        wanted = [w.lower() for w in args.takes]
        return [t for t in takes if t['uid'] in args.takes or any(w in t['name'].lower() for w in wanted)]
    if args.num_takes <= 0:
        return takes
    # a take's GIF has one frame per saved window: short takes (window + future frames long) have a single
    # window and render as a still, so pick among the takes with several windows when there are any
    multi = [t for t in takes if len(t['anchors']) > 1]
    if multi:
        takes = multi
    if args.select in ('best', 'worst'):
        ranked = sorted(takes, key=lambda t: np.nan_to_num(nanmean(t['err']), nan=np.inf))
        return (ranked if args.select == 'best' else ranked[::-1])[:args.num_takes]
    if args.select == 'random':
        rng = np.random.default_rng(args.seed)
        return [takes[i] for i in rng.choice(len(takes), min(args.num_takes, len(takes)), replace=False)]
    if args.select == 'diverse':  # one take per activity, round-robin
        by_act = {}
        for t in takes:
            by_act.setdefault(t['task'], []).append(t)
        for group in by_act.values():  # longest takes (most windows) first
            group.sort(key=lambda t: -len(t['anchors']))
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
    parser.add_argument('--forecast_json', default='results/results_EgoCast_15Frames/EgoExo/videos/val_forecast.json',
                        help='written by main_train_egocast.py (latest validation) or main_test_forecast.py')
    parser.add_argument('--image_root', default='/home/jmk445/datasets/egodataset/dataset/image_takes/aria_214',
                        help='ego frames as <image_root>/<take_uid>/<frame>.png; "" to skip')
    parser.add_argument('--out_dir', default=None, help='default: <folder of forecast_json>/../forecast_visualizations/<json name>')
    parser.add_argument('--takes', nargs='*', help='take uids or substrings of take names to render')
    parser.add_argument('--num_takes', type=int, default=4, help='takes to render (<=0: all)')
    parser.add_argument('--select', default='diverse', choices=['first', 'best', 'worst', 'random', 'diverse'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--stride', type=int, default=1, help='render every Nth saved window of a take')
    parser.add_argument('--max_windows', type=int, default=0, help='cap windows per take (0: no cap)')
    parser.add_argument('--num_windows', type=int, default=3, help='best / worst windows drawn as filmstrips')
    parser.add_argument('--orbit', type=float, default=90, help='degrees the 3D camera orbits over a take')
    parser.add_argument('--dpi', type=int, default=100)
    parser.add_argument('--gif_fps', type=float, default=4, help='GIF frame rate (one frame per saved window)')
    parser.add_argument('--clips', type=int, default=3,
                        help='windows per take played frame by frame (observed window, then GT vs forecast); 0: off')
    parser.add_argument('--clip_fps', type=float, default=None, help='clip GIF frame rate (default: data fps)')
    parser.add_argument('--no_gif', action='store_true')
    parser.add_argument('--summary_only', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    print(f'loading {args.forecast_json}')
    with open(args.forecast_json) as fp:
        data = json.load(fp)
    meta = data['meta']
    fps = meta['fps']
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.forecast_json))),
                                           'forecast_visualizations', os.path.splitext(os.path.basename(args.forecast_json))[0])
    takes = [load_take(uid, take, meta) for uid, take in tqdm(data['takes'].items(), desc='parsing takes')]
    del data
    if not takes:
        raise SystemExit(f'{args.forecast_json} holds no saved forecasts (takes is empty; '
                         f"save_stride={meta.get('save_stride')}, windows_full={meta.get('metrics', {}).get('windows_full')}). "
                         'Re-export it with main_test_forecast.py.')

    metrics, curve = summarize(takes, meta, os.path.join(out_dir, 'summary'), fps, args.num_windows, args.dpi)
    print(f"MPJPE {metrics['mpjpe_m'] * 100:.2f} cm | baseline {metrics['baseline_mpjpe_m'] * 100:.2f} cm | "
          f"{metrics['num_takes']} takes, {metrics['num_windows']} windows")
    print(f"summary -> {os.path.join(out_dir, 'summary')}")
    if args.summary_only:
        return

    chosen = select_takes(takes, args)
    if not chosen:
        print('no takes matched')
        return
    print('rendering:', ', '.join(t['name'] for t in chosen))
    render = partial(render_take, out_dir=out_dir, image_root=args.image_root, stride=args.stride,
                     max_windows=args.max_windows, orbit=args.orbit, dpi=args.dpi, fps=fps, val_curve=curve,
                     clips=args.clips, clip_fps=args.clip_fps, no_gif=args.no_gif)
    with Pool(min(args.workers, len(chosen))) as pool:
        for name, paths in tqdm(pool.imap_unordered(render, chosen), total=len(chosen), desc='rendering takes'):
            if not args.no_gif:
                save_gif(paths, os.path.join(out_dir, name, f'{name}.gif'), args.gif_fps)
            print(f'  {name}: {len(paths)} windows -> {os.path.join(out_dir, name)}'
                  + ('  (one window: the take GIF is a still, see clips/ for playback)' if len(paths) == 1 else ''))


if __name__ == '__main__':
    main()
