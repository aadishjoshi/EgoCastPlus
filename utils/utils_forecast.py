import os
import json
import torch
import numpy as np
from tqdm import tqdm

'''
# --------------------------------------------
# evaluation of the forecasting model (stage 2), shared by main_train_egocast.py and main_test_forecast.py
# --------------------------------------------
'''


def evaluate_forecast(model, test_loader, fps, logger, tb_writer=None, epoch=0, current_step=0,
                      save_path=None, save_stride=1, meta=None):
    """MPJPE of the forecasting model over every val window, per future frame and per task,
    MPJVE over consecutive future frames and the error of the forecast camera position.
    The baseline holds the last observed (input) skeleton for every future frame.
    Padded future frames are excluded (visible / future_mask); MPJPE is also reported separately for full
    windows (every past and future frame real, the original evaluation set) and padded windows.

    With save_path, the forecasts of full windows spaced at least save_stride frames apart (by anchor, the
    last observed frame index) within each take are written there with write_forecasts, for visualize_forecast.py
    (full windows only: the visualizer slices complete windows out of the take).
    Best-of-K MPJPE: for models that draw several forecasts per window (model.predicted_samples,
    B x K x future x 17 x 3, e.g. the diffusion forecaster), the sample with the lowest MPJPE over the
    window (all future frames, annotated joints) is picked per window and averaged like MPJPE. Models with
    one forecast count as K = 1, so best-of-K equals MPJPE.
    Returns the metrics (in meters)."""
    if hasattr(model, 'reset_sampler'):
        model.reset_sampler()
    err_sum, base_sum, count = 0, 0, 0
    best_sum, num_samples = 0, 1
    vel_sum, vel_count = 0, 0
    aria_sum, aria_count = 0, 0
    split_err = {'full': [0, 0, 0, 0], 'padded': [0, 0, 0, 0]}  # error, baseline error, joint count, best-of-K error
    split_windows = {'full': 0, 'padded': 0}
    task_err, task_count = {}, {}
    forecasts = {}
    for test_data in tqdm(test_loader):
        model.feed_data(test_data, test=True)
        model.test()
        gt_position = model.current_gt()['position']
        predicted_position = model.current_prediction()['position']
        last_input = model.L[:, -1, :51].reshape(-1, 1, 17, 3)
        # B x future x 17, zero for the joints without annotation
        err = model.visible*torch.sqrt(torch.sum(torch.square(gt_position-predicted_position), axis=-1))
        base = model.visible*torch.sqrt(torch.sum(torch.square(gt_position-last_input), axis=-1))
        err_sum = err_sum + err.sum(axis=(0, 2))
        base_sum = base_sum + base.sum(axis=(0, 2))
        count = count + model.visible.sum(axis=(0, 2))
        # best-of-K: B x K x future x 17 errors, the sample with the smallest summed error of each window
        # (same annotated joints for every sample, so smallest sum = smallest MPJPE)
        samples = getattr(model, 'predicted_samples', None)
        if samples is None:
            samples = predicted_position[:, None]
        num_samples = samples.shape[1]
        sample_err = model.visible[:, None]*torch.sqrt(torch.sum(torch.square(gt_position[:, None]-samples), axis=-1))
        best_idx = sample_err.sum(axis=(2, 3)).argmin(dim=1)
        best = sample_err[torch.arange(sample_err.shape[0], device=sample_err.device), best_idx]
        best_sum = best_sum + best.sum(axis=(0, 2))
        # velocities between consecutive future frames, for joints annotated in both
        vel_visible = model.visible[:, 1:]*model.visible[:, :-1]
        vel_err = torch.sqrt(torch.sum(torch.square(torch.diff(gt_position, dim=1)-torch.diff(predicted_position, dim=1)), axis=-1))*fps
        vel_sum = vel_sum + (vel_visible*vel_err).sum()
        vel_count = vel_count + vel_visible.sum()
        aria_err = torch.sqrt(torch.sum(torch.square(model.aria[..., :3]-model.predicted_aria[..., :3]), axis=-1))
        aria_sum = aria_sum + (model.future_mask*aria_err).sum()
        aria_count = aria_count + model.future_mask.sum()
        full = model.full.to(err.device).bool()
        for name, sel in (('full', full), ('padded', ~full)):
            split_err[name][0] += err[sel].sum().item()
            split_err[name][1] += base[sel].sum().item()
            split_err[name][2] += model.visible[sel].sum().item()
            split_err[name][3] += best[sel].sum().item()
            split_windows[name] += int(sel.sum())
        for task, e, c in zip(test_data['task_name'], err.sum(axis=(1, 2)).tolist(), model.visible.sum(axis=(1, 2)).tolist()):
            task_err[task] = task_err.get(task, 0) + e
            task_count[task] = task_count.get(task, 0) + c
        if save_path:
            for i, (take_uid, anchor) in enumerate(zip(test_data['take_uid'], test_data['anchor'].tolist())):
                # spacing relative to the last saved window of the take, not anchor % save_stride: the
                # evaluated anchors start at min_past-1 and step by test_stride, so they can all miss
                # multiples of save_stride (e.g. min_past 10, test_stride 5 -> 9, 14, 19, ...)
                take_forecasts = forecasts.setdefault(take_uid, {})
                if full[i] and (not take_forecasts or anchor >= max(take_forecasts) + save_stride):
                    take_forecasts[anchor] = {
                        'pred': predicted_position[i].cpu().numpy(),
                        'aria': model.predicted_aria[i].cpu().numpy()}

    per_frame = (err_sum/count.clamp(min=1)).cpu()
    metrics = {
        'MPJPE': (err_sum.sum()/count.sum()).item(),
        'MPJVE': (vel_sum/vel_count).item(),
        'aria': (aria_sum/aria_count).item(),
        'MPJPE_baseline': (base_sum.sum()/count.sum()).item(),
        'MPJPE_per_frame': per_frame.tolist(),
        'MPJPE_baseline_per_frame': (base_sum/count.clamp(min=1)).cpu().tolist(),
        'num_samples': num_samples,
        'best_of_K_MPJPE': (best_sum.sum()/count.sum()).item(),
        'best_of_K_MPJPE_per_frame': (best_sum/count.clamp(min=1)).cpu().tolist(),
        'MPJPE_per_task': {task: task_err[task]/task_count[task] for task in sorted(task_err) if task_count[task] > 0},
        'windows_full': split_windows['full'],
        'windows_padded': split_windows['padded'],
    }
    for name, (e, b, c, k) in split_err.items():
        metrics['MPJPE_' + name] = e/c if c > 0 else None
        metrics['MPJPE_baseline_' + name] = b/c if c > 0 else None
        metrics['best_of_K_MPJPE_' + name] = k/c if c > 0 else None

    for task, e in metrics['MPJPE_per_task'].items():
        logger.info('<epoch:{:3d}, iter:{:8,d}, Task: {}, MPJPE[cm]: {:<.5f}'.format(epoch, current_step, task, e*100))
        if tb_writer is not None:
            tb_writer.add_scalar('val_task_MPJPE_cm/' + task, e*100, current_step)
    logger.info('<epoch:{:3d}, iter:{:8,d}, MPJPE per future frame [cm]: {}'.format(
        epoch, current_step, ' '.join('t+{}:{:.2f}'.format(k+1, e*100) for k, e in enumerate(metrics['MPJPE_per_frame']))))
    logger.info('<epoch:{:3d}, iter:{:8,d}, Average positional error [cm]: {:<.5f}, Average velocity error [cm/s]: {:<.5f}, Average aria position error [cm]: {:<.5f}, Positional error baseline (last input pose) [cm]: {:<.5f}\n'.format(
        epoch, current_step, metrics['MPJPE']*100, metrics['MPJVE']*100, metrics['aria']*100, metrics['MPJPE_baseline']*100))
    logger.info('<epoch:{:3d}, iter:{:8,d}, Best-of-{:d} MPJPE [cm]: {:<.5f}, per future frame: {}'.format(
        epoch, current_step, num_samples, metrics['best_of_K_MPJPE']*100,
        ' '.join('t+{}:{:.2f}'.format(k+1, e*100) for k, e in enumerate(metrics['best_of_K_MPJPE_per_frame']))))
    for name in ('full', 'padded'):
        if metrics['MPJPE_' + name] is not None:
            logger.info('<epoch:{:3d}, iter:{:8,d}, {} windows: {:,d}, MPJPE[cm]: {:<.5f}, best-of-{:d} MPJPE[cm]: {:<.5f}, baseline MPJPE[cm]: {:<.5f}'.format(
                epoch, current_step, name, metrics['windows_' + name], metrics['MPJPE_' + name]*100,
                num_samples, metrics['best_of_K_MPJPE_' + name]*100, metrics['MPJPE_baseline_' + name]*100))
    if tb_writer is not None:
        tb_writer.add_scalar('val/MPJPE_cm', metrics['MPJPE']*100, current_step)
        tb_writer.add_scalar('val/best_of_{}_MPJPE_cm'.format(num_samples), metrics['best_of_K_MPJPE']*100, current_step)
        for name in ('full', 'padded'):
            if metrics['MPJPE_' + name] is not None:
                tb_writer.add_scalar('val/MPJPE_{}_cm'.format(name), metrics['MPJPE_' + name]*100, current_step)
                tb_writer.add_scalar('val/baseline_MPJPE_{}_cm'.format(name), metrics['MPJPE_baseline_' + name]*100, current_step)
        tb_writer.add_scalar('val/MPJVE_cm_s', metrics['MPJVE']*100, current_step)
        tb_writer.add_scalar('val/aria_position_error_cm', metrics['aria']*100, current_step)
        tb_writer.add_scalar('val/baseline_MPJPE_cm', metrics['MPJPE_baseline']*100, current_step)
        for k, e in enumerate(metrics['MPJPE_per_frame']):
            tb_writer.add_scalar('val_future_MPJPE_cm/t+{:02d}'.format(k+1), e*100, current_step)
        tb_writer.flush()

    if save_path:
        forecasts = {take_uid: f for take_uid, f in forecasts.items() if f}
        write_forecasts(save_path, test_loader.dataset, forecasts, dict(meta or {}, fps=fps, save_stride=save_stride, metrics=metrics))
        logger.info('Saved the forecasts of {:,d} windows to [{:s}]'.format(sum(len(f) for f in forecasts.values()), save_path))
    return metrics


def to_list(x, visible=None):
    """Rounded nested lists for json; joints without annotation become null."""
    x = np.round(np.asarray(x, dtype=np.float64), 4)
    if visible is not None:
        x = np.where(np.asarray(visible)[..., None] > 0, x, np.nan)
    return [[None if np.isnan(v).any() else v.tolist() for v in frame] for frame in x] if x.ndim == 3 else x.tolist()


def write_forecasts(save_path, dataset, forecasts, meta):
    """{"meta": {window_size, future_frames, coord, ..., metrics},
        "takes": {take_uid: {take_name, task_name, frames, input, gt, aria,
                             forecasts: {anchor: {pred: future x 17 x 3, aria: future x A}}}}}
    input / gt / aria hold every frame of the take: the window ending at anchor is input[anchor-window+1: anchor+1]
    and its targets are gt[anchor+1: anchor+1+future_frames]."""
    takes = {}
    for take_uid, take_forecasts in forecasts.items():
        take = dataset.takes[take_uid]
        metadata = dataset.takes_metadata[take_uid]
        takes[take_uid] = {
            'take_name': metadata['take_name'],
            'task_name': metadata['parent_task_name'],
            'frames': take['frames'],
            'input': to_list(take['skel_in']),
            'gt': to_list(take['gt'], take['visible']),
            'aria': to_list(take['aria']),
            'forecasts': {str(anchor): {'pred': to_list(f['pred']), 'aria': to_list(f['aria'])}
                          for anchor, f in sorted(take_forecasts.items())}}
    meta = dict(meta, window_size=dataset.window, future_frames=dataset.future, coord=dataset.coord,
                pred_input=dataset.pred_input, split=dataset.split, min_past=dataset.min_past,
                min_future=dataset.min_future, max_gap=dataset.max_gap)
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    tmp_path = save_path + '.tmp'
    with open(tmp_path, 'w') as fp:
        json.dump({'meta': meta, 'takes': takes}, fp)
    os.replace(tmp_path, save_path)
