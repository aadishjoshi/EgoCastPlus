"""Evaluate training-free forecasting baselines on the test split of a forecasting option file,
with the same windows, joints and metrics as utils/utils_forecast.evaluate_forecast:

  last input pose      the last input pose repeated for every future frame
                       (= 'Positional error baseline (last input pose)' in the training logs)
  const vel n=N        constant velocity: per joint, the average velocity over the last N input frames,
                       v = (pose_t - pose_{t-N}) / N, extrapolated as pose_t + k*v for future frame t+k

No model or checkpoint is needed. The results are written to <path.root>/<task>/test_baselines.log.

Example:
    python main_test_baselines.py -opt options/jinhee_experiments/train_egocast_forecasting_velocity.json
"""
import os
import argparse
import logging
import torch
from torch.utils.data import DataLoader
from utils import utils_logger
from utils import utils_option as option
from utils.utils_stage1 import prepare_stage1
from data.select_dataset import define_Dataset

VELOCITY_WINDOWS = (1, 3, 5, 10)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-opt', type=str, required=True, help='Path to the forecasting option JSON file.')
    args = parser.parse_args()

    opt = option.dict_to_nonedict(option.parse(args.opt, is_train=True))
    test_opt = opt['datasets']['test']
    fps = test_opt['fps']
    F = test_opt['future_frames']

    logger_name = 'test_baselines'
    os.makedirs(opt['path']['log'], exist_ok=True)
    utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name + '.log'))
    logger = logging.getLogger(logger_name)

    if opt['stage1'] and test_opt['pred_input']:
        prepare_stage1(opt, logger_name, phases=['test'])
    test_set = define_Dataset(test_opt)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)

    methods = ['last input pose'] + ['const vel n={}'.format(n) for n in VELOCITY_WINDOWS]
    err_sum = {m: torch.zeros(F) for m in methods}
    vel_sum = {m: 0. for m in methods}
    task_err = {m: {} for m in methods}
    task_vel_err = {m: {} for m in methods}
    count, vel_count, task_count, task_vel_count = torch.zeros(F), 0., {}, {}
    k = torch.arange(1, F + 1, dtype=torch.float32)[None, :, None, None]
    for data in test_loader:
        past = data['cond'][..., :51].reshape(data['cond'].shape[0], -1, 17, 3)   # B x window x 17 x 3
        gt, visible = data['gt'], data['visible']
        if not test_opt['pred_input']:
            # ground-truth inputs are 0 where a joint is not annotated: also require the joint
            # in the input frames the baselines use (last and last-N)
            W = past.shape[1]
            past_visible = torch.stack([test_set.takes[u]['visible'][a - W + 1: a + 1]
                                        for u, a in zip(data['take_uid'], data['anchor'].tolist())])
            visible = visible*(past_visible[:, -1]*past_visible[:, -1 - max(VELOCITY_WINDOWS)])[:, None]
        last = past[:, -1:]
        preds = {'last input pose': last.expand_as(gt)}
        for n in VELOCITY_WINDOWS:
            v = (past[:, -1] - past[:, -1 - n])[:, None]/n                         # per-frame displacement
            preds['const vel n={}'.format(n)] = last + k*v

        vel_visible = visible[:, 1:]*visible[:, :-1]
        count += visible.sum(axis=(0, 2))
        vel_count += vel_visible.sum().item()
        for task, c, vc in zip(data['task_name'], visible.sum(axis=(1, 2)).tolist(), vel_visible.sum(axis=(1, 2)).tolist()):
            task_count[task] = task_count.get(task, 0) + c
            task_vel_count[task] = task_vel_count.get(task, 0) + vc
        for m, p in preds.items():
            err = visible*torch.sqrt(((gt - p)**2).sum(-1))
            err_sum[m] += err.sum(axis=(0, 2))
            vel_err = torch.sqrt(((torch.diff(gt, dim=1) - torch.diff(p, dim=1))**2).sum(-1))*fps
            vel_sum[m] += (vel_visible*vel_err).sum().item()
            for task, e, ve in zip(data['task_name'], err.sum(axis=(1, 2)).tolist(), (vel_visible*vel_err).sum(axis=(1, 2)).tolist()):
                task_err[m][task] = task_err[m].get(task, 0) + e
                task_vel_err[m][task] = task_vel_err[m].get(task, 0) + ve

    logger.info('Training-free baselines on [{}], input: {}'.format(
        test_opt['split'], 'stage-1 predictions' if test_opt['pred_input'] else 'ground truth'))
    for m in methods:
        per_frame = err_sum[m]/count.clamp(min=1)
        logger.info('{:16s} MPJPE {:.2f} cm | MPJVE {:.2f} cm/s | {}'.format(
            m, 100*err_sum[m].sum()/count.sum(), 100*vel_sum[m]/vel_count,
            ' '.join('t+{}:{:.2f}'.format(i + 1, 100*e) for i, e in enumerate(per_frame))))
        logger.info('{:16s} MPJPE per task [cm]: {}'.format(m, ' '.join(
            '{}:{:.2f}'.format(t, 100*task_err[m][t]/task_count[t]) for t in sorted(task_count) if task_count[t] > 0)))
        logger.info('{:16s} MPJVE per task [cm/s]: {}'.format(m, ' '.join(
            '{}:{:.2f}'.format(t, 100*task_vel_err[m][t]/task_vel_count[t]) for t in sorted(task_vel_count) if task_vel_count[t] > 0)))


if __name__ == '__main__':
    main()
