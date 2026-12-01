import os
import copy
import glob
import json
import logging
import torch
from torch.utils.data import DataLoader
from utils import utils_option as option
from data.select_dataset import define_Dataset
from models.select_model import define_Model

'''
# --------------------------------------------
# stage-1 (current-frame estimation) predictions used as the input of the forecasting model
# --------------------------------------------
'''


def load_stage1_opt(stage1_dir):
    """Latest train option json saved by main_train_egocast.py in <stage1_dir>/options."""
    opt_paths = sorted(glob.glob(os.path.join(stage1_dir, 'options', 'train_*.json')), key=os.path.getmtime)
    if not opt_paths:
        raise FileNotFoundError('no train_*.json option file in [{}]'.format(os.path.join(stage1_dir, 'options')))
    with open(opt_paths[-1]) as f:
        return json.load(f)


def export_stage1_predictions(stage1_dir, checkpoint, split, out_path, logger_name='train'):
    """Run the stage-1 model over every full take of `split` and save its per-frame skeletons
    to `out_path`, in the format of <task>/videos/<split>_pred.json:
    {take_uid: {"take_name": ..., "body": {frame: 17x3}}}
    A stage-1 model with netG.uncertainty also writes "log_b": {frame: 17}, its per-joint Laplace log-scale.
    """
    logger = logging.getLogger(logger_name)
    opt = load_stage1_opt(stage1_dir)
    load_path = os.path.join(stage1_dir, 'models', checkpoint)
    if not os.path.exists(load_path):
        raise FileNotFoundError('stage-1 checkpoint [{}] does not exist'.format(load_path))
    opt['path']['models'] = os.path.join(stage1_dir, 'models')
    opt['path']['pretrained_netG'] = load_path
    opt['path']['pretrained'] = load_path
    opt['path']['pretrained_netE'] = None
    dataset_opt = copy.deepcopy(opt['datasets']['test'])
    dataset_opt['split'] = split
    dataset_opt['full_sequence'] = True
    opt = option.dict_to_nonedict(opt)

    logger.info('Exporting stage-1 [{:s}] predictions on [{:s}] to [{:s}]'.format(load_path, split, out_path))
    dataset = define_Dataset(dataset_opt)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1, drop_last=False, pin_memory=True)
    model = define_Model(opt)
    model.init_test()

    preds = {}
    for index, data in enumerate(loader):
        logger.info('stage-1 [{:s}] take {}/{}'.format(split, index, len(loader)))
        model.feed_data(data, test=True)
        model.test()
        frames = [t[0] for t in data['t']]
        prediction = model.current_prediction()
        position = prediction['position'].cpu().tolist()
        preds[data['take_uid'][0]] = {"take_name": data['take_name'][0], "body": dict(zip(frames, position))}
        if 'log_b' in prediction:
            preds[data['take_uid'][0]]['log_b'] = dict(zip(frames, prediction['log_b'].cpu().tolist()))

    tmp_path = out_path + '.tmp'
    with open(tmp_path, 'w') as fp:
        json.dump(preds, fp)
    os.replace(tmp_path, out_path)
    del model
    torch.cuda.empty_cache()


def prepare_stage1(opt, logger_name='train', phases=None):
    """Point every forecasting dataset with pred_input at the stage-1 predictions of its split,
    exporting them once from the run in opt['stage1']['root'] into <task>/stage1_preds/
    (or opt['stage1']['preds_dir']).
    phases: dataset phases to prepare (default: all)."""
    logger = logging.getLogger(logger_name)
    stage1_dir = opt['stage1']['root']
    checkpoint = opt['stage1']['checkpoint'] or 'best_G.pth'
    stage1_opt = load_stage1_opt(stage1_dir)
    stage1_coord = stage1_opt['datasets']['test']['coord']
    # opt['stage1']['preds_dir'] reuses the predictions cached by another run
    out_dir = opt['stage1'].get('preds_dir') or os.path.join(opt['path']['task'], 'stage1_preds')
    os.makedirs(out_dir, exist_ok=True)

    for phase, dataset_opt in opt['datasets'].items():
        if not dataset_opt['pred_input'] or (phases is not None and phase not in phases):
            continue
        # the stage-1 skeletons are in the coordinates of its own dataset: the forecasting dataset converts them
        dataset_opt['stage1_coord'] = stage1_coord
        out_path = os.path.join(out_dir, '{}_pred_{}.json'.format(dataset_opt['split'], os.path.splitext(checkpoint)[0]))
        if os.path.exists(out_path):
            logger.info('Using cached stage-1 predictions [{:s}]'.format(out_path))
        else:
            export_stage1_predictions(stage1_dir, checkpoint, dataset_opt['split'], out_path, logger_name)
        dataset_opt['stage1_pred'] = out_path


class UncertaintyCalibration:
    """Calibration of the stage-1 Laplace scale b (netG.uncertainty) over the annotated joints:
    a calibrated b equals the expected mean absolute coordinate error |pred - gt|_1 / 3 of its joint."""

    def __init__(self, num_bins=5):
        self.num_bins = num_bins
        self.b, self.err = [], []

    def add(self, pred, gt, log_b, visible):
        """pred, gt: T x 17 x 3, log_b, visible: T x 17"""
        mask = visible.reshape(-1).bool()
        self.b.append(torch.exp(log_b).reshape(-1)[mask].detach().float().cpu())
        self.err.append((torch.abs(pred - gt).mean(-1)).reshape(-1)[mask].detach().float().cpu())

    def summary(self):
        b, err = torch.cat(self.b), torch.cat(self.err)
        if len(b) < 2:
            return None
        rank = lambda x: torch.argsort(torch.argsort(x)).float()
        corr = lambda x, y: torch.corrcoef(torch.stack([x, y]))[0, 1].item()
        # bins of equal size by predicted b: mean b vs mean observed error per bin
        order = torch.argsort(b)
        bins = [(b[idx].mean().item(), err[idx].mean().item()) for idx in torch.chunk(order, self.num_bins)]
        return {'mean_b_cm': b.mean().item()*100,
                'mean_abs_err_cm': err.mean().item()*100,
                'nll': (3*err/b + 3*torch.log(b)).mean().item(),
                'pearson': corr(b, err),
                'spearman': corr(rank(b), rank(err)),
                'bins_cm': [(mb*100, me*100) for mb, me in bins]}

    def log(self, logger, prefix=''):
        s = self.summary()
        if s is None:
            return None
        logger.info('{}uncertainty: mean b {:.2f} cm, mean |err| per coordinate {:.2f} cm, NLL {:.4f}, '
                    'corr(b, |err|) pearson {:.3f} spearman {:.3f}'.format(
                        prefix, s['mean_b_cm'], s['mean_abs_err_cm'], s['nll'], s['pearson'], s['spearman']))
        logger.info('{}calibration (b bins, low -> high), mean b / mean |err| [cm]: {}'.format(
            prefix, ', '.join('{:.2f}/{:.2f}'.format(mb, me) for mb, me in s['bins_cm'])))
        return s
