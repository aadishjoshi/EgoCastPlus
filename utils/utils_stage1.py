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
        position = model.current_prediction()['position'].cpu().tolist()
        preds[data['take_uid'][0]] = {"take_name": data['take_name'][0], "body": dict(zip(frames, position))}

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
