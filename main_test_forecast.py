"""Evaluate a forecasting checkpoint on the test split of a forecasting option file and save its
forecasts for visualize_forecast.py.

Example:
    python main_test_forecast.py -opt options/aj_experiments/train_egocast_forecasting.json
    python main_test_forecast.py -opt options/aj_experiments/train_egocast_forecasting.json \\
        --checkpoint results/results_EgoCast_15Frames/EgoExo/models/20000_G.pth --save_stride 5
    python main_test_forecast.py -opt options/aj_experiments/train_egocast_diffusion.json --test_stride 1
"""
import os
import argparse
import logging
from torch.utils.data import DataLoader
from utils import utils_logger
from utils import utils_option as option
from utils.utils_stage1 import prepare_stage1
from utils.utils_forecast import evaluate_forecast
from data.select_dataset import define_Dataset
from models.select_model import define_Model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-opt', type=str, required=True, help='Path to the forecasting option JSON file.')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='forecasting model to evaluate (default: <path.root>/<task>/models/best_G.pth)')
    parser.add_argument('--out', type=str, default=None,
                        help='forecasts json (default: <path.root>/<task>/videos/<split>_forecast_<checkpoint name>.json)')
    parser.add_argument('--save_stride', type=int, default=None,
                        help='save every save_stride-th window (default: datasets.test.save_stride, else 1)')
    parser.add_argument('--test_stride', type=int, default=None,
                        help='evaluate every test_stride-th window (default: datasets.test.test_stride)')
    args = parser.parse_args()

    opt = option.parse(args.opt, is_train=True)
    checkpoint = args.checkpoint or os.path.join(opt['path']['models'], 'best_G.pth')
    if not os.path.exists(checkpoint):
        raise FileNotFoundError('checkpoint [{}] does not exist'.format(checkpoint))
    opt['path']['pretrained_netG'] = checkpoint
    opt['path']['pretrained'] = checkpoint
    # EMA weights (E_decay > 0, e.g. the diffusion forecaster) are saved next to G as <iter>_E.pth
    ema_checkpoint = checkpoint[:-len('_G.pth')] + '_E.pth' if checkpoint.endswith('_G.pth') else None
    if opt['train'].get('E_decay') and ema_checkpoint and os.path.exists(ema_checkpoint):
        opt['path']['pretrained_netE'] = ema_checkpoint
    opt = option.dict_to_nonedict(opt)
    test_opt = opt['datasets']['test']
    if args.test_stride:
        test_opt['test_stride'] = args.test_stride
    save_stride = args.save_stride or test_opt['save_stride'] or 1
    out = args.out or os.path.join(opt['path']['images'], '{}_forecast_{}.json'.format(
        test_opt['split'], os.path.splitext(os.path.basename(checkpoint))[0]))

    logger_name = 'test_forecast'
    os.makedirs(opt['path']['log'], exist_ok=True)
    utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name+'.log'))
    logger = logging.getLogger(logger_name)
    logger.info('Evaluating [{:s}] on [{:s}]'.format(checkpoint, test_opt['split']))

    if opt['stage1'] and test_opt['pred_input']:
        # only the test split: the train split (and its stage-1 export) is not needed
        prepare_stage1(opt, logger_name, phases=['test'])

    test_set = define_Dataset(test_opt)
    test_loader = DataLoader(test_set, batch_size=test_opt['dataloader_batch_size'], shuffle=False,
                             num_workers=1, drop_last=False, pin_memory=True)
    model = define_Model(opt)
    model.init_test()
    evaluate_forecast(model, test_loader, test_opt['fps'], logger, save_path=out, save_stride=save_stride,
                      meta={'checkpoint': checkpoint})


if __name__ == '__main__':
    main()
