import os.path
import math
import wandb
import argparse
import random
import numpy as np
from collections import OrderedDict
import logging
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils import utils_logger
from utils import utils_option as option
from data.select_dataset import define_Dataset
from models.select_model import define_Model
from utils import utils_transform
from utils.utils_stage1 import prepare_stage1
import torchvision.transforms as T
import pickle
#from utils import utils_visualize as vis
from matplotlib import pyplot as plt
from tqdm import tqdm
from mpl_toolkits.mplot3d import Axes3D
import json



def wandb_3dplot(gt,pr,visibility,video_dir,pos,vel,aria):
    if not os.path.exists(video_dir):
                os.makedirs(video_dir) 

    # Create and log the evolving 3D pose plot
    joint_connections = [(1,4),(1,2),(2,12),(12,7),(2,5),(2,15),(15,3),(3,10),(5,13),(13,0),(5,9),(9,8),(8,14),(9,6),(6,16),(16,11),(6,15),(5,15)]
    for t, (keypoints,pr,visibility,aria_) in enumerate(tqdm(zip(gt,pr,visibility,aria[0]))):
        # Convert the PyTorch tensor to a NumPy array for plotting
        keypoints_np = keypoints.numpy()
        pr_np = pr.numpy()
        aria_np = aria_.numpy()

        # Create a Matplotlib 3D plot for each time step
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Extract x, y, and z coordinates from keypoints
        x = keypoints_np[:, 0]
        y = keypoints_np[:, 1]
        z = keypoints_np[:, 2]

        # Extract x, y, and z coordinates from keypoints
        x_pr = pr_np[:, 0]
        y_pr = pr_np[:, 1]
        z_pr = pr_np[:, 2]

        # Extract x, y, and z coordinates from keypoints
        x_aria = aria_np[0]
        y_aria = aria_np[1]
        z_aria = aria_np[2]

        ax.scatter(x_aria, y_aria, z_aria, c='r', marker='o')

        # Plot the keypoints with different colors based on visibility
        for i in range(len(x)):
            if visibility[i] != 0:
                ax.scatter(x[i], y[i], z[i], c='b', marker='o')

        for connection in joint_connections:
            joint1, joint2 = connection
            if visibility[joint1] == 1 and visibility[joint2] == 1:
                ax.plot([x[joint1], x[joint2]], [y[joint1], y[joint2]], [z[joint1], z[joint2]], c='b')

        # Plot the keypoints with different colors based on visibility
        for i in range(len(x)):
            if visibility[i] != 0:
                ax.scatter(x_pr[i], y_pr[i], z_pr[i], c='g', marker='o')

        for connection in joint_connections:
            joint1, joint2 = connection
            if visibility[joint1] == 1 and visibility[joint2] == 1:
                ax.plot([x_pr[joint1], x_pr[joint2]], [y_pr[joint1], y_pr[joint2]], [z_pr[joint1], z_pr[joint2]], c='g')

        err = np.around(pos.cpu().numpy(),2)
        ve = np.around(vel.cpu().numpy(),2)
        ax.set_title('Sequence:'+video_dir.split('/')[-1]+' MPJPE:'+str(err)+ ' MPJVE:'+str(ve))
        ax.view_init(elev=111, azim=0)

        
        ax.grid(False)
        # Hide axes ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        plt.savefig(os.path.join(video_dir,str(t).zfill(5)+'.png'))
        plt.close()


def save_videos(gt,pr,visibility,video_dir):

    joint_connections = [(1,4),(1,2),(2,12),(12,7),(2,5),(2,15),(15,3),(3,10),(5,13),(13,0),(5,9),(9,8),(8,14),(9,6),(6,16),(16,11),(6,15),(5,15)]

    # draw skeleton
    if not os.path.exists(video_dir):
                os.makedirs(video_dir) 
    frames = len(gt)#min(900,len(gt))
    for idx in tqdm(range(0,frames)):
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        for i in range(0, len(joint_connections)):
            if visibility[idx][joint_connections[i][0]] == 0 or visibility[idx][joint_connections[i][1]] == 0:
                continue
            gt_1 = gt[idx][joint_connections[i][0]].cpu()
            gt_2 = gt[idx][joint_connections[i][1]].cpu()
            pr_1 = pr[idx][joint_connections[i][0]].cpu()
            pr_2 = pr[idx][joint_connections[i][1]].cpu()
            ax.scatter([gt_1[0], gt_2[0]], [gt_1[1], gt_2[1]], [gt_1[2], gt_2[2]],alpha=0.5,c='red')
            ax.plot([gt_1[0], gt_2[0]], [gt_1[1], gt_2[1]], [gt_1[2], gt_2[2]],alpha=0.5,c='red')
            ax.scatter([pr_1[0], pr_2[0]], [pr_1[1], pr_2[1]], [pr_1[2], pr_2[2]],alpha=1,c='blue')
            ax.plot([pr_1[0], pr_2[0]], [pr_1[1], pr_2[1]], [pr_1[2], pr_2[2]],alpha=1,c='blue')
        plt.xlim([-2,2])
        plt.ylim([0,2])
        ax.set_zlim(0,3)
        ax.view_init(elev=111, azim=-90)
        ax.grid(False)
        # Hide axes ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        plt.savefig(os.path.join(video_dir,str(idx).zfill(5)+'.png'))
        plt.close()


save_animation = False
resolution = (800,800)

def test_forecast(model, test_loader, logger, tb_writer, epoch, current_step):
    """MPJPE of the forecasting model over every val window, per future frame and per task.
    The baseline holds the last observed (input) skeleton for every future frame."""
    err_sum, base_sum, count = 0, 0, 0
    task_err, task_count = {}, {}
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
        for task, e, c in zip(test_data['task_name'], err.sum(axis=(1, 2)).tolist(), model.visible.sum(axis=(1, 2)).tolist()):
            task_err[task] = task_err.get(task, 0) + e
            task_count[task] = task_count.get(task, 0) + c

    per_frame = (err_sum/count.clamp(min=1)).cpu()
    pos_error = (err_sum.sum()/count.sum()).item()
    pos_error_baseline = (base_sum.sum()/count.sum()).item()
    for task in sorted(task_err):
        if task_count[task] > 0:
            logger.info('<epoch:{:3d}, iter:{:8,d}, Task: {}, MPJPE[cm]: {:<.5f}'.format(
                epoch, current_step, task, task_err[task]/task_count[task]*100))
            if tb_writer is not None:
                tb_writer.add_scalar('val_task_MPJPE_cm/' + task, task_err[task]/task_count[task]*100, current_step)
    logger.info('<epoch:{:3d}, iter:{:8,d}, MPJPE per future frame [cm]: {}'.format(
        epoch, current_step, ' '.join('t+{}:{:.2f}'.format(k+1, e*100) for k, e in enumerate(per_frame.tolist()))))
    logger.info('<epoch:{:3d}, iter:{:8,d}, Average positional error [cm]: {:<.5f}, Positional error baseline (last input pose) [cm]: {:<.5f}\n'.format(
        epoch, current_step, pos_error*100, pos_error_baseline*100))
    if tb_writer is not None:
        tb_writer.add_scalar('val/MPJPE_cm', pos_error*100, current_step)
        tb_writer.add_scalar('val/baseline_MPJPE_cm', pos_error_baseline*100, current_step)
        for k, e in enumerate(per_frame.tolist()):
            tb_writer.add_scalar('val_future_MPJPE_cm/t+{:02d}'.format(k+1), e*100, current_step)
        tb_writer.flush()
    wandb.log({'MPJPE':pos_error*100,'MPJPE_baseline':pos_error_baseline*100})
    return pos_error

def main(json_path='options/train_egocast_imu.json'):

    '''
    # ----------------------------------------
    # Step--1 (prepare opt)
    # ----------------------------------------
    '''
    
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', type=str, default=json_path, help='Path to option JSON file.')

    opt = option.parse(parser.parse_args().opt, is_train=True)
    wandb.init(project="EgoCast",config=opt, mode = opt['wandb_mode'], name=opt['wandb_name'])
    paths = (path for key, path in opt['path'].items() if 'pretrained' not in key)
    if isinstance(paths, str):
        if not os.path.exists(paths):
            os.makedirs(paths)
    else:
        for path in paths:
            if not os.path.exists(path):
                os.makedirs(path)

    # ----------------------------------------
    # update opt
    # ----------------------------------------
    # -->-->-->-->-->-->-->-->-->-->-->-->-->-
    resume_iter = opt['train'].get('resume_iter')
    if resume_iter is not None:
        init_iter = int(resume_iter)
        init_path_G = os.path.join(opt['path']['models'], '{}_G.pth'.format(init_iter))
        if not os.path.exists(init_path_G):
            raise FileNotFoundError('resume_iter={} but [{}] does not exist'.format(init_iter, init_path_G))
    else:
        init_iter, init_path_G = option.find_last_checkpoint(opt['path']['models'], net_type='G')
    if init_path_G is not None:
        opt['path']['pretrained_netG'] = init_path_G
        opt['path']['pretrained'] = init_path_G
    # E / optimizer are only saved for the same step when E_decay > 0 / G_optimizer_reuse
    init_path_E = os.path.join(opt['path']['models'], '{}_E.pth'.format(init_iter))
    if init_path_G is not None and os.path.exists(init_path_E):
        opt['path']['pretrained_netE'] = init_path_E
    init_path_optimizerG = os.path.join(opt['path']['models'], '{}_optimizerG.pth'.format(init_iter))
    if init_path_G is not None and os.path.exists(init_path_optimizerG):
        opt['path']['pretrained_optimizerG'] = init_path_optimizerG
    current_step = init_iter

    # checkpoints are saved before testing, so a checkpoint on a test step may not have
    # been evaluated yet: rewind one step and run that test before resuming training
    test_first = False
    if init_iter > 0 and init_iter % opt['train']['checkpoint_test'] == 0:
        current_step = init_iter - 1
        test_first = True

    # --<--<--<--<--<--<--<--<--<--<--<--<--<-

    # ----------------------------------------
    # save opt to  a '../option.json' file
    # ----------------------------------------
    option.save(opt)

    # ----------------------------------------
    # return None for missing key
    # ----------------------------------------
    opt = option.dict_to_nonedict(opt)

    # ----------------------------------------
    # configure logger
    # ----------------------------------------
    logger_name = 'train'
    utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name+'.log'))
    logger = logging.getLogger(logger_name)
    logger.info(option.dict2str(opt))
    # ----------------------------------------
    # seed
    # ----------------------------------------
    seed = opt['train']['manual_seed']
    if seed is None:
        seed = random.randint(1, 10000)
    logger.info('Random seed: {}'.format(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # ----------------------------------------
    # forecasting: stage-1 predictions as input
    # ----------------------------------------
    forecasting = opt['model'] == 'egocast_forecast'
    if forecasting and opt['stage1']:
        prepare_stage1(opt, logger_name)


    '''
    # ----------------------------------------
    # Step--2 (creat dataloader)
    # ----------------------------------------
    '''

    # ----------------------------------------
    # 1) create_dataset
    # 2) creat_dataloader for train and test
    # ----------------------------------------


    for phase, dataset_opt in opt['datasets'].items():
   
        if phase == 'train':
     
            train_set = define_Dataset(dataset_opt)
            # drop_last=True below, so a partial last batch is not an iteration
            train_size = len(train_set) // dataset_opt['dataloader_batch_size']
            logger.info('Number of train samples: {:,d}, iters per epoch: {:,d}'.format(len(train_set), train_size))
            train_loader = DataLoader(train_set,
                                      batch_size=dataset_opt['dataloader_batch_size'],
                                      shuffle=dataset_opt['dataloader_shuffle'],
                                      num_workers=dataset_opt['dataloader_num_workers'],
                                      drop_last=True,
                                      pin_memory=True,
                                      generator=torch.Generator().manual_seed(seed)
                                      )
        elif phase == 'test':
            test_set = define_Dataset(dataset_opt)
            test_loader = DataLoader(test_set, batch_size=dataset_opt['dataloader_batch_size'],
                                     shuffle=False, num_workers=1,
                                     drop_last=False, pin_memory=True
                                    )
        else:
            raise NotImplementedError("Phase [%s] is not recognized." % phase)

    '''
    # ----------------------------------------
    # Step--3 (initialize model)
    # ----------------------------------------
    '''
    
    model = define_Model(opt)

    if opt['merge_bn'] and current_step > opt['merge_bn_startpoint']:
        logger.info('^_^ -----merging bnorm----- ^_^')
        model.merge_bnorm_test()

    logger.info(model.info_network())
    model.init_train()
    logger.info(model.info_params())

    '''
    # ----------------------------------------
    # Step--4 (main training)
    # ----------------------------------------
    '''
    constant = np.load('data/mean_with_off.npy')
    constant = torch.from_numpy(constant)
    test_step = 0
    if init_path_G is not None:
        logger.info('Resuming from iteration {:d} using [{:s}]'.format(init_iter, init_path_G))

    # every schedule setting (max_iter, checkpoint_*, G_scheduler_milestones,
    # merge_bn_startpoint) counts ITERATIONS (optimizer steps); `epochs` is
    # converted to iterations here. If both are set, whichever ends first wins.
    iters_per_epoch = len(train_loader)
    max_iter = opt['train']['max_iter']
    if opt['train']['epochs']:
        epoch_iters = opt['train']['epochs'] * iters_per_epoch
        max_iter = min(max_iter, epoch_iters) if max_iter else epoch_iters
    if max_iter:
        logger.info('Training for {:,d} iters = {:.1f} epochs ({:,d} iters per epoch)'.format(
            max_iter, max_iter / iters_per_epoch, iters_per_epoch))
    else:
        logger.info('No max_iter/epochs set: training until stopped ({:,d} iters per epoch)'.format(iters_per_epoch))
    for key in ['checkpoint_print', 'checkpoint_save', 'checkpoint_test']:
        every = opt['train'][key]
        logger.info('{}: every {:,d} iters = {:.1f} epochs'.format(key, every, every / iters_per_epoch))
        if max_iter and every > max_iter:
            logger.warning('{} ({:,d} iters) is larger than the whole run ({:,d} iters): it never triggers'.format(key, every, max_iter))

    # ReduceLROnPlateau watches either the val positional error after each test
    # or the mean train loss over each checkpoint_print window
    plateau_monitor = opt['train']['G_scheduler_monitor'] or 'val'
    use_plateau = opt['train']['G_scheduler_type'] == 'ReduceLROnPlateau'
    if use_plateau:
        if plateau_monitor not in ('val', 'train'):
            raise ValueError('G_scheduler_monitor must be "val" or "train", got [{}]'.format(plateau_monitor))
        logger.info('ReduceLROnPlateau monitoring [{:s}]'.format(plateau_monitor))
    train_losses = []
    # best val positional error of this process (not restored on resume), saved as best_G.pth
    best_pos_error = float('inf')
    best_step = None

    def step_plateau(metric):
        lr_before = model.current_learning_rate()
        model.step_plateau(metric)
        lr_after = model.current_learning_rate()
        if lr_after < lr_before:
            logger.info('No improvement on [{:s}]: lr reduced {:.3e} -> {:.3e}'.format(plateau_monitor, lr_before, lr_after))

    def finish_test(pos_error):
        nonlocal best_pos_error, best_step, test_first
        if pos_error < best_pos_error:
            best_pos_error = pos_error
            best_step = current_step
            logger.info('New best positional error {:.5f} cm at iter {:,d}: saving best model.'.format(best_pos_error*100, best_step))
            model.save('best')
        if use_plateau and plateau_monitor == 'val' and not test_first:
            step_plateau(pos_error)
        test_first = False

    # tensorboard: on unless "tensorboard": false in the option json.
    # purge_step drops events past the resume step left over from an interrupted run
    tb_writer = None
    if opt['tensorboard'] is not False:
        tb_dir = os.path.join(opt['path']['log'], 'tensorboard')
        tb_writer = SummaryWriter(tb_dir, purge_step=current_step + 1 if current_step > 0 else None)
        logger.info('TensorBoard logging to [{:s}]: run `tensorboard --logdir {:s}`'.format(tb_dir, tb_dir))

    epoch = current_step // iters_per_epoch
    done = False
    while not done:
        for i, train_data in enumerate(train_loader):
            
            current_step += 1
            if max_iter and current_step > max_iter:
                done = True
                break
            if not test_first:
                # -------------------------------
                # 1) feed patch pairs
                # -------------------------------
                
                model.feed_data(train_data)
                
                # -------------------------------
                # 2) optimize parameters
                # -------------------------------
                model.optimize_parameters(current_step)

                # -------------------------------
                # 3) update learning rate
                # -------------------------------
                model.update_learning_rate(current_step)
                train_losses.append(model.log_dict['total_loss'])
                if tb_writer is not None:
                    # log_dict is shared with wandb_dict below, which adds train_step and lr
                    for k, v in model.log_dict.items():
                        if k not in ('train_step', 'lr'):
                            tb_writer.add_scalar('train/' + k, v, current_step)
                    tb_writer.add_scalar('train/lr', model.current_learning_rate(), current_step)
                    # grads are still on the params: zero_grad only runs at the next step
                    grads = [p.grad.detach().norm() for p in model.netG.parameters() if p.grad is not None]
                    tb_writer.add_scalar('train/grad_norm', torch.stack(grads).norm().item(), current_step)
                wandb_dict = model.log_dict
                wandb_dict['train_step']=current_step
                wandb_dict['lr']=model.current_learning_rate()
                wandb.log(wandb_dict)

                # -------------------------------
                # merge bnorm
                # -------------------------------
                if opt['merge_bn'] and opt['merge_bn_startpoint'] == current_step:
                    logger.info('^_^ -----merging bnorm----- ^_^')
                    model.merge_bnorm_train()
                    model.print_network()

                # -------------------------------
                # 4) training information
                # -------------------------------
                if current_step % opt['train']['checkpoint_print'] == 0:
                    logs = model.current_log()  # such as loss
                    message = '<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}> '.format(epoch, current_step, model.current_learning_rate())
                    for k, v in logs.items():  # merge log information into message
                        message += '{:s}: {:.3e} '.format(k, v)
                    logger.info(message)
                    if use_plateau and plateau_monitor == 'train':
                        step_plateau(sum(train_losses) / len(train_losses))
                    train_losses = []

                # -------------------------------
                # 5) save model
                # -------------------------------
                if current_step % opt['train']['checkpoint_save'] == 0:
                    logger.info('Saving the model.')
                    model.save(current_step)

            # -------------------------------
            # 6) testing
            # -------------------------------
            if current_step % opt['train']['checkpoint_test'] == 0 and forecasting:
                test_step+=1
                finish_test(test_forecast(model, test_loader, logger, tb_writer, epoch, current_step))

            elif current_step % opt['train']['checkpoint_test'] == 0:

                pos_error = []
                vel_error = []
                pos_error_hands = []
                pos_error_baseline = []
                tasks = []
                test_step+=1
                inference_dict = {}
                gt_dict = {}
                baseline_dict = {}
                
                for index, test_data in enumerate(test_loader):

                    logger.info("testing the sample {}/{}".format(index, len(test_loader)))
                    model.feed_data(test_data, test=True)
                    #tasks.append(test_data['task'])
                    
                    model.test()

                    body_parms_pred = model.current_prediction()
                    body_parms_gt = model.current_gt()
                    #predicted_angle = body_parms_pred['pose_body']
                    predicted_position = body_parms_pred['position']
                    #predicted_body = body_parms_pred['body']

                    #gt_angle = body_parms_gt['pose_body']
                    gt_position = body_parms_gt['position']
                    #gt_body = body_parms_gt['body']


                    predicted_position = predicted_position#.cpu().numpy()
                    gt_position = gt_position#.cpu().numpy()

                    constant_train = constant.repeat(gt_position.shape[0],1,1).cuda()
                    if opt['datasets']['test']['use_rot']:
                        constant_train = constant_train + test_data['offset'][0][:,:,:3].cuda()
                    else:
                        constant_train = constant_train + test_data['offset'][0].cuda()
                    data_baseline = model.visible[0]*torch.sqrt(torch.sum(torch.square(gt_position-constant_train),axis=-1))
                    pos_error_baseline_ = data_baseline.sum()/(data_baseline!=0).sum()                    

                    data = model.visible[0]*torch.sqrt(torch.sum(torch.square(gt_position-predicted_position),axis=-1))
                    pos_error_ = data.sum()/(data!=0).sum()

                    gt_velocity = (gt_position[1:,...] - gt_position[:-1,...])*10
                    predicted_velocity = (predicted_position[1:,...] - predicted_position[:-1,...])*10

                    data_vel = model.visible[0]*torch.mean(torch.sqrt(torch.sum(torch.square(gt_velocity-predicted_velocity),axis=-1)))
                    vel_error_  = data_vel.sum()/(data_vel!=0).sum()

                    if save_animation: #index in [12, 52, 30, 36] and 
                        video_dir = os.path.join(opt['path']['images'], str(index))
                        wandb_3dplot(test_data['gt'][0].cpu(),
                                     predicted_position.cpu(),
                                     test_data['visible'][0],
                                     video_dir,pos_error_*100,
                                     vel_error_*100,
                                     test_data['cond'])
                        #save_videos(gt_position,predicted_position,model.visible[0],video_dir)
                    #test_data['gt'][0].cpu()gt_position.cpu()
                    if model.visible.max() !=0:
                        pos_error.append(pos_error_)
                        pos_error_baseline.append(pos_error_baseline_)
                        vel_error.append(vel_error_)
                        tasks.append(test_data['task_name'][0])

                    visible = model.visible.squeeze(0).unsqueeze(2).repeat(1,1,3)
                    visible[visible!=1]=torch.nan
                    gt_nan = visible*gt_position

                    t_ = np.array(test_data['t']).squeeze(1).tolist()
                    preds_ = dict(zip(t_,predicted_position.tolist()))
                    baseline_ = dict(zip(t_,constant_train.tolist()))
                    gt_ = dict(zip(t_,gt_nan.tolist()))
                    inference_dict[test_data['take_uid'][0]]={"take_name":test_data['take_name'][0],"body":preds_}
                    gt_dict[test_data['take_uid'][0]]={"take_name":test_data['take_name'][0],"body":gt_}
                    baseline_dict[test_data['take_uid'][0]]={"take_name":test_data['take_name'][0],"body":baseline_}
                pred_path = os.path.join(opt['path']['images'],dataset_opt['split']+'_pred.json')
                gt_path = os.path.join(opt['path']['images'],dataset_opt['split']+'_gt.json')
                baseline_path = os.path.join(opt['path']['images'],dataset_opt['split']+'_baseline.json')
                with open(pred_path, 'w') as fp:
                    json.dump(inference_dict, fp)
                with open(gt_path, 'w') as fp:
                    json.dump(gt_dict, fp)
                with open(baseline_path, 'w') as fp:
                    json.dump(baseline_dict, fp)

                for task_name in sorted(set(tasks)):
                    task_ids = [i for i, j in enumerate(tasks) if j == task_name]
                    if len(task_ids)>0:
                        pos_ = torch.stack(pos_error)[task_ids].cpu().numpy()
                        vel_ = torch.stack(vel_error)[task_ids].cpu().numpy()
                        pos_b = torch.stack(pos_error_baseline)[task_ids].cpu().numpy()
                        logger.info('<epoch:{:3d}, iter:{:8,d}, Task: {}, Samples: {}, MPJPE[cm]: {:<.5f}, baseline MPJPE[cm]: {:<.5f}, MPJVE [cm/s]: {:<.5f}\n'.format(epoch, current_step,task_name,len(task_ids), (pos_.mean())*100, (pos_b.mean())*100, (vel_.mean())*100))
                        if tb_writer is not None:
                            tb_writer.add_scalar('val_task_MPJPE_cm/' + task_name, pos_.mean()*100, current_step)
                        

                
                pos_error = sum(pos_error)/len(pos_error)
                pos_error_baseline = sum(pos_error_baseline)/len(pos_error_baseline)
                vel_error = sum(vel_error)/len(vel_error)
                #pos_error_hands = sum(pos_error_hands)/len(pos_error_hands)

                wandb.log({'MPJPE':pos_error*100,'MPJVE':vel_error*100,'test_step':test_step})
                # testing log
                logger.info('<epoch:{:3d}, iter:{:8,d}, Average positional error [cm]: {:<.5f}, Average velocity error [cm/s]: {:<.5f}, Positional error baseline [cm/s]: {:<.5f}\n'.format(epoch, current_step,pos_error*100, vel_error*100,pos_error_baseline*100))
                if tb_writer is not None:
                    tb_writer.add_scalar('val/MPJPE_cm', float(pos_error)*100, current_step)
                    tb_writer.add_scalar('val/MPJVE_cm_s', float(vel_error)*100, current_step)
                    tb_writer.add_scalar('val/baseline_MPJPE_cm', float(pos_error_baseline)*100, current_step)
                    tb_writer.flush()
                finish_test(pos_error.item())

        epoch += 1

    logger.info('Saving the final model.')
    model.save('latest')
    if best_step is not None:
        logger.info('Best positional error {:.5f} cm at iter {:,d}, saved as best_G.pth'.format(best_pos_error*100, best_step))
    if tb_writer is not None:
        tb_writer.close()
    logger.info('End of training.')


if __name__ == '__main__':
    main()
