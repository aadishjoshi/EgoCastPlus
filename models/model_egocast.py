from collections import OrderedDict
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from torch.optim import Adam
from PIL import Image
from models.select_model import define_G
from models.network import aria_output_enabled
from models.model_base import ModelBase
from models.loss import CharbonnierLoss

from utils.utils_regularizers import regularizer_orth, regularizer_clip
#from human_body_prior.tools.angle_continuous_repres import geodesic_loss_R
from IPython import embed
from utils.utils_transform import bgs
from utils import utils_transform
from models.video_transformer import SpaceTimeTransformer
from models.video_backbones import load_video_pretrained
#from utils import utils_visualize as vis
#from human_body_prior.tools.rotation_tools import aa2matrot,local2global_pose,matrot2aa

from tqdm import tqdm
from PIL import Image
import numpy as np 
import torchvision.transforms as T



class ModelEgoCast(ModelBase):
    """Train with pixel loss"""
    def __init__(self, opt):
        super(ModelEgoCast, self).__init__(opt)
        # ------------------------------------
        # define network
        # ------------------------------------
        self.opt_train = self.opt['train']    # training option
        self.netG = define_G(opt)
        self.netG = self.model_to_device(self.netG)
        if self.opt_train['E_decay'] > 0:
            self.netE = define_G(opt).to(self.device).eval()
        self.window_size = self.opt['netG']['window_size']
        # optional stage-1 extensions (models/network.py:EgoCast); all off = original model
        self.depth_model = bool(self.opt['netG']['depth_model'])
        self.uncertainty = bool(self.opt['netG']['uncertainty'])
        self.current_step = 0
        
        #self.video_transformer = SpaceTimeTransformer(num_frames=opt['datasets']['train']['window_size'])
        #self.bm = self.netG.module.body_model


    """
    # ----------------------------------------
    # Preparation before training with data
    # Save model during training
    # ----------------------------------------
    """

    # ----------------------------------------
    # initialize training
    # ----------------------------------------
    def init_train(self):
        self.load()                           # load model
        self.netG.train()                     # set training mode,for BN
        self.define_loss()                    # define loss
        self.define_optimizer()               # define optimizer
        self.load_optimizers()                # load optimizer
        self.define_scheduler()               # define scheduler
        self.log_dict = OrderedDict()         # log

    def init_test(self):
        self.load(test=True)                           # load model
        self.log_dict = OrderedDict()         # log
    # ----------------------------------------
    # load pre-trained G model
    # ----------------------------------------
    def load(self, test=False):
        if self.opt['netG']['video_model']:
            # backbone from opt['netG']['video_backbone']: EgoVLP SpaceTimeTransformer (default) or VideoMAE V2-S
            load_video_pretrained(self.netG, self.get_bare_model(self.netG), self.opt)
            
        load_path_G = self.opt['path']['pretrained_netG'] if test == False else self.opt['path']['pretrained']
        if load_path_G is not None:
            print('Loading model for G [{:s}] ...'.format(load_path_G))
            extended = self.opt['netG']['video_model'] or self.depth_model or self.uncertainty or (self.opt['netG']['fusion'] or 'concat') != 'concat'
            self.load_network(load_path_G, self.netG, strict= not extended, param_key='params')
        load_path_E = self.opt['path']['pretrained_netE']
        if self.opt_train['E_decay'] > 0:
            if load_path_E is not None:
                print('Loading model for E [{:s}] ...'.format(load_path_E))
                self.load_network(load_path_E, self.netE, strict=self.opt_train['E_param_strict'], param_key='params_ema')
            else:
                print('Copying model for E ...')
                self.update_E(0)
            self.netE.eval()
        



    # ----------------------------------------
    # load optimizer
    # ----------------------------------------
    def load_optimizers(self):
        load_path_optimizerG = self.opt['path']['pretrained_optimizerG']
        if load_path_optimizerG is not None and self.opt_train['G_optimizer_reuse']:
            print('Loading optimizerG [{:s}] ...'.format(load_path_optimizerG))
            self.load_optimizer(load_path_optimizerG, self.G_optimizer)

    # ----------------------------------------
    # save model / optimizer(optional)
    # ----------------------------------------
    def save(self, iter_label):
        self.save_network(self.save_dir, self.netG, 'G', iter_label)
        if self.opt_train['E_decay'] > 0:
            self.save_network(self.save_dir, self.netE, 'E', iter_label)
        if self.opt_train['G_optimizer_reuse']:
            self.save_optimizer(self.save_dir, self.G_optimizer, 'optimizerG', iter_label)

    # ----------------------------------------
    # define loss
    # ----------------------------------------
    def define_loss(self):
        G_lossfn_type = self.opt_train['G_lossfn_type']
        if G_lossfn_type == 'l1':
            self.G_lossfn = nn.L1Loss(reduction='none').to(self.device)
        elif G_lossfn_type == 'l2':
            self.G_lossfn = nn.MSELoss().to(self.device)
        elif G_lossfn_type == 'l2sum':
            self.G_lossfn = nn.MSELoss(reduction='sum').to(self.device)
        elif G_lossfn_type == 'charbonnier':
            self.G_lossfn = CharbonnierLoss(self.opt_train['G_charbonnier_eps']).to(self.device)
        elif G_lossfn_type == 'geodesic':
            self.G_lossfn = geodesic_loss_R(reduction='mean')
        else:
            raise NotImplementedError('Loss type [{:s}] is not found.'.format(G_lossfn_type))
        self.G_lossfn_weight = self.opt_train['G_lossfn_weight']
        self.G_lossaria = nn.L1Loss().to(self.device)

    # ----------------------------------------
    # define optimizer
    # ----------------------------------------
    def define_optimizer(self):
        G_optim_params = []
        for k, v in self.netG.named_parameters():
            if v.requires_grad:
                G_optim_params.append(v)
            else:
                print('Params [{:s}] will not optimize.'.format(k))
        self.G_optimizer = Adam(G_optim_params, lr=self.opt_train['G_optimizer_lr'], weight_decay=0)



    # ----------------------------------------
    # define scheduler, "MultiStepLR" or "ReduceLROnPlateau"
    # ----------------------------------------
    def define_scheduler(self):
        G_scheduler_type = self.opt_train['G_scheduler_type'] or 'MultiStepLR'
        if G_scheduler_type == 'MultiStepLR':
            self.schedulers.append(lr_scheduler.MultiStepLR(self.G_optimizer,
                                                            self.opt_train['G_scheduler_milestones'],
                                                            self.opt_train['G_scheduler_gamma']
                                                            ))
        elif G_scheduler_type == 'ReduceLROnPlateau':
            # patience counts checks (tests or print windows), not iterations
            patience = self.opt_train['G_scheduler_patience']
            min_lr = self.opt_train['G_scheduler_min_lr']
            self.schedulers.append(lr_scheduler.ReduceLROnPlateau(self.G_optimizer,
                                                                  mode='min',
                                                                  factor=self.opt_train['G_scheduler_gamma'],
                                                                  patience=patience if patience is not None else 5,
                                                                  min_lr=min_lr if min_lr is not None else 1e-7
                                                                  ))
        else:
            raise NotImplementedError('Scheduler type [{:s}] is not found.'.format(G_scheduler_type))

    """
    # ----------------------------------------
    # Optimization during training with data
    # Testing/evaluation
    # ----------------------------------------
    """

    # ----------------------------------------
    # feed L/H data
    # ----------------------------------------
    def feed_data(self, data, need_H=True, test=False):



        #self.opt['netG']['video_model']:
        self.L = data['cond'].to(self.device)
        self.gt = data['gt'].to(self.device)
        self.offset = data['offset'].to(self.device)
        if self.opt['netG']['video_model']:
            self.image = data['image'].to(self.device)
        self.depth = data['depth'].to(self.device) if self.depth_model else None
        self.visible = data['visible'].to(self.device)
    # ----------------------------------------
    # feed L to netG
    # ----------------------------------------
    def netG_forward(self):
        if self.opt['netG']['video_model']:
            self.E_global_orientation = self.netG(self.L,self.image,depth=self.depth)
            #self.E_global_orientation = self.netG(self.image)
        else:
            self.E_global_orientation = self.netG(self.L,depth=self.depth)

    def split_stage1(self, out):
        """netG output -> (pose output: 51 skeleton [+ 7 aria], per-joint log b or None)"""
        if self.uncertainty:
            return out[:, :-17], out[:, -17:]
        return out, None

    def laplace_nll(self, pred, gt, log_b, visible):
        """Laplace NLL with one scale b per joint shared by x, y, z (up to a constant):
        |pred - gt|_1 / b + 3 log b, averaged over the annotated joints. Its minimum over b is at
        b = mean absolute coordinate error, so b is in meters.
        During train.uncertainty_warmup iterations the pose is trained with L1 and only b with the NLL."""
        err = torch.abs(pred - gt).sum(-1)                                     # B x 17
        warmup = self.opt_train['uncertainty_warmup'] or 0
        if self.netG.training and self.current_step <= warmup:
            err = err.detach()
        nll = err*torch.exp(-log_b) + 3*log_b
        return (visible*nll).sum()/visible.sum().clamp(min=1)


    # ----------------------------------------
    # update parameters and get loss
    # ----------------------------------------
    def optimize_parameters(self, current_step):
        self.current_step = current_step
        self.G_optimizer.zero_grad()
        # train.amp = "bf16": forward pass in bfloat16 autocast (no GradScaler needed); the loss stays in fp32
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.opt_train['amp'] == 'bf16'):
            self.netG_forward()
        self.E_global_orientation = self.E_global_orientation.float()
        loss = self.compute_loss()
        loss.backward()


        # ------------------------------------
        # clip_grad
        # ------------------------------------
        # `clip_grad_norm` helps prevent the exploding gradient problem.
        G_optimizer_clipgrad = self.opt_train['G_optimizer_clipgrad'] if self.opt_train['G_optimizer_clipgrad'] else 0
        if G_optimizer_clipgrad > 0:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=self.opt_train['G_optimizer_clipgrad'], norm_type=2)

        self.G_optimizer.step()

        # ------------------------------------
        # regularizer
        # ------------------------------------
        G_regularizer_orthstep = self.opt_train['G_regularizer_orthstep'] if self.opt_train['G_regularizer_orthstep'] else 0
        if G_regularizer_orthstep > 0 and current_step % G_regularizer_orthstep == 0 and current_step % self.opt['train']['checkpoint_save'] != 0:
            self.netG.apply(regularizer_orth)
        G_regularizer_clipstep = self.opt_train['G_regularizer_clipstep'] if self.opt_train['G_regularizer_clipstep'] else 0
        if G_regularizer_clipstep > 0 and current_step % G_regularizer_clipstep == 0 and current_step % self.opt['train']['checkpoint_save'] != 0:
            self.netG.apply(regularizer_clip)

        self.log_dict['total_loss'] = loss.item()

        if self.opt_train['E_decay'] > 0:
            self.update_E(self.opt_train['E_decay'])

    # ----------------------------------------
    # loss of the current batch, fills log_dict with its terms
    # ----------------------------------------
    def compute_loss(self):
        out, log_b = self.split_stage1(self.E_global_orientation)
        self.E_skel = out[:,:51].reshape(self.gt.shape[0],17,3)
        global_orientation_loss = (self.visible[:,-1]*self.G_lossfn(self.E_skel, self.gt[:,-1]).mean(axis=2))
        #the avg error over joints that actually have annotation. 
        #without it missing joints would make loss smaller than it really is
        global_orientation_loss = global_orientation_loss.sum()/(global_orientation_loss!=0).sum() 
        pose_loss = global_orientation_loss
        if self.uncertainty:
            nll_loss = self.laplace_nll(self.E_skel, self.gt[:,-1], log_b, self.visible[:,-1])
            warmup = self.opt_train['uncertainty_warmup'] or 0
            # warmup: L1 trains the pose, the NLL (detached pose) only the scale
            pose_loss = nll_loss + global_orientation_loss if self.current_step <= warmup else nll_loss
            self.log_dict['nll_loss'] = nll_loss.item()
            self.log_dict['mean_b_cm'] = (100*torch.exp(log_b)).mean().item()
        if not aria_output_enabled(self.opt):
            loss =  pose_loss 
        else:
            self.aria_pos = out[:,51:54]
            self.aria_rot = out[:,54:]
            aria_pos_loss = self.G_lossaria(self.aria_pos,self.L[:,-1,:3])
            aria_rot_loss = self.G_lossaria(self.aria_rot,self.L[:,-1,3:])
            loss =  10*pose_loss+aria_pos_loss+aria_rot_loss

        self.log_dict['global_orientation_loss'] = global_orientation_loss.item()
        if aria_output_enabled(self.opt):
            self.log_dict['aria_pos_loss'] = aria_pos_loss.item()
            self.log_dict['aria_rot_loss'] = aria_rot_loss.item()
        return loss

    # ----------------------------------------
    # test / inference
    # ----------------------------------------
    def test(self):
            
            self.netG.eval()

            self.L = self.L.squeeze()
            self.L = self.L.reshape(self.L.shape[0],-1)
            self.gt = self.gt.squeeze()
            self.offset = self.offset.squeeze()
            

            window_size = self.opt['datasets']['test']['window_size']
            self.forecast_sec = self.opt['datasets']['test']['forecast_sec']
            use_aria = self.opt['datasets']['test']['use_aria']
            use_rot= self.opt['datasets']['test']['use_rot']

            input_singleframe = False
            # the video model needs the image window matching each pose window
            video_model = self.opt['netG']['video_model']
            images = self.image.squeeze(0) if video_model else None
            depths = self.depth.squeeze(0) if self.depth_model else None
            # image / depth models: one window per forward pass
            per_window = video_model or self.depth_model

            def run_netG(start, end):
                image = images[start:end].unsqueeze(0) if video_model else None
                depth = depths[start:end].unsqueeze(0) if self.depth_model else None
                return self.netG(self.L[start:end].unsqueeze(0), image, depth=depth)

            with torch.no_grad():

                if self.L.shape[0] < window_size:


                    if input_singleframe:
                        input_list = []
                        for frame_idx in range(0,self.L.shape[0]):
                            input_list.append(self.L[[frame_idx]].unsqueeze(0))
                        input_tensor = torch.cat(input_list, dim = 0)

                        E_global_orientation_tensor, E_joint_rotation_tensor = self.netG(input_tensor)
                    else:
                        E_global_orientation_list = []                     

                        for frame_idx in range(0,self.L.shape[0]):
                            E_global_orientation = run_netG(0, frame_idx+1)
                            E_global_orientation_list.append(E_global_orientation)    
                        E_global_orientation_tensor = torch.cat(E_global_orientation_list, dim=0)

                else:  


                    input_list_1 = []
                    input_list_2 = []
                    if input_singleframe:
                        for frame_idx in range(0,window_size):
                            input_list_1.append(self.L[[frame_idx]].unsqueeze(0))
                        input_tensor_1 = torch.cat(input_list_1, dim = 0)
                        E_global_orientation_1, E_joint_rotation_1 = self.netG(input_tensor_1)
                    else:
                        E_global_orientation_list_1 = []        
                        for frame_idx in range(0,window_size):
                            E_global_orientation = run_netG(0, frame_idx+1)
                            E_global_orientation_list_1.append(E_global_orientation)
                        E_global_orientation_1 = torch.cat(E_global_orientation_list_1, dim=0)

                    if per_window:
                        # one window at a time: batching every image window of a take would not fit in memory
                        for frame_idx in range(window_size,self.L.shape[0]):
                            input_list_2.append(run_netG(frame_idx-window_size, frame_idx+1))
                        E_global_orientation_2 = torch.cat(input_list_2, dim=0)
                    else:
                        for frame_idx in range(window_size,self.L.shape[0]):
                            input_list_2.append(self.L[frame_idx-window_size:frame_idx+1,...].unsqueeze(0))
                        input_tensor_2 = torch.cat(input_list_2, dim = 0)
                        E_global_orientation_2 = self.netG(input_tensor_2)
 
                    E_global_orientation_tensor = torch.cat([E_global_orientation_1,E_global_orientation_2], dim=0)
            self.E_global_orientation = E_global_orientation_tensor
            self.E, self.predicted_log_b = self.split_stage1(E_global_orientation_tensor.to(self.device))
            if use_rot:
                self.E = self.E[:,:51]
            self.predicted_position = self.E.reshape(-1,17,3)
            self.gt_position = self.gt 
            self.predicted_position = self.predicted_position 

            self.netG.train()

    # ----------------------------------------
    # get log_dict
    # ----------------------------------------
    def current_log(self):
        return self.log_dict

    # ----------------------------------------
    # get L, E, H batch images
    # ----------------------------------------
    def current_prediction(self,):
        body_parms = OrderedDict()
        body_parms['position'] = self.predicted_position
        # per-joint Laplace log-scale (frames x 17), only with netG.uncertainty
        if getattr(self, 'predicted_log_b', None) is not None:
            body_parms['log_b'] = self.predicted_log_b
        return body_parms

    def current_gt(self, ):
        body_parms = OrderedDict()
        body_parms['position'] = self.gt_position
        return body_parms


    """
    # ----------------------------------------
    # Information of netG
    # ----------------------------------------
    """

    # ----------------------------------------
    # print network
    # ----------------------------------------
    def print_network(self):
        msg = self.describe_network(self.netG)
        print(msg)

    # ----------------------------------------
    # print params
    # ----------------------------------------
    def print_params(self):
        msg = self.describe_params(self.netG)
        print(msg)

    # ----------------------------------------
    # network information
    # ----------------------------------------
    def info_network(self):
        msg = self.describe_network(self.netG)
        return msg

    # ----------------------------------------
    # params information
    # ----------------------------------------
    def info_params(self):
        msg = self.describe_params(self.netG)
        return msg
    



class ModelEgoCastForecast(ModelEgoCast):
    """Forecasting (stage 2): predicts the next future_frames skeletons + aria poses
    from a past window of stage-1 skeletons + aria poses (data/dataset_egoexo.py:Dataset_EgoExo_forecast).

    With datasets.*.stage1_uncertainty the per-joint stage-1 log b (B x window x 17, data['conf']) is
    appended to every input frame: netG.input_dim = 51 + aria (7 with use_rot, else 3) + 17.
    self.L stays skeleton + aria, so the metrics and the 'hold last pose' baseline are unchanged."""

    def __init__(self, opt):
        super(ModelEgoCastForecast, self).__init__(opt)
        self.stage1_uncertainty = bool(opt['datasets']['train'].get('stage1_uncertainty'))
        if opt['netG']['net_type'] == 'EgoCast_future':
            expected = 51 + (7 if opt['datasets']['train']['use_rot'] else 3) + (17 if self.stage1_uncertainty else 0)
            if opt['netG']['input_dim'] != expected:
                raise ValueError('netG.input_dim is {} but the forecasting input has {} values per frame '
                                 '(51 skeleton + aria pose{})'.format(opt['netG']['input_dim'], expected,
                                 ' + 17 stage-1 log b' if self.stage1_uncertainty else ''))

    def net_input(self):
        """Past window fed to the deterministic forecaster: skeleton + aria [+ stage-1 log b]."""
        return torch.cat([self.L, self.conf], dim=-1) if self.conf is not None else self.L

    def feed_data(self, data, need_H=True, test=False):
        self.L = data['cond'].to(self.device)           # B x window x (51 + aria)
        self.gt = data['gt'].to(self.device)            # B x future x 17 x 3
        self.visible = data['visible'].to(self.device)  # B x future x 17
        self.aria = data['aria'].to(self.device)        # B x future x aria
        # padding masks (1 = real frame) and past frame times relative to the anchor [s]
        self.past_mask = data['past_mask'].to(self.device) if 'past_mask' in data else None      # B x window
        self.dt = data['dt'].to(self.device) if 'dt' in data else None                          # B x window
        self.future_mask = (data['future_mask'].to(self.device) if 'future_mask' in data
                            else torch.ones(self.gt.shape[:2], device=self.device))             # B x future
        self.full = data['full'] if 'full' in data else torch.ones(self.gt.shape[0], dtype=torch.bool)
        self.conf = data['conf'].to(self.device) if self.stage1_uncertainty else None  # B x window x 17

    def netG_forward(self):
        self.E_global_orientation = self.netG(self.net_input(), past_mask=self.past_mask, dt=self.dt)

    def aria_loss(self, pred, gt):
        # L1 averaged over the real future frames (equals nn.L1Loss() without padding)
        frame_loss = torch.abs(pred - gt).mean(axis=-1)
        return (self.future_mask*frame_loss).sum()/self.future_mask.sum().clamp(min=1)

    def split_output(self):
        out = self.E_global_orientation.reshape(self.gt.shape[0], self.gt.shape[1], -1)
        return out[..., :51].reshape(self.gt.shape), out[..., 51:]

    def skeleton_loss(self, skel, gt):
        # average over the annotated joints of every future frame
        joint_loss = self.visible*self.G_lossfn(skel, gt).mean(axis=-1)
        return joint_loss.sum()/self.visible.sum().clamp(min=1)

    def compute_loss(self):
        skel, aria = self.split_output()
        global_orientation_loss = self.skeleton_loss(skel, self.gt)
        aria_pos_loss = self.aria_loss(aria[..., :3], self.aria[..., :3])
        self.log_dict['global_orientation_loss'] = global_orientation_loss.item()
        self.log_dict['aria_pos_loss'] = aria_pos_loss.item()
        if self.opt['datasets']['train']['norm']:
            # skeletons relative to the (predicted / ground truth) camera position: favours good poses,
            # while the global term favours good trajectories
            norm_orientation_loss = self.skeleton_loss(skel - aria[..., None, :3], self.gt - self.aria[..., None, :3])
            self.log_dict['norm_orientation_loss'] = norm_orientation_loss.item()
            loss = 10*global_orientation_loss + 10*norm_orientation_loss + aria_pos_loss
        else:
            loss = 10*global_orientation_loss + 10*aria_pos_loss
        if self.aria.shape[-1] > 3:
            aria_rot_loss = self.aria_loss(aria[..., 3:], self.aria[..., 3:])
            loss = loss + aria_rot_loss
            self.log_dict['aria_rot_loss'] = aria_rot_loss.item()
        return loss

    def test(self):
        self.netG.eval()
        with torch.no_grad():
            self.netG_forward()
        self.predicted_position, self.predicted_aria = self.split_output()
        self.gt_position = self.gt
        self.netG.train()


class ModelEgoCastDiffusion(ModelEgoCastForecast):
    """Forecasting (stage 2) as diffusion inpainting (models/network_diffusion.py).

    The past window (stage-1 skeletons + aria poses) and the future (targets) form one sequence; the past
    is observed, the future is denoised from Gaussian noise. Positions are expressed relative to the
    anchor (last observed) camera position and divided by netG.data_scale.

    Train: random diffusion step, the denoiser predicts the clean sequence x_0; the loss on the future
    frames is the deterministic forecaster's loss (ModelEgoCastForecast.compute_loss) on that x_0.
    Test:  netG.num_samples forecasts per window with DDIM (netG.sampling_steps steps, netG.ddim_eta);
    predicted_samples holds all of them (B x K x future x 17 x 3, used for best-of-K MPJPE) and
    predicted_position their mean (or the first sample with netG.eval_point = 'sample').

    netG options: diffusion_steps (1000), sampling_steps (50), ddim_eta (0), num_samples (5),
                  data_scale (1.0), eval_point ('mean' | 'sample'), sample_seed (0)
    """

    def __init__(self, opt):
        super(ModelEgoCastDiffusion, self).__init__(opt)
        opt_net = self.opt['netG']
        self.T = opt_net['diffusion_steps'] or 1000
        self.sampling_steps = min(opt_net['sampling_steps'] or 50, self.T)
        self.ddim_eta = opt_net['ddim_eta'] or 0.0
        self.num_samples = opt_net['num_samples'] or 5
        self.data_scale = opt_net['data_scale'] or 1.0
        self.eval_point = opt_net['eval_point'] or 'mean'
        self.sample_seed = opt_net['sample_seed'] or 0
        assert self.eval_point in ('mean', 'sample'), self.eval_point
        from models.network_diffusion import cosine_beta_schedule
        betas = cosine_beta_schedule(self.T)
        self.alphas_cumprod = torch.cumprod(1 - betas, dim=0).to(self.device)
        self.generator = None

    # ----------------------------------------
    # sequence <-> normalized diffusion space
    # ----------------------------------------
    def build_sequence(self):
        """B x (window + future) x (51 + aria): past input frames, then future targets (padding included)."""
        B, F = self.gt.shape[:2]
        future = torch.cat([self.gt.reshape(B, F, -1), self.aria], dim=-1)
        return torch.cat([self.L, future], dim=1)

    def normalize(self, seq):
        self.origin = self.L[:, -1, 51:54]                      # anchor camera position, B x 3
        return self._shift(seq, -1) / self._scale(seq)

    def denormalize(self, seq):
        return self._shift(seq * self._scale(seq), 1)

    def _scale(self, seq):
        # positions (joints + camera position) are scaled, rotations are not
        scale = torch.ones(seq.shape[-1], device=seq.device, dtype=seq.dtype)
        scale[:54] = self.data_scale
        return scale

    def _shift(self, seq, sign):
        B, S, D = seq.shape
        offset = seq.new_zeros(B, D)
        offset[:, :54] = self.origin.repeat(1, 18)
        return seq + sign * offset[:, None]

    def diffusion_cond(self):
        """Per-frame conditioning of the denoiser: stage-1 log b on the past frames, zero on the future
        (B x (window + future) x 17), or None without stage1_uncertainty."""
        if self.conf is None:
            return None
        B, F = self.gt.shape[:2]
        return torch.cat([self.conf, self.conf.new_zeros(B, F, self.conf.shape[-1])], dim=1)

    def observed_mask(self, B):
        W, F = self.L.shape[1], self.gt.shape[1]
        observed = torch.zeros(B, W + F, device=self.device)
        observed[:, :W] = 1
        return observed

    def bare(self, net):
        return self.get_bare_model(net)

    # ----------------------------------------
    # training
    # ----------------------------------------
    def netG_forward(self):
        x0 = self.normalize(self.build_sequence())
        B = x0.shape[0]
        observed = self.observed_mask(B)
        t = torch.randint(0, self.T, (B,), device=self.device)
        a = self.alphas_cumprod[t][:, None, None]
        x_t = a.sqrt() * x0 + (1 - a).sqrt() * torch.randn_like(x0)
        x_in = torch.where(observed[..., None].bool(), x0, x_t)
        pred_x0 = self.netG(x_in, t, observed, self.past_mask, cond=self.diffusion_cond())
        W = self.L.shape[1]
        self.E_global_orientation = self.denormalize(pred_x0)[:, W:].reshape(B, -1)

    # ----------------------------------------
    # sampling
    # ----------------------------------------
    def reset_sampler(self):
        """Same noise for every evaluation, so evaluations of different checkpoints are comparable."""
        self.generator = torch.Generator(device=self.device).manual_seed(self.sample_seed)

    @torch.no_grad()
    def sample(self, net, K):
        """K DDIM samples per window: B x K x future x D in data space."""
        x0_obs = self.normalize(self.build_sequence())
        B, S, D = x0_obs.shape
        W = self.L.shape[1]
        # repeat every window K times (window-major) and its normalization origin with it
        x0_obs = x0_obs.repeat_interleave(K, dim=0)
        past_mask = self.past_mask.repeat_interleave(K, dim=0) if self.past_mask is not None else None
        cond = self.diffusion_cond()
        cond = cond.repeat_interleave(K, dim=0) if cond is not None else None
        observed = self.observed_mask(B * K)
        obs = observed[..., None].bool()
        if self.generator is None:
            self.reset_sampler()
        x = torch.randn(x0_obs.shape, device=self.device, generator=self.generator)

        steps = torch.linspace(self.T - 1, 0, self.sampling_steps, device=self.device).round().long()
        for i, t in enumerate(steps):
            x_in = torch.where(obs, x0_obs, x)
            pred_x0 = net(x_in, t.expand(B * K), observed, past_mask, cond=cond)
            if i == len(steps) - 1:
                x = pred_x0
                break
            a_t = self.alphas_cumprod[t]
            a_prev = self.alphas_cumprod[steps[i + 1]]
            eps = (x - a_t.sqrt() * pred_x0) / (1 - a_t).sqrt()
            sigma = self.ddim_eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).sqrt()
            x = a_prev.sqrt() * pred_x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if self.ddim_eta > 0:
                x = x + sigma * torch.randn(x.shape, device=self.device, generator=self.generator)

        x = torch.where(obs, x0_obs, x)[:, W:]
        # denormalize with the origin of each repeated window
        origin = self.origin
        self.origin = origin.repeat_interleave(K, dim=0)
        x = self.denormalize(x)
        self.origin = origin
        return x.reshape(B, K, S - W, D)

    def test(self):
        net = self.netE if self.opt_train['E_decay'] > 0 else self.netG
        net.eval()
        samples = self.sample(net, self.num_samples)                  # B x K x future x D
        B, K, F, _ = samples.shape
        self.predicted_samples = samples[..., :51].reshape(B, K, F, 17, 3)
        self.predicted_aria_samples = samples[..., 51:]
        point = samples.mean(dim=1) if self.eval_point == 'mean' else samples[:, 0]
        self.E_global_orientation = point.reshape(B, -1)
        self.predicted_position, self.predicted_aria = self.split_output()
        self.gt_position = self.gt
        if net is self.netG:
            net.train()


class ModelEgoCastEval(ModelBase):
    """Train with pixel loss"""
    def __init__(self, opt):
        super(ModelEgoCastEval, self).__init__(opt)
        # ------------------------------------
        # define network
        # ------------------------------------
        self.opt_train = self.opt['train']    # training option
        self.netG = define_G(opt)
        self.netG = self.model_to_device(self.netG)
        if self.opt_train['E_decay'] > 0:
            self.netE = define_G(opt).to(self.device).eval()
        self.window_size = self.opt['netG']['window_size']
        
        #self.video_transformer = SpaceTimeTransformer(num_frames=opt['datasets']['train']['window_size'])
        #self.bm = self.netG.module.body_model


    """
    # ----------------------------------------
    # Preparation before training with data
    # Save model during training
    # ----------------------------------------
    """

    # ----------------------------------------
    # initialize training
    # ----------------------------------------
    def init_train(self):
        self.load()                           # load model
        self.netG.train()                     # set training mode,for BN
        self.define_loss()                    # define loss
        self.define_optimizer()               # define optimizer
        self.load_optimizers()                # load optimizer
        self.define_scheduler()               # define scheduler
        self.log_dict = OrderedDict()         # log

    def init_test(self):
        self.load(test=True)                           # load model
        self.log_dict = OrderedDict()         # log
    # ----------------------------------------
    # load pre-trained G model
    # ----------------------------------------
    def load(self, test=False):
        if self.opt['netG']['video_model']:
            # backbone from opt['netG']['video_backbone']: EgoVLP SpaceTimeTransformer (default) or VideoMAE V2-S
            load_video_pretrained(self.netG, self.get_bare_model(self.netG), self.opt)
            
        load_path_G = self.opt['path']['pretrained_netG'] if test == False else self.opt['path']['pretrained']
        if load_path_G is not None:
            print('Loading model for G [{:s}] ...'.format(load_path_G))
            self.load_network(load_path_G, self.netG, strict= not self.opt['netG']['video_model'], param_key='params')
        load_path_E = self.opt['path']['pretrained_netE']
        if self.opt_train['E_decay'] > 0:
            if load_path_E is not None:
                print('Loading model for E [{:s}] ...'.format(load_path_E))
                self.load_network(load_path_E, self.netE, strict=self.opt_train['E_param_strict'], param_key='params_ema')
            else:
                print('Copying model for E ...')
                self.update_E(0)
            self.netE.eval()
        



    # ----------------------------------------
    # load optimizer
    # ----------------------------------------
    def load_optimizers(self):
        load_path_optimizerG = self.opt['path']['pretrained_optimizerG']
        if load_path_optimizerG is not None and self.opt_train['G_optimizer_reuse']:
            print('Loading optimizerG [{:s}] ...'.format(load_path_optimizerG))
            self.load_optimizer(load_path_optimizerG, self.G_optimizer)

    # ----------------------------------------
    # save model / optimizer(optional)
    # ----------------------------------------
    def save(self, iter_label):
        self.save_network(self.save_dir, self.netG, 'G', iter_label)
        if self.opt_train['E_decay'] > 0:
            self.save_network(self.save_dir, self.netE, 'E', iter_label)
        if self.opt_train['G_optimizer_reuse']:
            self.save_optimizer(self.save_dir, self.G_optimizer, 'optimizerG', iter_label)

    # ----------------------------------------
    # define loss
    # ----------------------------------------
    def define_loss(self):
        G_lossfn_type = self.opt_train['G_lossfn_type']
        if G_lossfn_type == 'l1':
            self.G_lossfn = nn.L1Loss(reduction='none').to(self.device)
        elif G_lossfn_type == 'l2':
            self.G_lossfn = nn.MSELoss().to(self.device)
        elif G_lossfn_type == 'l2sum':
            self.G_lossfn = nn.MSELoss(reduction='sum').to(self.device)
        elif G_lossfn_type == 'charbonnier':
            self.G_lossfn = CharbonnierLoss(self.opt_train['G_charbonnier_eps']).to(self.device)
        elif G_lossfn_type == 'geodesic':
            self.G_lossfn = geodesic_loss_R(reduction='mean')
        else:
            raise NotImplementedError('Loss type [{:s}] is not found.'.format(G_lossfn_type))
        self.G_lossfn_weight = self.opt_train['G_lossfn_weight']

    # ----------------------------------------
    # define optimizer
    # ----------------------------------------
    def define_optimizer(self):
        G_optim_params = []
        for k, v in self.netG.named_parameters():
            if v.requires_grad:
                G_optim_params.append(v)
            else:
                print('Params [{:s}] will not optimize.'.format(k))
        self.G_optimizer = Adam(G_optim_params, lr=self.opt_train['G_optimizer_lr'], weight_decay=0)



    # ----------------------------------------
    # define scheduler, only "MultiStepLR"
    # ----------------------------------------
    def define_scheduler(self):
        self.schedulers.append(lr_scheduler.MultiStepLR(self.G_optimizer,
                                                        self.opt_train['G_scheduler_milestones'],
                                                        self.opt_train['G_scheduler_gamma']
                                                        ))

    """
    # ----------------------------------------
    # Optimization during training with data
    # Testing/evaluation
    # ----------------------------------------
    """

    # ----------------------------------------
    # feed L/H data
    # ----------------------------------------
    def feed_data(self, data, need_H=True, test=False):



        #self.opt['netG']['video_model']:
        self.L = data['cond'].to(self.device)
        self.gt = data['gt'].to(self.device)
        self.offset = data['offset'].to(self.device)
        if self.opt['netG']['video_model']:
            self.image = data['image']
        self.visible = data['visible'].to(self.device)
        
    # ----------------------------------------
    # feed L to netG
    # ----------------------------------------
    def netG_forward(self):
        if self.opt['netG']['video_model']:
            self.E_global_orientation = self.netG(self.L,self.image)
            #self.E_global_orientation = self.netG(self.image)
        else:
            self.E_global_orientation = self.netG(self.L)


    # ----------------------------------------
    # update parameters and get loss
    # ----------------------------------------
    def optimize_parameters(self, current_step):
        
        self.G_optimizer.zero_grad()
        self.netG_forward()
        global_orientation_loss = (self.visible[:,-1]*self.G_lossfn(self.E_global_orientation.reshape(24,17,3), self.gt[:,-1]).mean(axis=2))#self.G_lossfn(self.E_global_orientation, self.gt[:,-1].reshape(self.gt.shape[0],-1))
        global_orientation_loss = global_orientation_loss.sum()/(global_orientation_loss!=0).sum()
        #joint_rotation_loss = self.G_lossfn(self.E_joint_rotation, self.H_joint_rotation)
        #joint_position_loss = self.G_lossfn(self.E_joint_position, self.H_joint_position) 
        loss =  global_orientation_loss #0.02*global_orientation_loss #+ joint_rotation_loss + joint_position_loss
        loss.backward()


        # ------------------------------------
        # clip_grad
        # ------------------------------------
        # `clip_grad_norm` helps prevent the exploding gradient problem.
        G_optimizer_clipgrad = self.opt_train['G_optimizer_clipgrad'] if self.opt_train['G_optimizer_clipgrad'] else 0
        if G_optimizer_clipgrad > 0:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=self.opt_train['G_optimizer_clipgrad'], norm_type=2)

        self.G_optimizer.step()

        # ------------------------------------
        # regularizer
        # ------------------------------------
        G_regularizer_orthstep = self.opt_train['G_regularizer_orthstep'] if self.opt_train['G_regularizer_orthstep'] else 0
        if G_regularizer_orthstep > 0 and current_step % G_regularizer_orthstep == 0 and current_step % self.opt['train']['checkpoint_save'] != 0:
            self.netG.apply(regularizer_orth)
        G_regularizer_clipstep = self.opt_train['G_regularizer_clipstep'] if self.opt_train['G_regularizer_clipstep'] else 0
        if G_regularizer_clipstep > 0 and current_step % G_regularizer_clipstep == 0 and current_step % self.opt['train']['checkpoint_save'] != 0:
            self.netG.apply(regularizer_clip)

        self.log_dict['total_loss'] = loss.item()
        self.log_dict['global_orientation_loss'] = global_orientation_loss.item()
        #self.log_dict['joint_rotation_loss'] = joint_rotation_loss.item()
        #self.log_dict['joint_position_loss'] = joint_position_loss.item()


        if self.opt_train['E_decay'] > 0:
            self.update_E(self.opt_train['E_decay'])

    def feed_cola(self, cola, frame_idx, image_transforms, window_size):
        image = Image.open(self.image[0][frame_idx])
        if image_transforms is not None:
            image =  image_transforms(image)
        if len(cola)<window_size+1: 
            cola.append(image)
        else:
            cola.pop(0)
            cola.append(image)
        return torch.stack(cola, dim=0)

    def feed_cola_preload(self, frame_idx, image_transforms):
        cola = []
        image_ = self.image_preload[0][frame_idx]
        image_ =  np.load(image_)
        for image in image_:
            if image_transforms is not None:
                image =  image_transforms(image)
            cola.append(image)
        return torch.stack(cola, dim=0)
    # ----------------------------------------
    # test / inference
    # ----------------------------------------
    def test(self,image_transforms = None):
            cola = []
            self.netG.eval()
            
            self.L = self.L.squeeze()
            self.L = self.L.reshape(self.L.shape[0],-1)
            self.gt = self.gt.squeeze()
            #self.gt = self.gt.reshape(self.gt.shape[0],-1)
            self.offset = self.offset.squeeze()
            #self.offset = self.offset.reshape(self.offset.shape[0],-1)

            window_size = self.opt['datasets']['test']['window_size']
            self.forecast_sec = self.opt['datasets']['test']['forecast_sec']
            use_aria = self.opt['datasets']['test']['use_aria']
            use_rot= self.opt['datasets']['test']['use_rot']
            input_singleframe = False
            with torch.no_grad():

                if self.L.shape[0] < window_size:


                    if input_singleframe:
                        input_list = []
                        for frame_idx in range(0,self.L.shape[0]):
                            input_list.append(self.L[[frame_idx]].unsqueeze(0))
                        input_tensor = torch.cat(input_list, dim = 0)

                        E_global_orientation_tensor, E_joint_rotation_tensor = self.netG(input_tensor)
                    else:
                        E_global_orientation_list = []                     

                        for frame_idx in range(0,self.L.shape[0]):
                        
                                E_global_orientation = self.netG(self.L[0:frame_idx+1].unsqueeze(0))
                                E_global_orientation_list.append(E_global_orientation)    
                          
                        E_global_orientation_tensor = torch.cat(E_global_orientation_list, dim=0)

                else:  
                    input_list_1 = []
                    input_list_2 = []
                    if input_singleframe:
                        for frame_idx in range(0,window_size):
                            input_list_1.append(self.L[[frame_idx]].unsqueeze(0))
                        input_tensor_1 = torch.cat(input_list_1, dim = 0)
                        E_global_orientation_1, E_joint_rotation_1 = self.netG(input_tensor_1)
                    else:
                        E_global_orientation_list_1 = []          
                        for frame_idx in range(0,window_size):
                            images_input = self.feed_cola(cola, frame_idx, image_transforms, window_size)
                            E_global_orientation = self.netG(self.L[0:frame_idx+1].unsqueeze(0), images_input.unsqueeze(0), do_fk=False)
                            #E_global_orientation = self.netG(images_input.unsqueeze(0), do_fk=False)
                            E_global_orientation_list_1.append(E_global_orientation)
                        E_global_orientation_1 = torch.cat(E_global_orientation_list_1, dim=0)
                    E_global_orientation_list_2 = []
                    for frame_idx in range(window_size,self.L.shape[0]):
                        images_input = self.feed_cola(cola, frame_idx, image_transforms, window_size)
                        E_global_orientation = self.netG(self.L[frame_idx-window_size+1:frame_idx+1,...].unsqueeze(0), images_input.unsqueeze(0), do_fk=False)
                        #E_global_orientation = self.netG(images_input.unsqueeze(0), do_fk=False)
                        E_global_orientation_list_2.append(E_global_orientation)
                    E_global_orientation_2 = torch.cat(E_global_orientation_list_2, dim=0)
                    E_global_orientation_tensor = torch.cat([E_global_orientation_1,E_global_orientation_2], dim=0)
            self.E_global_orientation = E_global_orientation_tensor
            self.E = E_global_orientation_tensor.to(self.device)

            if use_rot:
                self.E = self.E[:,:51]
                
            self.predicted_position = self.E.reshape(-1,17,3)
            self.gt_position = self.gt 
            self.predicted_position = self.predicted_position 

            self.netG.train()

    # ----------------------------------------
    # get log_dict
    # ----------------------------------------
    def current_log(self):
        return self.log_dict

    # ----------------------------------------
    # get L, E, H batch images
    # ----------------------------------------
    def current_prediction(self,):
        body_parms = OrderedDict()
        body_parms['position'] = self.predicted_position
        return body_parms

    def current_gt(self, ):
        body_parms = OrderedDict()
        body_parms['position'] = self.gt_position
        return body_parms


    """
    # ----------------------------------------
    # Information of netG
    # ----------------------------------------
    """

    # ----------------------------------------
    # print network
    # ----------------------------------------
    def print_network(self):
        msg = self.describe_network(self.netG)
        print(msg)

    # ----------------------------------------
    # print params
    # ----------------------------------------
    def print_params(self):
        msg = self.describe_params(self.netG)
        print(msg)

    # ----------------------------------------
    # network information
    # ----------------------------------------
    def info_network(self):
        msg = self.describe_network(self.netG)
        return msg

    # ----------------------------------------
    # params information
    # ----------------------------------------
    def info_params(self):
        msg = self.describe_params(self.netG)
        return msg
