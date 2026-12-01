import os
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from utils.utils_bnorm import merge_bn, tidy_sequential
from torch.nn.parallel import DataParallel, DistributedDataParallel


class ModelBase():
    def __init__(self, opt):
        self.opt = opt                         # opt
        self.save_dir = opt['path']['models']  # save models
        from models.select_model import get_device
        self.device = get_device(self.opt)
#        self.device = torch.device('cpu')
        self.is_train = opt['is_train']        # training or not
        self.schedulers = []                   # schedulers

    """
    # ----------------------------------------
    # Preparation before training with data
    # Save model during training
    # ----------------------------------------
    """

    def init_train(self):
        pass

    def load(self):
        pass

    def save(self, label):
        pass

    def define_loss(self):
        pass

    def define_optimizer(self):
        pass

    def define_scheduler(self):
        pass

    """
    # ----------------------------------------
    # Optimization during training with data
    # Testing/evaluation
    # ----------------------------------------
    """

    def feed_data(self, data):
        pass

    def optimize_parameters(self):
        pass

    def current_visuals(self):
        pass

    def current_losses(self):
        pass

    def update_learning_rate(self, n):
        for scheduler in self.schedulers:
            # ReduceLROnPlateau steps on a metric, not an iteration: see step_plateau
            if not isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
                scheduler.step(n)

    def step_plateau(self, metric):
        for scheduler in self.schedulers:
            if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
                scheduler.step(metric)

    def current_learning_rate(self):
        # read the optimizer directly: get_lr() reports a wrong value on milestone steps
        return self.schedulers[0].optimizer.param_groups[0]['lr']

    def requires_grad(self, model, flag=True):
        for p in model.parameters():
            p.requires_grad = flag

    """
    # ----------------------------------------
    # Information of net
    # ----------------------------------------
    """

    def print_network(self):
        pass

    def info_network(self):
        pass

    def print_params(self):
        pass

    def info_params(self):
        pass

    def get_bare_model(self, network):
        """Get bare model, especially under wrapping with
        DistributedDataParallel or DataParallel.
        """
        if isinstance(network, (DataParallel, DistributedDataParallel)):
            network = network.module
        return network

    def model_to_device(self, network):
        """Model to device. It also warps models with DistributedDataParallel
        or DataParallel.
        Args:
            network (nn.Module)
        """
        network = network.to(self.device)
        if self.opt['dist']:
            find_unused_parameters = self.opt['find_unused_parameters']
            network = DistributedDataParallel(network, device_ids=[torch.cuda.current_device()], find_unused_parameters=find_unused_parameters)
        else:
#            pass
            network = DataParallel(network)
        return network

    # ----------------------------------------
    # network name and number of parameters
    # ----------------------------------------
    def describe_network(self, network):
        network = self.get_bare_model(network)
        msg = '\n'
        msg += 'Networks name: {}'.format(network.__class__.__name__) + '\n'
        msg += 'Params number: {}'.format(sum(map(lambda x: x.numel(), network.parameters()))) + '\n'
        msg += 'Net structure:\n{}'.format(str(network)) + '\n'
        return msg

    # ----------------------------------------
    # parameters description
    # ----------------------------------------
    def describe_params(self, network):
        network = self.get_bare_model(network)
        msg = '\n'
        msg += ' | {:^6s} | {:^6s} | {:^6s} | {:^6s} || {:<20s}'.format('mean', 'min', 'max', 'std', 'shape', 'param_name') + '\n'
        for name, param in network.state_dict().items():
            if not 'num_batches_tracked' in name:
                v = param.data.clone().float()
                msg += ' | {:>6.3f} | {:>6.3f} | {:>6.3f} | {:>6.3f} | {} || {:s}'.format(v.mean(), v.min(), v.max(), v.std(), v.shape, name) + '\n'
        return msg

    """
    # ----------------------------------------
    # Save prameters
    # Load prameters
    # ----------------------------------------
    """

    # ----------------------------------------
    # save the state_dict of the network
    # ----------------------------------------
    def save_network(self, save_dir, network, network_label, iter_label):
        save_filename = '{}_{}.pth'.format(iter_label, network_label)
        save_path = os.path.join(save_dir, save_filename)
        network = self.get_bare_model(network)
        state_dict = network.state_dict()
        for key, param in state_dict.items():
            state_dict[key] = param.cpu()
        torch.save(state_dict, save_path)

    # ----------------------------------------
    # # load the state_dict of the network OLD ONE, DOESN'T LOAD THE STABILIZER EVERRR
    # # ----------------------------------------
    # def load_network(self, load_path, network, strict=True, param_key='params'):
    #     network = self.get_bare_model(network)
    #     if strict:
    #         state_dict = torch.load(load_path)
    #         if param_key in state_dict.keys():
    #             state_dict = state_dict[param_key]
    #         network.load_state_dict(state_dict, strict=strict)
    #     else:
    #         state_dict_old = torch.load(load_path)
    #         state_dict_old_ = {}
    #         for param_key,value in state_dict_old.items():
    #             if 'stabilizer' not in param_key:
    #                 state_dict_old_[param_key]=value
    #             #else:
    #             #    state_dict_old = state_dict_old[param_key]
    #         #state_dict = network.state_dict()
    #         #for ((key_old, param_old),(key, param)) in zip(state_dict_old.items(), state_dict.items()):
    #         #    state_dict[key] = param_old
    #         #network.load_state_dict(state_dict, strict=True)
    #         network.load_state_dict(state_dict_old_, strict=False)
    #         del state_dict_old, state_dict_old_

    # ----------------------------------------
    # load the state_dict of the network
    # ----------------------------------------
    def load_network(self, load_path, network, strict=True, param_key='params'):

        network = self.get_bare_model(network)
        if strict:
            state_dict = torch.load(load_path, map_location=self.device, weights_only=False)
            if param_key in state_dict.keys():
                state_dict = state_dict[param_key]
            network.load_state_dict(state_dict, strict=strict)
        else:
            state_dict_old = torch.load(load_path, map_location=self.device, weights_only=False)
            state_dict_old_ = {}
            param_key_='stabilizer.0.weight'
            param_key_2 = 'stabilizer.0.weight'
            if param_key_2 not in state_dict_old:
                param_key_2 = 'stabilizer.1.weight'
            new_w = network.state_dict()[param_key_]
            old_w = state_dict_old[param_key_2]
            load_stabilizer = new_w.shape[1]==old_w.shape[1]
            # concat fusion with an extra modality appended (e.g. NewBaseline [motion, rgb] -> [motion, rgb, depth]):
            # keep the old input columns, zero the new ones, so the finetune starts at the checkpoint's predictions
            widen_stabilizer = (not load_stabilizer and param_key_ == param_key_2 and new_w.shape[0] == old_w.shape[0]
                                and new_w.shape[1] > old_w.shape[1])
            for param_key,value in state_dict_old.items():
                if 'stabilizer' not in param_key:
                    state_dict_old_[param_key]=value
                elif load_stabilizer or (widen_stabilizer and network.state_dict()[param_key].shape == value.shape):
                     state_dict_old_[param_key]=value
                     print('loading stabilizer!')
            # head-pose input widened (e.g. use_rot: 3 -> 7 values per frame): keep the old input columns, zero the
            # new ones, so the finetune starts at the checkpoint's predictions
            emb_key = 'linear_embedding.weight'
            if emb_key in state_dict_old and emb_key in network.state_dict():
                old_e, new_e = state_dict_old[emb_key], network.state_dict()[emb_key]
                if old_e.shape != new_e.shape:
                    if old_e.shape[0] == new_e.shape[0] and new_e.shape[1] > old_e.shape[1]:
                        e = torch.zeros_like(new_e)
                        e[:, :old_e.shape[1]] = old_e.to(e.device, e.dtype)
                        state_dict_old_[emb_key] = e
                        print('loading linear_embedding widened {} -> {} inputs (new columns zero-init)'.format(old_e.shape[1], new_e.shape[1]))
                    else:
                        state_dict_old_.pop(emb_key, None)
                        print('linear_embedding shape {} -> {}: not loaded'.format(tuple(old_e.shape), tuple(new_e.shape)))
            if widen_stabilizer:
                w = torch.zeros_like(new_w)
                w[:, :old_w.shape[1]] = old_w.to(w.device, w.dtype)
                state_dict_old_[param_key_] = w
                print('loading stabilizer widened {} -> {} inputs (new columns zero-init)'.format(old_w.shape[1], new_w.shape[1]))
                #else:
                #    state_dict_old = state_dict_old[param_key]
            #state_dict = network.state_dict()
            #for ((key_old, param_old),(key, param)) in zip(state_dict_old.items(), state_dict.items()):
            #    state_dict[key] = param_old
            #network.load_state_dict(state_dict, strict=True)
            network.load_state_dict(state_dict_old_, strict=False)
            del state_dict_old, state_dict_old_

    # ----------------------------------------
    # save the state_dict of the optimizer
    # ----------------------------------------
    def save_optimizer(self, save_dir, optimizer, optimizer_label, iter_label):
        save_filename = '{}_{}.pth'.format(iter_label, optimizer_label)
        save_path = os.path.join(save_dir, save_filename)
        torch.save(optimizer.state_dict(), save_path)

    # ----------------------------------------
    # load the state_dict of the optimizer
    # ----------------------------------------
    def load_optimizer(self, load_path, optimizer):
        optimizer.load_state_dict(torch.load(load_path, map_location=self.device, weights_only=False))

    def update_E(self, decay=0.999):
        netG = self.get_bare_model(self.netG)
        netG_params = dict(netG.named_parameters())
        netE_params = dict(self.netE.named_parameters())
        for k in netG_params.keys():
            netE_params[k].data.mul_(decay).add_(netG_params[k].data, alpha=1-decay)

    """
    # ----------------------------------------
    # Merge Batch Normalization for training
    # Merge Batch Normalization for testing
    # ----------------------------------------
    """

    # ----------------------------------------
    # merge bn during training
    # ----------------------------------------
    def merge_bnorm_train(self):
        merge_bn(self.netG)
        tidy_sequential(self.netG)
        self.define_optimizer()
        self.define_scheduler()

    # ----------------------------------------
    # merge bn before testing
    # ----------------------------------------
    def merge_bnorm_test(self):
        merge_bn(self.netG)
        tidy_sequential(self.netG)
