"""
Video backbones of the stage-1 (current-frame estimation) EgoCast network.

opt['netG']['video_backbone'] selects the backbone:
  - "spacetimetransformer" (default, also when the key is missing): Frozen-in-Time SpaceTimeTransformer
    initialised from EgoVLP (model_zoo/egovlp.pth)
  - "videomae_v2_s": VideoMAE V2 ViT-small (https://arxiv.org/abs/2303.16727, https://github.com/OpenGVLab/VideoMAEv2)
    initialised from model_zoo/vit_s_k710_dl_from_giant.pth (ViT-S distilled from ViT-g, fine-tuned on K710)

Both take the image window B x F x C x H x W (ImageNet-normalised, as given by the dataset) and return a
B x VIDEO_FEATURE_DIM feature, so the stabilizer head, the checkpoint format of everything but the
video model and the per-frame skeletons consumed by the forecasting module stay unchanged.

Optional netG keys:
  - "video_pretrained": path of the backbone weights (default per backbone, see DEFAULT_PRETRAINED)
  - "video_num_frames": frames fed to VideoMAE V2, sampled uniformly from the window (default 16, even)
  - "video_freeze": freeze the backbone weights (default false)
  - "video_grad_checkpoint": gradient checkpointing of the VideoMAE V2 blocks (default false)
"""

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from timm.models.layers import DropPath

from models.video_transformer import SpaceTimeTransformer

VIDEO_FEATURE_DIM = 768  # feature size the stabilizer expects (SpaceTimeTransformer embed_dim)

BACKBONES = ('spacetimetransformer', 'videomae_v2_s')
DEFAULT_PRETRAINED = {
    'spacetimetransformer': 'model_zoo/egovlp.pth',
    'videomae_v2_s': 'model_zoo/vit_s_k710_dl_from_giant.pth',
}


def _net_opt(opt, key, default):
    value = opt['netG'].get(key) if hasattr(opt['netG'], 'get') else None
    return default if value is None else value


def video_backbone_name(opt):
    name = str(_net_opt(opt, 'video_backbone', 'spacetimetransformer')).lower()
    if name not in BACKBONES:
        raise NotImplementedError('video_backbone [{:s}] is not one of {}'.format(name, BACKBONES))
    return name


def define_video_model(opt):
    """Video model of netG, outputting B x VIDEO_FEATURE_DIM."""
    name = video_backbone_name(opt)
    window = opt['datasets']['train']['window_size'] + 1
    if name == 'spacetimetransformer':
        model = SpaceTimeTransformer(num_frames=window)
    else:
        model = VideoMAEv2Encoder(num_frames=int(_net_opt(opt, 'video_num_frames', 16)),
                                  grad_checkpoint=bool(_net_opt(opt, 'video_grad_checkpoint', False)))
    if _net_opt(opt, 'video_freeze', False):
        for p in model.parameters():
            p.requires_grad = False
    return model


def load_video_pretrained(netG, bare_netG, opt):
    """Load the pretrained backbone weights into netG.video_model (before any pretrained_netG checkpoint)."""
    name = video_backbone_name(opt)
    load_path = _net_opt(opt, 'video_pretrained', DEFAULT_PRETRAINED[name])
    print('Loading model for video [{:s}] ({:s}) ...'.format(load_path, name))
    checkpoint = torch.load(load_path, map_location='cpu', weights_only=False)

    if name == 'spacetimetransformer':
        # EgoVLP checkpoint, keys 'module.video_model.*' (netG is wrapped by DataParallel)
        m_video_statedict = checkpoint['state_dict']
        dims = netG.state_dict()['module.video_model.temporal_embed'].shape
        old = m_video_statedict['module.video_model.temporal_embed']
        new_temporal_embed = torch.zeros([old.shape[0], dims[1], dims[2]])
        new_temporal_embed[:, :old.shape[1]] = old
        m_video_statedict['module.video_model.temporal_embed'] = new_temporal_embed
        netG.load_state_dict(m_video_statedict, strict=False)
    else:
        bare_netG.video_model.backbone.load_videomae_checkpoint(checkpoint)


# --------------------------------------------
# VideoMAE V2 ViT-S
# --------------------------------------------

def sinusoid_encoding_table(n_position, d_hid):
    """Fixed sinusoid position encoding of VideoMAE (1 x n_position x d_hid)."""
    position = torch.arange(n_position, dtype=torch.float64).unsqueeze(1)
    hid = torch.arange(d_hid, dtype=torch.float64)
    angle = position / torch.pow(10000, 2 * torch.div(hid, 2, rounding_mode='floor') / d_hid)
    table = torch.zeros(n_position, d_hid, dtype=torch.float64)
    table[:, 0::2] = torch.sin(angle[:, 0::2])
    table[:, 1::2] = torch.cos(angle[:, 1::2])
    return table.float().unsqueeze(0)


class _Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _Attention(nn.Module):
    """VideoMAE V2 attention: separate q/v biases, no k bias."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        qkv = F.linear(x, self.qkv.weight, qkv_bias)
        q, k, v = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class _Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, drop_path=0., init_values=0.):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.attn = _Attention(dim, num_heads)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = _Mlp(dim, int(dim * mlp_ratio))
        if init_values > 0:
            self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
            self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        else:
            self.gamma_1, self.gamma_2 = None, None

    def forward(self, x):
        if self.gamma_1 is None:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            return x + self.drop_path(self.mlp(self.norm2(x)))
        x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        return x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))


class VideoMAEv2ViT(nn.Module):
    """VideoMAE V2 vision transformer encoder (vit_small_patch16_224), mean-pooled features.
    Parameter names follow the official implementation so its checkpoints load directly."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=384, depth=12, num_heads=6,
                 mlp_ratio=4., tubelet_size=2, num_frames=16, drop_path_rate=0., init_values=0.,
                 grad_checkpoint=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.img_size = img_size
        self.tubelet_size = tubelet_size
        self.num_frames = num_frames
        self.grad_checkpoint = grad_checkpoint
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=(tubelet_size, patch_size, patch_size),
                                          stride=(tubelet_size, patch_size, patch_size))
        num_patches = (num_frames // tubelet_size) * (img_size // patch_size) ** 2
        self.register_buffer('pos_embed', sinusoid_encoding_table(num_patches, embed_dim), persistent=False)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([_Block(embed_dim, num_heads, mlp_ratio, dpr[i], init_values) for i in range(depth)])
        self.fc_norm = nn.LayerNorm(embed_dim, eps=1e-6)  # use_mean_pooling: norm is Identity, fc_norm after pooling

    def forward(self, x):
        """x: B x C x T x H x W -> B x embed_dim"""
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embed.to(x.dtype)
        for blk in self.blocks:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = cp.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.fc_norm(x.mean(1))

    def load_videomae_checkpoint(self, checkpoint):
        """Load an official VideoMAE V2 checkpoint (fine-tuned or pre-trained, with or without wrappers)."""
        state_dict = checkpoint
        for key in ('model', 'module', 'state_dict'):
            if isinstance(state_dict, dict) and key in state_dict and isinstance(state_dict[key], dict):
                state_dict = state_dict[key]
                break
        own = self.state_dict()
        new_state_dict = {}
        for k, v in state_dict.items():
            for prefix in ('module.', 'model.', 'backbone.', 'encoder.'):
                if k.startswith(prefix):
                    k = k[len(prefix):]
            if k == 'norm.weight' or k == 'norm.bias':
                # pre-trained checkpoints have a final norm instead of fc_norm (no mean pooling)
                k = 'fc_' + k
            if k in own and own[k].shape == v.shape:
                new_state_dict[k] = v
        missing, unexpected = self.load_state_dict(new_state_dict, strict=False)
        print('VideoMAE V2: loaded {}/{} tensors, missing: {}'.format(len(new_state_dict), len(own), missing))
        if len(new_state_dict) < len(own) // 2:
            raise RuntimeError('VideoMAE V2 checkpoint does not match the ViT-S encoder (missing: {})'.format(missing[:10]))


class VideoMAEv2Encoder(nn.Module):
    """VideoMAE V2 ViT-S taking the EgoCast image window (B x F x C x H x W) and returning B x VIDEO_FEATURE_DIM,
    like SpaceTimeTransformer. The window is resampled uniformly to num_frames frames (the pre-training length)."""

    def __init__(self, num_frames=16, grad_checkpoint=False, out_dim=VIDEO_FEATURE_DIM):
        super().__init__()
        if num_frames % 2:
            raise ValueError('video_num_frames must be even (VideoMAE V2 tubelet size is 2), got {}'.format(num_frames))
        self.num_frames = num_frames
        self.backbone = VideoMAEv2ViT(num_frames=num_frames, grad_checkpoint=grad_checkpoint)
        self.proj = nn.Linear(self.backbone.embed_dim, out_dim)

    def forward(self, x):
        B, Fr, C, H, W = x.shape
        idx = torch.linspace(0, Fr - 1, self.num_frames, device=x.device).round().long()
        x = x[:, idx]
        size = self.backbone.img_size
        if H != size or W != size:
            x = F.interpolate(x.flatten(0, 1), size=(size, size), mode='bilinear', align_corners=False)
            x = x.view(B, self.num_frames, C, size, size)
        x = x.permute(0, 2, 1, 3, 4)  # B x C x T x H x W
        return self.proj(self.backbone(x))
