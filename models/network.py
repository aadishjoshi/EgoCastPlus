import torch
import torch.nn as nn
from IPython import embed
import math
from utils import utils_transform
from models.video_backbones import define_video_model, VIDEO_FEATURE_DIM

nn.Module.dump_patches = True


# per-joint log-scale of the Laplace uncertainty head is kept in this range (b in [~1 mm, ~20 m])
LOG_B_MIN, LOG_B_MAX = -7.0, 3.0


def aria_output_enabled(opt):
    """Stage 1 regresses the current aria pose too: netG.aria_output, defaulting to use_rot (original behavior)."""
    aria_output = opt['netG'].get('aria_output')
    return bool(opt['datasets']['train']['use_rot'] if aria_output is None else aria_output)


class DepthEncoder(nn.Module):
    """Depth window B x F x 1 x H x W -> B x out_dim.

    Every frame goes through a ResNet-18 (ImageNet weights, conv1 averaged over RGB to take one channel)
    -> 512-d; a small temporal transformer over the frames, the last frame's token is the embedding
    (as the motion branch).
    """
    def __init__(self, out_dim=256, num_frames=21, num_layer=2, nhead=8, pretrained=True):
        super().__init__()
        import torchvision
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            resnet = torchvision.models.resnet18(weights=weights)
        except Exception as e:  # no internet / cache: random init
            print('DepthEncoder: could not load ImageNet weights ({}), random init'.format(e))
            resnet = torchvision.models.resnet18(weights=None)
        conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        conv1.weight.data = resnet.conv1.weight.data.mean(dim=1, keepdim=True)
        resnet.conv1 = conv1
        resnet.fc = nn.Identity()
        self.backbone = resnet
        # restored by restore_pretrained() after the generic weight init of define_G overwrites it
        self._pretrained_state = {k: v.clone() for k, v in resnet.state_dict().items()} if weights is not None else None
        self.proj = nn.Linear(512, out_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_frames, out_dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(out_dim, nhead=nhead, batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, num_layers=num_layer)

    def restore_pretrained(self):
        if self._pretrained_state is not None:
            self.backbone.load_state_dict(self._pretrained_state)
            self._pretrained_state = None

    def forward(self, depth):
        B, F = depth.shape[:2]
        x = self.backbone(depth.reshape(B * F, *depth.shape[2:]))      # (B F) x 512
        x = self.proj(x).reshape(B, F, -1)
        # windows are right-aligned with the current frame (shorter ones at the start of a take)
        x = x + self.pos_embedding[:, -F:]
        return self.temporal(x)[:, -1]


class TokenFusion(nn.Module):
    """One token per modality (projected to dim) + a learned fusion token -> transformer -> fusion token."""
    def __init__(self, in_dims, dim=256, num_layer=2, nhead=8):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d, dim) for d in in_dims])
        self.modality_embedding = nn.Parameter(torch.zeros(1, len(in_dims), dim))
        self.fusion_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.modality_embedding, std=0.02)
        nn.init.trunc_normal_(self.fusion_token, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layer)
        self.norm = nn.LayerNorm(dim)

    def forward(self, features):
        tokens = torch.stack([p(f) for p, f in zip(self.proj, features)], dim=1) + self.modality_embedding
        tokens = torch.cat([self.fusion_token.expand(tokens.shape[0], -1, -1), tokens], dim=1)
        return self.norm(self.encoder(tokens)[:, 0])


class EgoCast(nn.Module):
    """Stage 1: current-frame pose from the headset trajectory (+ RGB video, + depth).

    netG options (all optional; the defaults reproduce the original model and its checkpoints):
      video_model:   RGB branch (video_backbone: SpaceTimeTransformer or VideoMAE V2-S, VIDEO_FEATURE_DIM = 768)
      depth_model:   depth branch (DepthEncoder on precomputed depth maps, depth_dim)
      depth_dim:     depth embedding size (default 256)
      fusion:        "concat" (original: concatenated features -> stabilizer MLP) |
                     "transformer" (TokenFusion over the modality tokens -> stabilizer MLP)
      fusion_dim / fusion_layers: TokenFusion width (default embed_dim) / depth (default 2)
      motion_pos_embedding: learned (zero-init) positional embedding on the head-pose tokens
      quat_align:    align the quaternion signs of a window to its last frame (input_dim 7)
      aria_output:   also regress the current aria pose (default: use_rot); false = rotation as input only
      uncertainty:   adds a head for the per-joint Laplace log-scale log b (17 values)
      uncertainty_detach: the log b head reads detached features, so the NLL on b cannot move the shared
                     trunk (use when finetuning a pretrained pose model; default false)

    Output: B x out_dim (51 skeleton, + 7 aria pose with aria_output), followed by 17 log b with uncertainty.
    """
    def __init__(self, input_dim, output_dim, num_layer, embed_dim, nhead, device,opt):
        super(EgoCast, self).__init__()
        opt_net = opt['netG']

        self.linear_embedding = nn.Linear(input_dim,embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(embed_dim, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layer)


        self.include_video = opt_net['video_model']
        self.include_depth = bool(opt_net.get('depth_model'))
        self.uncertainty = bool(opt_net.get('uncertainty'))
        self.uncertainty_detach = bool(opt_net.get('uncertainty_detach'))
        self.fusion = opt_net.get('fusion') or 'concat'
        assert self.fusion in ('concat', 'transformer'), self.fusion
        # aria_output: also regress the current aria pose (+7 outputs). Defaults to use_rot (original behavior);
        # false keeps the 51-d skeleton head, so rotation can be an input only.
        self.aria_output = aria_output_enabled(opt)
        out_dim = 58 if self.aria_output else 51
        num_frames = opt['datasets']['train']['window_size']+1
        # learned positional embedding of the head-pose tokens (original: none, so the frame order is lost).
        # zero-init, so a checkpoint without it starts at the same predictions; right-aligned like the depth branch
        self.motion_pos_embedding = (nn.Parameter(torch.zeros(1, num_frames, embed_dim))
                                     if opt_net.get('motion_pos_embedding') else None)
        # quat_align: input frames are [x, y, z, qx, qy, qz, qw]; flips every quaternion of a window into the
        # hemisphere of the last frame's (with qw >= 0), so q / -q of the same rotation do not look different
        self.quat_align = bool(opt_net.get('quat_align'))
        if self.quat_align:
            assert input_dim == 7, 'quat_align needs input_dim 7 (use_rot: true)'
        if self.include_video:
            self.video_model = define_video_model(opt)  # B x VIDEO_FEATURE_DIM for every backbone
        if self.include_depth:
            depth_dim = opt_net.get('depth_dim') or 256
            self.depth_model = DepthEncoder(out_dim=depth_dim, num_frames=num_frames, nhead=nhead,
                                            pretrained=opt_net.get('depth_pretrained', True) is not False)

        feature_dims = [embed_dim] + ([VIDEO_FEATURE_DIM] if self.include_video else []) + ([depth_dim] if self.include_depth else [])
        if self.fusion == 'transformer':
            fused_dim = opt_net.get('fusion_dim') or embed_dim
            self.fusion_model = TokenFusion(feature_dims, dim=fused_dim, num_layer=opt_net.get('fusion_layers') or 2, nhead=nhead)
        else:
            fused_dim = sum(feature_dims)

        self.stabilizer = nn.Sequential(
                        nn.Linear(fused_dim, 256), #embed_dim+768
                        nn.ReLU(),
                        nn.Linear(256, out_dim)
        )
        if not self.include_video and not self.include_depth and self.fusion == 'concat':
            # unused, kept so the original motion-only checkpoints load strictly
            self.joint_rotation_decoder = nn.Sequential(
                             nn.Linear(embed_dim, 256),
                             nn.ReLU(),
                             nn.Linear(256, 126)
             )
        if self.uncertainty:
            self.uncertainty_head = nn.Sequential(
                            nn.Linear(fused_dim, 256),
                            nn.ReLU(),
                            nn.Linear(256, 17)
            )

        #self.body_model = body_model

    def after_init(self, init_log_b=math.log(0.05)):
        """Called by define_G after the generic weight init: restores the ImageNet depth backbone and
        starts the uncertainty head at b = 5 cm for every joint."""
        if self.include_depth:
            self.depth_model.restore_pretrained()
        if self.uncertainty:
            nn.init.zeros_(self.uncertainty_head[-1].weight)
            nn.init.constant_(self.uncertainty_head[-1].bias, init_log_b)

    def forward(self, input_tensor,image=None, depth=None, do_fk = True):
    #def forward(self, image, do_fk = True):
        input_tensor = input_tensor.reshape(input_tensor.shape[0],input_tensor.shape[1],-1)
        if self.quat_align:
            q = input_tensor[..., 3:7]
            ref = q[:, -1:] * torch.where(q[:, -1:, 3:4] < 0, -1.0, 1.0)
            q = q * torch.where((q * ref).sum(-1, keepdim=True) < 0, -1.0, 1.0)
            input_tensor = torch.cat([input_tensor[..., :3], q, input_tensor[..., 7:]], dim=-1)
        x = self.linear_embedding(input_tensor)
        if self.motion_pos_embedding is not None:
            x = x + self.motion_pos_embedding[:, -x.shape[1]:]
        x = x.permute(1,0,2)
        x = self.transformer_encoder(x)
        x = x.permute(1,0,2)[:, -1]
        features = [x]
        if self.include_video:
            features.append(self.video_model(image))
        if self.include_depth:
            features.append(self.depth_model(depth))
        if self.fusion == 'transformer':
            x_mixed = self.fusion_model(features)
        else:
            x_mixed = torch.cat(features, axis=1)
        global_orientation = self.stabilizer(x_mixed)
        if self.uncertainty:
            u_in = x_mixed.detach() if self.uncertainty_detach else x_mixed
            log_b = self.uncertainty_head(u_in).clamp(LOG_B_MIN, LOG_B_MAX)
            global_orientation = torch.cat([global_orientation, log_b], dim=1)
        return global_orientation
