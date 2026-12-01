import torch
import torch.nn as nn
import math
from utils import utils_transform
from models.video_backbones import define_video_model, VIDEO_FEATURE_DIM

nn.Module.dump_patches = True


def sinusoidal_embedding(t, dim):
    """B x S times (any unit) -> B x S x dim sinusoidal features (as in 'Attention is all you need')."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[..., None] * freqs
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[..., :1])], dim=-1)
    return emb


class EgoCast(nn.Module):
    """Forecasting network (stage 2).

    Sequence options (opt['netG'], defaults reproduce the original model so old checkpoints still load):
      pos_encoding: 'none' | 'learned' (per window index) | 'time' (frame time relative to the anchor)
                    | 'learned+time'
      pooling:      'flatten' (flatten all tokens + AdaptiveAvgPool1d, original) | 'last' (anchor token)
                    | 'mean' (masked mean over real frames) | 'cls' (learned summary token)
      use_mask:     true -> padded past frames (past_mask == 0) are replaced by a learned pad embedding
                    and ignored by attention (src_key_padding_mask)
      time_scale:   multiplies the time offsets (seconds) before the sinusoidal time encoding (default 10,
                    i.e. units of pose frames at 10 fps)
    """
    def __init__(self, input_dim, output_dim, num_layer, embed_dim, nhead, device,opt):
        super(EgoCast, self).__init__()
        self.window_size = opt['datasets']['train']['window_size']
        self.linear_embedding = nn.Linear(input_dim,embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(embed_dim, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layer)

        opt_net = opt['netG']
        self.pos_encoding = opt_net.get('pos_encoding') or 'none'
        self.pooling = opt_net.get('pooling') or 'flatten'
        self.use_mask = bool(opt_net.get('use_mask'))
        self.time_scale = opt_net.get('time_scale') or 10.0
        assert self.pos_encoding in ('none', 'learned', 'time', 'learned+time'), self.pos_encoding
        assert self.pooling in ('flatten', 'last', 'mean', 'cls'), self.pooling
        self.embed_dim = embed_dim

        if 'learned' in self.pos_encoding:
            self.pos_embedding = nn.Parameter(torch.zeros(1, self.window_size, embed_dim))
            nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        if 'time' in self.pos_encoding:
            self.time_projection = nn.Linear(embed_dim, embed_dim)
        if self.use_mask:
            self.pad_token = nn.Parameter(torch.zeros(embed_dim))
            nn.init.trunc_normal_(self.pad_token, std=0.02)
        if self.pooling == 'cls':
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.include_video = opt['netG']['video_model']

        if opt['datasets']['train']['use_aria']:
            if opt['datasets']['train']['use_rot']:
                out_num = 7 if opt['datasets']['train']['output']=='aria' else 58#70
                out_dim = out_num*opt['datasets']['train']['future_frames']
            else:
                out_num = 3 if opt['datasets']['train']['output']=='aria' else 54#60
                out_dim =  out_num*opt['datasets']['train']['future_frames']
        else:
            out_dim =63*opt['datasets']['train']['future_frames']


        if self.include_video:
            self.video_model = define_video_model(opt)  # B x VIDEO_FEATURE_DIM for every backbone
            self.ap = nn.AdaptiveAvgPool1d(embed_dim)
            self.stabilizer = nn.Sequential(
                            nn.Linear((embed_dim)+VIDEO_FEATURE_DIM, 256),
                            nn.ReLU(),
                            nn.Linear(256, out_dim)
            )

        else:
            # same module indices as the original model (stabilizer.1 / stabilizer.3) for every pooling
            self.stabilizer = nn.Sequential(
                            nn.AdaptiveAvgPool1d(embed_dim) if self.pooling == 'flatten' else nn.Identity(),
                            nn.Linear(embed_dim, 256),
                            nn.ReLU(),
                            nn.Linear(256, out_dim)
            )
            self.joint_rotation_decoder = nn.Sequential(
                             nn.Linear(embed_dim, 256),
                             nn.ReLU(),
                             nn.Linear(256, 126)
             )

        #self.body_model = body_model

    def forward(self, input_tensor, image=None, do_fk=True, past_mask=None, dt=None):
        """input_tensor: B x window x input_dim
        past_mask: B x window, 1 for real frames, 0 for padding (only used with use_mask / 'mean' pooling)
        dt: B x window, time of every frame relative to the anchor in seconds (<= 0, only used with 'time')"""
        input_tensor = input_tensor.reshape(input_tensor.shape[0],input_tensor.shape[1],-1)
        x = self.linear_embedding(input_tensor)
        B, S, _ = x.shape

        real = past_mask.bool() if (past_mask is not None and (self.use_mask or self.pooling == 'mean')) else None
        if self.use_mask and real is not None:
            x = torch.where(real[..., None], x, self.pad_token.to(x.dtype).expand_as(x))
        if 'learned' in self.pos_encoding:
            x = x + self.pos_embedding[:, -S:]
        if 'time' in self.pos_encoding:
            if dt is None:
                raise ValueError("pos_encoding 'time' needs the frame times (dt) from the dataset")
            x = x + self.time_projection(sinusoidal_embedding(dt * self.time_scale, self.embed_dim))

        key_padding_mask = ~real if (self.use_mask and real is not None) else None
        if self.pooling == 'cls':
            x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
            if key_padding_mask is not None:
                key_padding_mask = torch.cat([key_padding_mask.new_zeros(B, 1), key_padding_mask], dim=1)

        x = x.permute(1,0,2)
        x = self.transformer_encoder(x, src_key_padding_mask=key_padding_mask)
        x = x.permute(1,0,2)

        if self.pooling == 'flatten':
            x = x.reshape(x.shape[0],-1)
        elif self.pooling == 'last':
            x = x[:, -1]                    # the anchor (last observed frame) is always real
        elif self.pooling == 'cls':
            x = x[:, 0]
        else:  # masked mean over the real frames
            if real is None:
                x = x.mean(dim=1)
            else:
                w = real.to(x.dtype)[..., None]
                x = (x*w).sum(dim=1)/w.sum(dim=1).clamp(min=1)

        if self.include_video:
            a = self.video_model(image)
            x = self.ap(x)
            x_mixed = torch.cat([x,a],axis=1)
            global_orientation = self.stabilizer(x_mixed)
        else:
            global_orientation = self.stabilizer(x)
        return global_orientation
