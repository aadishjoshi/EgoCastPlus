import math
import torch
import torch.nn as nn

from models.network_future import sinusoidal_embedding


'''
# --------------------------------------------
# diffusion inpainting forecaster (stage 2)
# --------------------------------------------
The past window and the future are one sequence of window_size + future_frames frames
(58 numbers per frame: 17 x 3 joints + 7 aria pose). The past frames are known (observed),
the future frames are the hole to inpaint. The denoiser sees, per frame,
    [x (58), observed flag (1)]
where x is the clean observed value for past frames and the noisy sample x_t for future frames,
and predicts the clean sequence x_0. Padded past frames are replaced by a learned pad token and ignored
by attention. The diffusion step is injected with adaptive layer norm (scale / shift / gate per block).
'''


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class AdaLNBlock(nn.Module):
    """Pre-norm transformer block whose norms are modulated by the diffusion step (DiT adaLN-Zero)."""
    def __init__(self, dim, nhead, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c, key_padding_mask=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift1, scale1)
        h = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)[0]
        x = x + gate1[:, None] * h
        x = x + gate2[:, None] * self.mlp(modulate(self.norm2(x), shift2, scale2))
        return x


class EgoCastDiffusion(nn.Module):
    """Denoiser x_0 = f(x_t, t | observed past).

    forward(x, t, observed, past_mask=None)
      x:         B x (window + future) x D   clean values on observed frames, x_t elsewhere (normalized)
      t:         B                           diffusion step (0 .. T-1)
      observed:  B x (window + future)       1 for the known (past) frames
      past_mask: B x window                  1 for real past frames, 0 for padding
      cond:      B x (window + future) x cond_dim   extra per-frame conditioning (e.g. stage-1 log b), optional
    returns      B x (window + future) x D   predicted clean sequence (normalized)
    """
    def __init__(self, input_dim, num_layer, embed_dim, nhead, opt, cond_dim=0):
        super().__init__()
        opt_net = opt['netG']
        self.window = opt['datasets']['train']['window_size']
        self.future = opt['datasets']['train']['future_frames']
        self.input_dim = input_dim
        self.cond_dim = cond_dim
        self.embed_dim = embed_dim
        dropout = opt_net.get('dropout')
        dropout = 0.1 if dropout is None else dropout

        self.in_proj = nn.Linear(input_dim + 1 + cond_dim, embed_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.window + self.future, embed_dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        self.pad_token = nn.Parameter(torch.zeros(embed_dim))
        nn.init.trunc_normal_(self.pad_token, std=0.02)
        self.t_embed = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

        self.blocks = nn.ModuleList([AdaLNBlock(embed_dim, nhead, dropout=dropout) for _ in range(num_layer)])
        self.norm_out = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 2 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, input_dim)
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # adaLN-Zero: every block starts as the identity, the output starts at zero
        for block in self.blocks:
            nn.init.zeros_(block.ada[-1].weight)
            nn.init.zeros_(block.ada[-1].bias)
        nn.init.zeros_(self.ada_out[-1].weight)
        nn.init.zeros_(self.ada_out[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, t, observed, past_mask=None, cond=None):
        B, S, _ = x.shape
        inputs = [x, observed[..., None].to(x.dtype)]
        if self.cond_dim:
            assert cond is not None and cond.shape[-1] == self.cond_dim, 'the denoiser expects {} conditioning values per frame'.format(self.cond_dim)
            inputs.append(cond.to(x.dtype))
        h = self.in_proj(torch.cat(inputs, dim=-1))
        real = torch.ones(B, S, dtype=torch.bool, device=x.device)
        if past_mask is not None:
            real[:, :self.window] = past_mask.bool()
        h = torch.where(real[..., None], h, self.pad_token.to(h.dtype).expand_as(h))
        h = h + self.pos_embedding[:, :S]
        c = self.t_embed(sinusoidal_embedding(t, self.embed_dim))
        key_padding_mask = ~real
        for block in self.blocks:
            h = block(h, c, key_padding_mask)
        shift, scale = self.ada_out(c).chunk(2, dim=-1)
        return self.out_proj(modulate(self.norm_out(h), shift, scale))


def cosine_beta_schedule(T, s=0.008):
    """Improved DDPM (Nichol & Dhariwal 2021) cosine schedule."""
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    alphas_cumprod = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(max=0.999).float()
