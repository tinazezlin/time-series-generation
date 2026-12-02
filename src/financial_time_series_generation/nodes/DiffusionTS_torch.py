"""
Native PyTorch DiffusionTS -- a direct, faithful port of the official
Y-debug-sys/Diffusion-TS implementation (Yuan & Qiao, "Diffusion-TS:
Interpretable Diffusion for General Time Series Generation", ICLR 2024;
cited in this paper as yuan2024diffusionts), adapted for this project's
per-ticker windowed generation setup.

Ported directly from (MIT-licensed):
  https://github.com/Y-debug-sys/Diffusion-TS
    Models/interpretable_diffusion/gaussian_diffusion.py  (Diffusion_TS class)
    Models/interpretable_diffusion/transformer.py         (Transformer, TrendBlock, FourierLayer, ...)
    Models/interpretable_diffusion/model_utils.py         (AdaLayerNorm, Conv_MLP, ...)
    engine/solver.py                                       (Trainer: optimizer/EMA/scheduler/step loop)
    Config/stocks.yaml                                     (closest official config to our use case)

Only the UNCONDITIONAL generation path is ported (no imputation/forecasting/
classifier-guidance -- not needed here). `einops` calls were rewritten as
plain torch ops (reshape/unsqueeze/expand) so this doesn't add a new
dependency; behavior is unchanged.

IMPORTANT SEMANTIC NOTE (found while reading solver.py): the official
config's "max_epochs" is a STEP count, not a count of full dataset passes --
solver.py's Trainer.train() runs `while step < train_num_steps`, drawing
exactly ONE random batch per step from a cycling/infinite dataloader
(optionally accumulated over gradient_accumulate_every micro-batches). It
never iterates "once over every window." The paper's disclosed "trained for
2,500 epochs" almost certainly means running this exact codebase with
max_epochs=2500 in its config -- i.e. 2,500 gradient-update STEPS, not 2,500
passes over each ticker's windows. This port matches that: `epochs` below is
a step count, exactly like the original.

HYPERPARAMETERS: matched to the paper's disclosed setup (cosine schedule,
timesteps=500, L1 loss, hidden/d_model=64, epochs=2500, batch_size=64, EMA,
ReduceLROnPlateau, data in [-1,1]) plus Config/stocks.yaml for the handful of
settings the paper doesn't disclose explicitly (n_layer_enc=2, n_layer_dec=2,
n_heads=4, mlp_hidden_times=4, sampling_timesteps=500 i.e. full ancestral
sampling not the DDIM-style fast sampler, Adam betas=(0.9, 0.96), gradient
clip norm 1.0, EMA decay=0.995/update_every=10). One deliberate simplification
vs. the official repo: plain `ReduceLROnPlateau` rather than their custom
`ReduceLROnPlateauWithWarmup` (the paper only discloses "ReduceLROnPlateau",
not a warmup variant) -- same factor/patience values as Config/stocks.yaml.
"""
import math
import os
import pickle
import time
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from joblib import Parallel, delayed

from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval
from financial_time_series_generation.nodes.STS import load_tickers

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


# ---------------------------------------------------------------------------
# model_utils.py port
# ---------------------------------------------------------------------------

def default(val, d):
    if val is not None:
        return val
    return d() if callable(d) else d


def identity(t, *args, **kwargs):
    return t


def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=1024):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.empty(1, max_len, d_model))
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x):
        x = x + self.pe[:, : x.shape[1]]
        return self.dropout(x)


class Transpose(nn.Module):
    def __init__(self, shape: tuple):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.transpose(*self.shape)


class Conv_MLP(nn.Module):
    def __init__(self, in_dim, out_dim, resid_pdrop=0.0):
        super().__init__()
        self.sequential = nn.Sequential(
            Transpose(shape=(1, 2)),
            nn.Conv1d(in_dim, out_dim, 3, stride=1, padding=1),
            nn.Dropout(p=resid_pdrop),
        )

    def forward(self, x):
        return self.sequential(x).transpose(1, 2)


class GELU2(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class AdaLayerNorm(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.emb = SinusoidalPosEmb(n_embd)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(n_embd, n_embd * 2)
        self.layernorm = nn.LayerNorm(n_embd, elementwise_affine=False)

    def forward(self, x, timestep, label_emb=None):
        emb = self.emb(timestep)
        if label_emb is not None:
            emb = emb + label_emb
        emb = self.linear(self.silu(emb)).unsqueeze(1)
        scale, shift = torch.chunk(emb, 2, dim=2)
        return self.layernorm(x) * (1 + scale) + shift


# ---------------------------------------------------------------------------
# transformer.py port
# ---------------------------------------------------------------------------

class TrendBlock(nn.Module):
    """Polynomial-regressor trend component."""
    def __init__(self, in_dim, out_dim, in_feat, out_feat, act):
        super().__init__()
        trend_poly = 3
        self.trend = nn.Sequential(
            nn.Conv1d(in_channels=in_dim, out_channels=trend_poly, kernel_size=3, padding=1),
            act,
            Transpose(shape=(1, 2)),
            nn.Conv1d(in_feat, out_feat, 3, stride=1, padding=1),
        )
        lin_space = torch.arange(1, out_dim + 1, 1) / (out_dim + 1)
        self.register_buffer("poly_space", torch.stack([lin_space ** float(p + 1) for p in range(trend_poly)], dim=0))

    def forward(self, input):
        x = self.trend(input).transpose(1, 2)
        trend_vals = torch.matmul(x.transpose(1, 2), self.poly_space.to(x.device))
        return trend_vals.transpose(1, 2)


class FourierLayer(nn.Module):
    """Seasonality via top-k-frequency inverse DFT extrapolation. einops
    rearrange/repeat/reduce calls replaced with plain torch ops."""
    def __init__(self, d_model, low_freq=1, factor=1):
        super().__init__()
        self.d_model = d_model
        self.factor = factor
        self.low_freq = low_freq

    def forward(self, x):
        # x: (b, t, d)
        b, t, d = x.shape
        x_freq = torch.fft.rfft(x, dim=1)

        if t % 2 == 0:
            x_freq = x_freq[:, self.low_freq:-1]
            f = torch.fft.rfftfreq(t)[self.low_freq:-1]
        else:
            x_freq = x_freq[:, self.low_freq:]
            f = torch.fft.rfftfreq(t)[self.low_freq:]

        x_freq, index_tuple = self.topk_freq(x_freq)
        f = f.to(x_freq.device).unsqueeze(0).unsqueeze(-1).expand(x_freq.size(0), -1, x_freq.size(2))
        f = f[index_tuple].unsqueeze(2)                      # (b, f, 1, d)
        return self.extrapolate(x_freq, f, t)

    def extrapolate(self, x_freq, f, t):
        x_freq = torch.cat([x_freq, x_freq.conj()], dim=1)
        f = torch.cat([f, -f], dim=1)
        t_idx = torch.arange(t, dtype=torch.float, device=x_freq.device).view(1, 1, t, 1)

        amp = x_freq.abs().unsqueeze(2)                       # (b, f, 1, d)
        phase = x_freq.angle().unsqueeze(2)                   # (b, f, 1, d)
        x_time = amp * torch.cos(2 * math.pi * f * t_idx + phase)
        return x_time.sum(dim=1)                               # (b, t, d)

    def topk_freq(self, x_freq):
        length = x_freq.shape[1]
        top_k = int(self.factor * math.log(length))
        values, indices = torch.topk(x_freq.abs(), top_k, dim=1, largest=True, sorted=True)
        mesh_a, mesh_b = torch.meshgrid(
            torch.arange(x_freq.size(0), device=x_freq.device),
            torch.arange(x_freq.size(2), device=x_freq.device), indexing="ij",
        )
        index_tuple = (mesh_a.unsqueeze(1), indices, mesh_b.unsqueeze(1))
        return x_freq[index_tuple], index_tuple


class FullAttention(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop=0.1, resid_pdrop=0.1):
        super().__init__()
        assert n_embd % n_head == 0
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x, mask=None):
        B, T, C = x.size()
        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.proj(y))
        return y, att.mean(dim=1, keepdim=False)


class CrossAttention(nn.Module):
    def __init__(self, n_embd, condition_embd, n_head, attn_pdrop=0.1, resid_pdrop=0.1):
        super().__init__()
        assert n_embd % n_head == 0
        self.key = nn.Linear(condition_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(condition_embd, n_embd)
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x, encoder_output, mask=None):
        B, T, C = x.size()
        _, T_E, _ = encoder_output.size()
        k = self.key(encoder_output).view(B, T_E, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(encoder_output).view(B, T_E, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.proj(y))
        return y, att.mean(dim=1, keepdim=False)


class EncoderBlock(nn.Module):
    def __init__(self, n_embd=1024, n_head=16, attn_pdrop=0.1, resid_pdrop=0.1, mlp_hidden_times=4, activate="GELU"):
        super().__init__()
        self.ln1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = FullAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
        act = nn.GELU() if activate == "GELU" else GELU2()
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_hidden_times * n_embd), act,
            nn.Linear(mlp_hidden_times * n_embd, n_embd), nn.Dropout(resid_pdrop),
        )

    def forward(self, x, timestep, mask=None, label_emb=None):
        a, att = self.attn(self.ln1(x, timestep, label_emb), mask=mask)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, att


class Encoder(nn.Module):
    def __init__(self, n_layer=14, n_embd=1024, n_head=16, attn_pdrop=0.0, resid_pdrop=0.0,
                 mlp_hidden_times=4, block_activate="GELU"):
        super().__init__()
        self.blocks = nn.ModuleList([
            EncoderBlock(n_embd, n_head, attn_pdrop, resid_pdrop, mlp_hidden_times, block_activate)
            for _ in range(n_layer)
        ])

    def forward(self, input, t, padding_masks=None, label_emb=None):
        x = input
        for block in self.blocks:
            x, _ = block(x, t, mask=padding_masks, label_emb=label_emb)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, n_channel, n_feat, n_embd=1024, n_head=16, attn_pdrop=0.1, resid_pdrop=0.1,
                 mlp_hidden_times=4, activate="GELU", condition_dim=1024):
        super().__init__()
        self.ln1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn1 = FullAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
        self.attn2 = CrossAttention(n_embd, condition_dim, n_head, attn_pdrop, resid_pdrop)
        self.ln1_1 = AdaLayerNorm(n_embd)
        act = nn.GELU() if activate == "GELU" else GELU2()
        self.trend = TrendBlock(n_channel, n_channel, n_embd, n_feat, act=act)
        self.seasonal = FourierLayer(d_model=n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_hidden_times * n_embd), act,
            nn.Linear(mlp_hidden_times * n_embd, n_embd), nn.Dropout(resid_pdrop),
        )
        self.proj = nn.Conv1d(n_channel, n_channel * 2, 1)
        self.linear = nn.Linear(n_embd, n_feat)

    def forward(self, x, encoder_output, timestep, mask=None, label_emb=None):
        a, _ = self.attn1(self.ln1(x, timestep, label_emb), mask=mask)
        x = x + a
        a, _ = self.attn2(self.ln1_1(x, timestep), encoder_output, mask=mask)
        x = x + a
        x1, x2 = self.proj(x).chunk(2, dim=1)
        trend, season = self.trend(x1), self.seasonal(x2)
        x = x + self.mlp(self.ln2(x))
        m = torch.mean(x, dim=1, keepdim=True)
        return x - m, self.linear(m), trend, season


class Decoder(nn.Module):
    def __init__(self, n_channel, n_feat, n_embd=1024, n_head=16, n_layer=10, attn_pdrop=0.1,
                 resid_pdrop=0.1, mlp_hidden_times=4, block_activate="GELU", condition_dim=512):
        super().__init__()
        self.d_model = n_embd
        self.n_feat = n_feat
        self.blocks = nn.ModuleList([
            DecoderBlock(n_channel, n_feat, n_embd, n_head, attn_pdrop, resid_pdrop,
                         mlp_hidden_times, block_activate, condition_dim)
            for _ in range(n_layer)
        ])

    def forward(self, x, t, enc, padding_masks=None, label_emb=None):
        b, c, _ = x.shape
        mean = []
        season = torch.zeros((b, c, self.d_model), device=x.device)
        trend = torch.zeros((b, c, self.n_feat), device=x.device)
        for block in self.blocks:
            x, residual_mean, residual_trend, residual_season = block(x, enc, t, mask=padding_masks, label_emb=label_emb)
            season = season + residual_season
            trend = trend + residual_trend
            mean.append(residual_mean)
        return x, torch.cat(mean, dim=1), trend, season


class Transformer(nn.Module):
    def __init__(self, n_feat, n_channel, n_layer_enc=5, n_layer_dec=14, n_embd=1024, n_heads=16,
                 attn_pdrop=0.1, resid_pdrop=0.1, mlp_hidden_times=4, block_activate="GELU",
                 max_len=2048, conv_params=None, **kwargs):
        super().__init__()
        self.emb = Conv_MLP(n_feat, n_embd, resid_pdrop=resid_pdrop)
        self.inverse = Conv_MLP(n_embd, n_feat, resid_pdrop=resid_pdrop)

        if conv_params is None or conv_params[0] is None:
            kernel_size, padding = (1, 0) if (n_feat < 32 and n_channel < 64) else (5, 2)
        else:
            kernel_size, padding = conv_params

        self.combine_s = nn.Conv1d(n_embd, n_feat, kernel_size=kernel_size, stride=1, padding=padding,
                                   padding_mode="circular", bias=False)
        self.combine_m = nn.Conv1d(n_layer_dec, 1, kernel_size=1, stride=1, padding=0,
                                   padding_mode="circular", bias=False)

        self.encoder = Encoder(n_layer_enc, n_embd, n_heads, attn_pdrop, resid_pdrop, mlp_hidden_times, block_activate)
        self.pos_enc = LearnablePositionalEncoding(n_embd, dropout=resid_pdrop, max_len=max_len)
        self.decoder = Decoder(n_channel, n_feat, n_embd, n_heads, n_layer_dec, attn_pdrop, resid_pdrop,
                               mlp_hidden_times, block_activate, condition_dim=n_embd)
        self.pos_dec = LearnablePositionalEncoding(n_embd, dropout=resid_pdrop, max_len=max_len)

    def forward(self, input, t, padding_masks=None):
        emb = self.emb(input)
        enc_cond = self.encoder(self.pos_enc(emb), t, padding_masks=padding_masks)
        output, mean, trend, season = self.decoder(self.pos_dec(emb), t, enc_cond, padding_masks=padding_masks)

        res = self.inverse(output)
        res_m = torch.mean(res, dim=1, keepdim=True)
        season_error = self.combine_s(season.transpose(1, 2)).transpose(1, 2) + res - res_m
        trend = self.combine_m(mean) + res_m + trend
        return trend, season_error


# ---------------------------------------------------------------------------
# gaussian_diffusion.py port (unconditional path only)
# ---------------------------------------------------------------------------

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


class DiffusionTS(nn.Module):
    def __init__(self, seq_length, feature_size=1, n_layer_enc=2, n_layer_dec=2, d_model=64,
                 timesteps=500, sampling_timesteps=None, loss_type="l1", n_heads=4,
                 mlp_hidden_times=4, attn_pd=0.0, resid_pd=0.0, kernel_size=1, padding_size=0,
                 use_ff=True, reg_weight=None):
        super().__init__()
        self.use_ff = use_ff
        self.seq_length = seq_length
        self.feature_size = feature_size
        self.ff_weight = default(reg_weight, math.sqrt(self.seq_length) / 5)

        self.model = Transformer(
            n_feat=feature_size, n_channel=seq_length, n_layer_enc=n_layer_enc, n_layer_dec=n_layer_dec,
            n_heads=n_heads, attn_pdrop=attn_pd, resid_pdrop=resid_pd, mlp_hidden_times=mlp_hidden_times,
            max_len=seq_length, n_embd=d_model, conv_params=[kernel_size, padding_size],
        )

        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type
        self.sampling_timesteps = default(sampling_timesteps, timesteps)
        assert self.sampling_timesteps <= timesteps
        self.fast_sampling = self.sampling_timesteps < timesteps  # False for our config (500==500)

        rb = lambda name, val: self.register_buffer(name, val.to(torch.float32))
        rb("betas", betas)
        rb("alphas_cumprod", alphas_cumprod)
        rb("alphas_cumprod_prev", alphas_cumprod_prev)
        rb("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        rb("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        rb("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        rb("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        rb("posterior_variance", posterior_variance)
        rb("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))
        rb("posterior_mean_coef1", betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        rb("posterior_mean_coef2", (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))
        rb("loss_weight", torch.sqrt(alphas) * torch.sqrt(1.0 - alphas_cumprod) / betas / 100)

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0
        ) / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        return posterior_mean, extract(self.posterior_variance, t, x_t.shape), \
            extract(self.posterior_log_variance_clipped, t, x_t.shape)

    def output(self, x, t, padding_masks=None):
        trend, season = self.model(x, t, padding_masks=padding_masks)
        return trend + season

    def model_predictions(self, x, t, clip_x_start=False):
        maybe_clip = (lambda z: torch.clamp(z, -1.0, 1.0)) if clip_x_start else identity
        x_start = maybe_clip(self.output(x, t))
        pred_noise = self.predict_noise_from_start(x, t, x_start)
        return pred_noise, x_start

    def p_mean_variance(self, x, t, clip_denoised=True):
        _, x_start = self.model_predictions(x, t)
        if clip_denoised:
            x_start = x_start.clamp(-1.0, 1.0)
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start, x, t)
        return model_mean, posterior_variance, posterior_log_variance, x_start

    @torch.no_grad()
    def p_sample(self, x, t: int, clip_denoised=True):
        batched_times = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(x, batched_times, clip_denoised)
        noise = torch.randn_like(x) if t > 0 else 0.0
        return model_mean + (0.5 * model_log_variance).exp() * noise, x_start

    @torch.no_grad()
    def sample(self, shape):
        device = self.betas.device
        img = torch.randn(shape, device=device)
        for t in reversed(range(self.num_timesteps)):
            img, _ = self.p_sample(img, t)
        return img

    def generate_mts(self, batch_size=16):
        return self.sample((batch_size, self.seq_length, self.feature_size))

    @property
    def loss_fn(self):
        return F.l1_loss if self.loss_type == "l1" else F.mse_loss

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def _train_loss(self, x_start, t, target=None, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        target = default(target, x_start)

        x = self.q_sample(x_start, t, noise)
        model_out = self.output(x, t)

        train_loss = self.loss_fn(model_out, target, reduction="none")

        if self.use_ff:
            fft1 = torch.fft.fft(model_out.transpose(1, 2), norm="forward")
            fft2 = torch.fft.fft(target.transpose(1, 2), norm="forward")
            fft1, fft2 = fft1.transpose(1, 2), fft2.transpose(1, 2)
            fourier_loss = (
                self.loss_fn(torch.real(fft1), torch.real(fft2), reduction="none")
                + self.loss_fn(torch.imag(fft1), torch.imag(fft2), reduction="none")
            )
            train_loss = train_loss + self.ff_weight * fourier_loss

        train_loss = train_loss.reshape(train_loss.shape[0], -1).mean(dim=1)
        train_loss = train_loss * extract(self.loss_weight, t, train_loss.shape)
        return train_loss.mean()

    def forward(self, x, target=None):
        b, device = x.shape[0], x.device
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self._train_loss(x_start=x, t=t, target=target)


# ---------------------------------------------------------------------------
# Simple EMA (replaces the ema_pytorch dependency solver.py uses -- same
# decay/update_every semantics: only mix in new weights every update_every
# real steps).
# ---------------------------------------------------------------------------

class _EMA:
    def __init__(self, model, decay=0.995, update_every=10):
        import copy
        self.decay = decay
        self.update_every = update_every
        self.step = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        if self.step % self.update_every != 0:
            return
        for s_p, p in zip(self.shadow.parameters(), model.parameters()):
            s_p.mul_(self.decay).add_(p, alpha=1 - self.decay)
        for s_b, b in zip(self.shadow.buffers(), model.buffers()):
            s_b.copy_(b)


class _WindowDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


# ---------------------------------------------------------------------------
# Training/generation orchestration (matches this repo's per-ticker convention)
# ---------------------------------------------------------------------------

def train_and_generate_diffusionts(
    windows: np.ndarray, seq_len: int, epochs: int = 2500, device: str = "cpu",
    d_model: int = 64, batch_size: int = 64, timesteps: int = 500,
    n_layer_enc: int = 2, n_layer_dec: int = 2, n_heads: int = 4,
    base_lr: float = 1e-5, gradient_accumulate_every: int = 1,
    ema_decay: float = 0.995, ema_update_every: int = 10,
):
    """
    windows: (N, seq_len) real-scale array for one ticker.
    `epochs` is a STEP count (see module docstring), matching the official
    repo's own "max_epochs" semantics -- NOT a count of full dataset passes.
    Returns synthetic sequences, shape (N, seq_len), inverse-transformed back
    to the original scale.
    """
    device = torch.device(device)
    N = windows.shape[0]
    eff_batch_size = min(batch_size, N)

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaled = scaler.fit_transform(windows.reshape(-1, 1)).reshape(windows.shape).astype(np.float32)
    data_t = torch.tensor(scaled, device=device).unsqueeze(-1)   # (N, T, 1)

    loader = DataLoader(_WindowDataset(data_t), batch_size=eff_batch_size, shuffle=True, drop_last=True)
    if len(loader) == 0:  # fewer windows than batch_size -- fall back to no drop
        loader = DataLoader(_WindowDataset(data_t), batch_size=eff_batch_size, shuffle=True, drop_last=False)
    dl_iter = cycle(loader)

    model = DiffusionTS(
        seq_length=seq_len, feature_size=1, n_layer_enc=n_layer_enc, n_layer_dec=n_layer_dec,
        d_model=d_model, timesteps=timesteps, sampling_timesteps=timesteps,
        loss_type="l1", n_heads=n_heads,
    ).to(device)

    ema = _EMA(model, decay=ema_decay, update_every=ema_update_every)
    opt = torch.optim.Adam(model.parameters(), lr=base_lr, betas=(0.9, 0.96))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2000, threshold=0.1, threshold_mode="rel", min_lr=1e-5,
    )

    for step in range(epochs):
        opt.zero_grad()
        total_loss = 0.0
        for _ in range(gradient_accumulate_every):
            x0 = next(dl_iter)
            loss = model(x0) / gradient_accumulate_every
            loss.backward()
            total_loss += loss.item()
        clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step(total_loss)
        ema.update(model)

    ema.shadow.eval()
    with torch.no_grad():
        synthetic_scaled = ema.shadow.generate_mts(batch_size=N).squeeze(-1).cpu().numpy()  # (N, T)

    synthetic_orig = scaler.inverse_transform(
        synthetic_scaled.reshape(-1, 1)
    ).reshape(synthetic_scaled.shape)
    return synthetic_orig


def _train_single_ticker(ticker, col_data, window_size, epochs, device_str, save_dir):
    output_path = f"{save_dir}/{ticker}_synthetic.pkl"
    if os.path.exists(output_path):
        with open(output_path, "rb") as f:
            return {"ticker": ticker, "data": pickle.load(f), "status": "cached", "elapsed": 0}

    col = col_data.apply(lambda x: safe_eval(x) if isinstance(x, str) else x)
    valid_windows = []
    for w in col.dropna().tolist():
        arr = np.array(w, dtype=np.float32)
        if arr.ndim == 1 and arr.shape[0] == window_size and not np.isnan(arr).any():
            valid_windows.append(arr)

    if len(valid_windows) < 8:
        return {"ticker": ticker, "data": None, "status": "skipped", "windows": len(valid_windows), "elapsed": 0}

    windows = np.array(valid_windows)
    start = time.time()
    synthetic = train_and_generate_diffusionts(windows, seq_len=window_size, epochs=epochs, device=device_str)
    elapsed = time.time() - start

    with open(output_path, "wb") as f:
        pickle.dump(synthetic, f)

    return {"ticker": ticker, "data": synthetic, "status": "completed", "windows": len(windows), "elapsed": elapsed}


def generate_synthetic_diffusionts_paral(
    sliced_data: pd.DataFrame, window_size: int = 20, epochs: int = 2500,
    filter_tickers: int = 160, num_jobs: int = None,
) -> dict:
    """Per-ticker DiffusionTS generation, matching TimeGAN_torch's/cGAN_torch's
    interface conventions. Defaults to the paper's disclosed 160-ticker,
    window=20, epochs=2500 setup."""
    sliced_data = sliced_data.drop(columns=["Date", "Date_Sequence"], errors="ignore")

    if filter_tickers:
        tickers_file = (
            "data/05_synthetic_data/tickers.txt" if filter_tickers == 250
            else "data/05_synthetic_data/tickers_160.txt"
        )
        saved_tickers = load_tickers(tickers_file)
        cols = [c for c in sliced_data.columns if c in saved_tickers]
        sliced_data = sliced_data[cols]
        print(f"[DiffusionTS-torch] Filtered to {len(cols)} tickers via {tickers_file}")

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    if num_jobs is None:
        num_jobs = 1 if device_str == "cuda" else max(1, mp.cpu_count() - 1)

    save_dir = f"{project_path}/data/05_synthetic_data/diffusionts_experiment_{window_size}_torch"
    os.makedirs(save_dir, exist_ok=True)

    n_cols = len(sliced_data.columns)
    print(f"[DiffusionTS-torch] device={device_str}, {n_cols} tickers x {epochs} steps, num_jobs={num_jobs}")

    results_list = Parallel(n_jobs=num_jobs, verbose=10, backend="threading")(
        delayed(_train_single_ticker)(ticker, sliced_data[ticker], window_size, epochs, device_str, save_dir)
        for ticker in sliced_data.columns
    )

    results = {}
    completed = skipped = 0
    total_time = 0.0
    for r in results_list:
        if r["status"] in ("completed", "cached"):
            results[r["ticker"]] = r["data"]
            completed += 1
            total_time += r["elapsed"]
            print(f"[DiffusionTS-torch] done {r['ticker']}: {r['elapsed']:.1f}s")
        else:
            skipped += 1
            print(f"[DiffusionTS-torch] skip {r['ticker']}: too few valid windows")

    print(f"\n[DiffusionTS-torch] Completed: {completed}/{n_cols}, Skipped: {skipped}/{n_cols}, "
          f"Total: {total_time:.1f}s" + (f", avg/ticker: {total_time/completed:.1f}s" if completed else ""))

    final_output_path = f"{project_path}/data/05_synthetic_data/diffusionTS_synthetic_{window_size}_160.pkl"
    with open(final_output_path, "wb") as f:
        pickle.dump(results, f)

    return results


def extract_real_windows_diffusionts(
    sliced_data: pd.DataFrame, window_size: int = 20, filter_tickers: int = 160,
) -> dict:
    """Builds the per-ticker "real windows" dict (diffusionTS_orig_data_20_160)
    consumed by the DiffusionTS t-SNE plot.

    There is no separately-recorded "original" pickle for this -- the catalog
    entry was defined but never produced by any node (see the tSNE pipeline
    fix). Rather than guess at a lost external format, this reuses the exact
    same real-data extraction logic as _train_single_ticker above (safe_eval
    parsing, per-window length/NaN filtering, same ticker-filter file), so the
    "real" side of the t-SNE plot is guaranteed to be the same data
    DiffusionTS was actually trained on. Returns dict[ticker] -> ndarray of
    shape (N, window_size), matching the shape convention already used by
    diffusionTS_synthetic_data_20_160 (see generate_synthetic_diffusionts_paral
    / _train_single_ticker: real 2D (N, T) per ticker, not (N, T, D)).
    """
    sliced_data = sliced_data.drop(columns=["Date", "Date_Sequence"], errors="ignore")

    if filter_tickers:
        tickers_file = (
            "data/05_synthetic_data/tickers.txt" if filter_tickers == 250
            else "data/05_synthetic_data/tickers_160.txt"
        )
        saved_tickers = load_tickers(tickers_file)
        cols = [c for c in sliced_data.columns if c in saved_tickers]
        sliced_data = sliced_data[cols]
        print(f"[DiffusionTS-torch] extract_real_windows: filtered to {len(cols)} tickers via {tickers_file}")

    results = {}
    for ticker in sliced_data.columns:
        col = sliced_data[ticker].apply(lambda x: safe_eval(x) if isinstance(x, str) else x)
        valid_windows = []
        for w in col.dropna().tolist():
            arr = np.array(w, dtype=np.float32)
            if arr.ndim == 1 and arr.shape[0] == window_size and not np.isnan(arr).any():
                valid_windows.append(arr)
        if valid_windows:
            results[ticker] = np.array(valid_windows)  # (N, window_size)

    print(f"[DiffusionTS-torch] extract_real_windows: built real-window dict for {len(results)} tickers")
    return results
