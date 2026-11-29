"""
Stage 2 - conditional 2.5D latent-diffusion renderer.

Backbone: Stable Diffusion v1.5 (frozen VAE + pretrained UNet, FULLY fine-tuned -- no LoRA).
The UNet's conv_in is widened from 4 -> 9 channels so each denoising step is conditioned on:
    [ noisy_cur_latent (4) | prev_slice_latent (4) | hrf_mask_cond (1) ]   at 112 x 64
  - prev_slice_latent gives trained slice-to-slice depth coherence (2.5D autoregressive),
  - hrf_mask_cond places AI-generated foci; the mask is correct by construction (free labels).

Loss is noise-prediction MSE, up-weighted inside foci so the tiny sparse HRF actually render.
VAE stays frozen; only the UNet trains.
"""
from __future__ import annotations
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler, DDIMScheduler

SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"  # runwayml id was deleted in 2024; this is the live mirror
COND_EXTRA_CH = 5           # 4 prev-latent + 1 mask cond
BASE_LATENT_CH = 4


# ----------------------------------------------------------------------------- #
# Model construction
# ----------------------------------------------------------------------------- #
def widen_conv_in(unet: UNet2DConditionModel, extra: int = COND_EXTRA_CH) -> UNet2DConditionModel:
    """Expand conv_in 4 -> 4+extra channels; copy pretrained weights, zero-init the new ones."""
    old = unet.conv_in
    new_in = old.in_channels + extra
    new = nn.Conv2d(new_in, old.out_channels, kernel_size=old.kernel_size,
                    stride=old.stride, padding=old.padding)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :old.in_channels].copy_(old.weight)   # keep the pretrained image prior
        new.bias.copy_(old.bias)
    unet.conv_in = new
    unet.config.in_channels = new_in
    return unet


def build_models(device="cuda", dtype=torch.float32):
    vae = AutoencoderKL.from_pretrained(SD_ID, subfolder="vae").to(device, dtype).eval()
    vae.requires_grad_(False)
    unet = UNet2DConditionModel.from_pretrained(SD_ID, subfolder="unet")
    unet = widen_conv_in(unet).to(device, dtype)
    unet.train()
    noise_sched = DDPMScheduler.from_pretrained(SD_ID, subfolder="scheduler")
    return vae, unet, noise_sched


@torch.no_grad()
def get_empty_text_embedding(device="cuda", dtype=torch.float32) -> torch.Tensor:
    """One cached [1,77,768] empty-prompt embedding for the (unused) cross-attn path."""
    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(SD_ID, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(SD_ID, subfolder="text_encoder").to(device, dtype).eval()
    ids = tok("", padding="max_length", max_length=tok.model_max_length, return_tensors="pt").input_ids.to(device)
    emb = te(ids)[0]
    del te
    torch.cuda.empty_cache()
    return emb


@torch.no_grad()
def encode(vae, img: torch.Tensor) -> torch.Tensor:
    """(B,1,H,W) [-1,1] grayscale -> (B,4,H/8,W/8) scaled latent."""
    img3 = img.repeat(1, 3, 1, 1)                           # SD VAE wants 3 channels
    lat = vae.encode(img3).latent_dist.sample() * vae.config.scaling_factor
    return lat


@torch.no_grad()
def decode(vae, lat: torch.Tensor) -> torch.Tensor:
    """(B,4,h,w) latent -> (B,1,H,W) grayscale [-1,1] (mean of 3 decoded channels)."""
    img = vae.decode(lat / vae.config.scaling_factor).sample
    return img.mean(dim=1, keepdim=True).clamp(-1, 1)


# ----------------------------------------------------------------------------- #
# Training
# ----------------------------------------------------------------------------- #
@dataclass
class TrainCfg:
    epochs: int = 300
    lr: float = 1e-5
    batch_size: int = 8
    foci_loss_weight: float = 10.0     # up-weight MSE inside foci (HRF are tiny/sparse)
    cond_aug: float = 0.15             # noise the prev-slice context up to this frac of the schedule
                                       # (conditioning augmentation -> model self-corrects at inference,
                                       #  fighting autoregressive exposure bias / depth drift)
    grad_clip: float = 1.0
    log_every: int = 50
    ckpt_dir: str = "/content/ckpts_stage2"
    save_every_epochs: int = 50
    amp: bool = True


def train_stage2(vae, unet, noise_sched, loader, cfg: TrainCfg, device="cuda", on_save=None):
    """on_save(ckpt_path), if given, runs right after each checkpoint is written -- wire it to a
    durable push (e.g. src.stash.stash_checkpoint) so a disconnect can't erase hours of training."""
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    ctx_emb = get_empty_text_embedding(device, dtype=torch.float32)
    opt = torch.optim.AdamW(unet.parameters(), lr=cfg.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)
    step = 0
    for epoch in range(cfg.epochs):
        for batch in loader:
            cur = batch["cur"].to(device); prev = batch["prev"].to(device)
            cond = batch["cond"].to(device)                 # (B,1,112,64)
            cur_lat = encode(vae, cur)
            prev_lat = encode(vae, prev)
            B = cur_lat.shape[0]
            # conditioning augmentation: stochastically degrade the prev-slice context so the UNet
            # learns NOT to trust it blindly -> at inference it tolerates its own drifting output,
            # which lifts slice-to-slice (depth) coherence.
            if cfg.cond_aug > 0:
                amax = max(1, int(cfg.cond_aug * noise_sched.config.num_train_timesteps))
                at = torch.randint(0, amax, (B,), device=device).long()
                prev_lat = noise_sched.add_noise(prev_lat, torch.randn_like(prev_lat), at)
            noise = torch.randn_like(cur_lat)
            t = torch.randint(0, noise_sched.config.num_train_timesteps, (B,), device=device).long()
            noisy = noise_sched.add_noise(cur_lat, noise, t)
            model_in = torch.cat([noisy, prev_lat, cond], dim=1)      # (B,9,112,64)
            enc = ctx_emb.repeat(B, 1, 1)
            with torch.cuda.amp.autocast(enabled=cfg.amp):
                pred = unet(model_in, t, encoder_hidden_states=enc).sample
                # foci-weighted noise MSE
                w = 1.0 + cfg.foci_loss_weight * cond        # (B,1,112,64) broadcast over 4 ch
                loss = (w * (pred - noise) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update()
            if step % cfg.log_every == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)
            step += 1
        if (epoch + 1) % cfg.save_every_epochs == 0 or epoch + 1 == cfg.epochs:
            p = os.path.join(cfg.ckpt_dir, f"unet_ep{epoch+1}.pt")
            torch.save({"unet": unet.state_dict(), "epoch": epoch + 1, "cfg": cfg.__dict__}, p)
            print("saved", p, flush=True)
            if on_save is not None:
                try:
                    on_save(p)
                except Exception as e:
                    print(f"[train] on_save failed (continuing): {e}", flush=True)
    return unet


# ----------------------------------------------------------------------------- #
# Inference wrapper (used by generate.py for autoregressive volume sampling)
# ----------------------------------------------------------------------------- #
class ConditionalRenderer:
    def __init__(self, vae, unet, device="cuda", steps: int = 50):
        self.vae, self.unet, self.device = vae, unet, device
        self.sched = DDIMScheduler.from_pretrained(SD_ID, subfolder="scheduler")
        self.sched.set_timesteps(steps)
        self.ctx = get_empty_text_embedding(device)

    @torch.no_grad()
    def render_slice(self, prev_img: torch.Tensor, cond: torch.Tensor, seed: int | None = None,
                     init_lat: torch.Tensor | None = None):
        """prev_img (1,1,896,512) [-1,1]; cond (1,1,112,64) [0,1] -> rendered slice (1,1,896,512).

        init_lat: optional starting latent noise (1,4,112,64). generate.py passes a depth-correlated
        noise sequence here so adjacent B-scans share texture -> smooth 3D volume. If None, fresh
        per-slice noise is drawn from `seed` (independent slices -> flickery; only for QC/debug).
        The denoising loop runs under fp16 autocast (UNet dominates cost); VAE encode/decode stay
        fp32 (SD's VAE is NaN-prone in pure fp16).
        """
        prev_lat = encode(self.vae, prev_img.to(self.device))      # fp32
        if init_lat is None:
            g = torch.Generator(self.device).manual_seed(seed) if seed is not None else None
            init_lat = torch.randn((1, BASE_LATENT_CH, prev_lat.shape[2], prev_lat.shape[3]),
                                   device=self.device, generator=g)
        lat = init_lat.to(self.device)
        cond = cond.to(self.device)
        with torch.autocast(self.device, dtype=torch.float16):
            for t in self.sched.timesteps:
                model_in = torch.cat([lat, prev_lat, cond], dim=1)
                eps = self.unet(model_in, t, encoder_hidden_states=self.ctx).sample
                lat = self.sched.step(eps.float(), t, lat).prev_sample   # keep latent trajectory fp32
        return decode(self.vae, lat)
