"""
Generate synthetic eyes: autoregressive volume rendering -> 3D .tif (image + mask).

Given a Stage-1 3D HRF mask, sweep B-scans 0 -> N-1. Each slice is rendered by the Stage-2
ConditionalRenderer, conditioned on (previous rendered slice, mask cross-section). Slice 0 is
seeded with a zero previous slice. Output: uint16 image volume + uint8 mask volume, both .tif,
restored to native 500 x 900 x 500 geometry. One eye per mask.
"""
from __future__ import annotations
import os
import numpy as np
import tifffile
import torch

from . import data as D


@torch.no_grad()
def render_volume(renderer, mask_vol: np.ndarray, device="cuda", seed: int = 0,
                  noise_alpha: float = 0.7, denoise_prev: int = 3, anchor_every: int = 0) -> np.ndarray:
    """mask_vol (500,900,500) uint8 {0,255} -> image volume (500,900,500) uint16.

    Depth coherence: adjacent B-scans are seeded from a DEPTH-CORRELATED latent-noise sequence
    (AR(1): z_i = a*z_{i-1} + sqrt(1-a^2)*eps_i). Each z_i stays marginally N(0,I) (a valid diffusion
    start) but neighbours share most of their noise -> texture evolves smoothly instead of flickering.
    noise_alpha in [0,1): 0 = independent slices (old behaviour), ->1 = maximally smooth depth.
    """
    n_slices = mask_vol.shape[0]
    out = np.empty(mask_vol.shape, dtype=np.uint16)  # (500,900,500)
    prev_frame = torch.zeros((1, 1, D.TARGET_H, D.TARGET_W), device=device)   # frame space [-1,1]
    g = torch.Generator(device).manual_seed(seed)
    z = torch.randn((1, 4, D.LATENT_H, D.LATENT_W), device=device, generator=g)   # z_0
    a = float(noise_alpha)
    for i in range(n_slices):
        if i > 0:
            eps = torch.randn((1, 4, D.LATENT_H, D.LATENT_W), device=device, generator=g)
            z = a * z + (1.0 - a * a) ** 0.5 * eps                 # correlated, still ~N(0,I)
        mask_frame = D.to_frame(mask_vol[i])
        cond = torch.from_numpy(D.mask_to_cond(mask_frame))[None, None].float()
        rendered = renderer.render_slice(prev_frame, cond, init_lat=z)          # (1,1,896,512) [-1,1]
        frame_np = rendered[0, 0].cpu().numpy()
        # FIX (autoregressive speckle-feedback collapse): feeding each slice's own raw output back as the
        # prev-context for 500 steps lets high-frequency speckle compound, and past a seed-dependent tipping
        # point (~slice 250-350) the volume leaves the manifold and collapses to noise in the back half --
        # the "strand"/noise seen in ~half the eyes. We de-speckle the FED-BACK context each step (median
        # size=denoise_prev) so speckle can't amplify; the SAVED slice stays unfiltered (full detail), and
        # depth coherence is preserved. anchor_every>0 additionally resets context to zero periodically
        # (optional backstop). Verified on eye000/seed0: last-20 contrast std 0.183 (raw) -> 0.237 (fixed).
        if anchor_every and i > 0 and i % anchor_every == 0:
            prev_frame = torch.zeros_like(prev_frame)
        elif denoise_prev:
            from scipy.ndimage import median_filter
            prev_frame = torch.from_numpy(
                median_filter(frame_np, size=denoise_prev))[None, None].to(device).float()
        else:
            prev_frame = rendered.detach()
        out[i] = D.denorm_img(D.from_frame(frame_np))                          # back to 900x500 uint16
    return out


def generate_dataset(renderer, sampled_masks, out_dir="/content/synth_eyes", n=None,
                     device="cuda", start_seed=0, noise_alpha=0.7, stash_fn=None):
    """Render eyes -> .tif pairs. stash_fn(ip, mp), if given, runs right after each eye is written
    (push to durable storage immediately -- /content is ephemeral, don't wait until the end)."""
    os.makedirs(out_dir, exist_ok=True)
    masks = sampled_masks if n is None else sampled_masks[:n]
    paths = []
    for k, m in enumerate(masks):
        img = render_volume(renderer, m, device=device, seed=start_seed + 1000 * k,
                            noise_alpha=noise_alpha)
        ip = os.path.join(out_dir, f"synth_eye_{k:03d}_16bit.tif")
        mp = os.path.join(out_dir, f"synth_mask_{k:03d}.tif")
        tifffile.imwrite(ip, img)                    # (500,900,500) uint16
        tifffile.imwrite(mp, m.astype(np.uint8))     # (500,900,500) uint8 {0,255}
        paths.append((ip, mp))
        print(f"[generate] wrote {ip}  foci_voxels={int((m>0).sum())}", flush=True)
        if stash_fn is not None:
            try:
                stash_fn(ip, mp)
            except Exception as e:
                print(f"[generate] stash_fn failed (continuing): {e}", flush=True)
    return paths
