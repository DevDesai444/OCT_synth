"""
Data loading + preprocessing for the synthetic-HRF OCT pipeline.

Real data: 2 volumes (098 OS, OD), each 500 x 900 x 500 uint16 images (500 B-scans
of 900 x 500, 16-bit log) + matching binary uint8 masks (0/255), HRF extremely sparse.

This module:
  - loads the tif volumes,
  - canonicalises each B-scan to a VAE-friendly 896 x 512 (H x W) frame (center-crop
    H 900->896, reflect-pad W 500->512) with an exact inverse for export,
  - normalises images uint16 -> [-1, 1],
  - builds autoregressive (current slice, previous slice, HRF-mask condition) triplets
    for the Stage-2 renderer,
  - applies depth-order-preserving augmentation (the 2.5D model must keep slice order).

Pixel tensors come out here; VAE encoding happens in the training loop so the frozen
VAE can live on GPU and augmentation can stay on-the-fly (only ~1000 real slices).
"""
from __future__ import annotations
import os
import glob
from dataclasses import dataclass
from typing import Optional

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# Canonical B-scan frame fed to the VAE (divisible by 8).
TARGET_H = 896          # axial  (native 900, center-crop 4 rows)
TARGET_W = 512          # lateral (native 500, reflect-pad 6 px each side)
NATIVE_H = 900
NATIVE_W = 500
UINT16_MAX = 65535.0
VAE_DOWN = 8            # SD VAE spatial downsample factor
LATENT_H = TARGET_H // VAE_DOWN   # 112
LATENT_W = TARGET_W // VAE_DOWN   # 64


# ----------------------------------------------------------------------------- #
# Geometric canonicalisation (invertible) + intensity normalisation
# ----------------------------------------------------------------------------- #
def to_frame(bscan: np.ndarray) -> np.ndarray:
    """900x500 -> 896x512. Center-crop H, reflect-pad W. Returns float frame (same dtype values)."""
    assert bscan.shape == (NATIVE_H, NATIVE_W), f"unexpected B-scan {bscan.shape}"
    top = (NATIVE_H - TARGET_H) // 2            # 2
    cropped = bscan[top:top + TARGET_H, :]      # 896 x 500
    pad = (TARGET_W - NATIVE_W) // 2            # 6
    framed = np.pad(cropped, ((0, 0), (pad, TARGET_W - NATIVE_W - pad)), mode="reflect")
    return framed                               # 896 x 512


def from_frame(frame: np.ndarray) -> np.ndarray:
    """896x512 -> 900x500 (inverse of to_frame). Cropped axial rows are restored by edge-pad."""
    pad = (TARGET_W - NATIVE_W) // 2
    unpadded = frame[:, pad:pad + NATIVE_W]     # 896 x 500
    top = (NATIVE_H - TARGET_H) // 2            # 2
    out = np.pad(unpadded, ((top, NATIVE_H - TARGET_H - top), (0, 0)), mode="edge")
    return out                                   # 900 x 500


def norm_img(frame_u16: np.ndarray) -> np.ndarray:
    """uint16 [0,65535] -> float32 [-1,1]."""
    return (frame_u16.astype(np.float32) / UINT16_MAX) * 2.0 - 1.0


def denorm_img(x: np.ndarray) -> np.ndarray:
    """float [-1,1] -> uint16 [0,65535]."""
    x = np.clip((x + 1.0) * 0.5, 0.0, 1.0)
    return np.round(x * UINT16_MAX).astype(np.uint16)


def mask_to_cond(mask_frame: np.ndarray) -> np.ndarray:
    """Binary 896x512 mask -> 112x64 [0,1] condition via MAX pooling (keeps tiny foci alive)."""
    m = torch.from_numpy((mask_frame > 0).astype(np.float32))[None, None]
    cond = F.adaptive_max_pool2d(m, (LATENT_H, LATENT_W))[0, 0].numpy()
    return cond


# ----------------------------------------------------------------------------- #
# Volume discovery / loading
# ----------------------------------------------------------------------------- #
def find_volumes(data_root: str) -> list[dict]:
    """Return [{'eye':..,'img':path,'mask':path}, ...] by pairing images/ and labels/."""
    imgs = sorted(glob.glob(os.path.join(data_root, "images", "*.tif")))
    vols = []
    for ip in imgs:
        base = os.path.basename(ip).replace(".tif", "")          # e.g. 098OD-2_16bit_log
        mpath = os.path.join(data_root, "labels", f"Mask_merged_{base}.tif")
        if not os.path.exists(mpath):
            # tolerate confidential naming
            cands = glob.glob(os.path.join(data_root, "labels", f"*{base}*.tif"))
            mpath = cands[0] if cands else None
        vols.append({"eye": base, "img": ip, "mask": mpath})
    return vols


def load_volume(path: str) -> np.ndarray:
    return tifffile.imread(path)


# ----------------------------------------------------------------------------- #
# Autoregressive triplet dataset for Stage 2
# ----------------------------------------------------------------------------- #
@dataclass
class AugCfg:
    hflip: bool = True              # lateral mirror (anatomically valid)
    max_rot_deg: float = 3.0        # tiny rotation
    intensity_jitter: float = 0.05  # +/- scale on normalised image
    lateral_shift: int = 12         # px roll along width
    prev_dropout: float = 0.1       # sometimes zero the prev slice (robust seeding at slice 0)


class BScanTripletDataset(Dataset):
    """
    Yields dict:
        cur   : (1, 896, 512) float32 in [-1,1]   -- target B-scan
        prev  : (1, 896, 512) float32 in [-1,1]   -- previous B-scan (depth-1), zeros at slice 0
        cond  : (1, 112, 64)  float32 in [0,1]     -- HRF mask condition at latent resolution
        mask  : (1, 896, 512) float32 {0,1}        -- full-res mask (QC / optional pixel loss)
    One augmentation is sampled consistently across cur/prev/mask so depth order is preserved.
    """
    def __init__(self, volumes: list[dict], aug: Optional[AugCfg] = AugCfg(), slice_axis: int = 0):
        self.aug = aug
        self.index = []          # (vol_i, slice_i)
        self.imgs, self.masks = [], []
        for vi, v in enumerate(volumes):
            img = load_volume(v["img"])
            msk = load_volume(v["mask"]) if v["mask"] else np.zeros_like(img, dtype=np.uint8)
            assert img.shape == msk.shape, f"shape mismatch {v['eye']}"
            self.imgs.append(img)
            self.masks.append(msk)
            for si in range(img.shape[slice_axis]):
                self.index.append((vi, si))
        self.slice_axis = slice_axis

    def __len__(self):
        return len(self.index)

    def _slice(self, arr, vi, si):
        return np.take(arr, si, axis=self.slice_axis)

    def _apply_aug(self, cur, prev, mask, params):
        hflip, rot, jit, shift, drop = params
        if hflip:
            cur, prev, mask = cur[:, ::-1], prev[:, ::-1], mask[:, ::-1]
        if shift:
            cur = np.roll(cur, shift, axis=1); prev = np.roll(prev, shift, axis=1); mask = np.roll(mask, shift, axis=1)
        if abs(rot) > 1e-3:
            from scipy.ndimage import rotate
            cur = rotate(cur, rot, reshape=False, order=1, mode="reflect")
            prev = rotate(prev, rot, reshape=False, order=1, mode="reflect")
            mask = rotate(mask.astype(np.float32), rot, reshape=False, order=0, mode="constant")
        cur = np.clip(cur * (1.0 + jit), -1.0, 1.0)
        prev = np.clip(prev * (1.0 + jit), -1.0, 1.0)
        if drop:
            prev = np.zeros_like(prev)
        return cur, prev, (mask > 0.5).astype(np.float32)

    def __getitem__(self, idx):
        vi, si = self.index[idx]
        cur_u16 = to_frame(self._slice(self.imgs[vi], vi, si))
        prev_si = max(si - 1, 0)
        prev_u16 = to_frame(self._slice(self.imgs[vi], vi, prev_si))
        mask_bin = to_frame(self._slice(self.masks[vi], vi, si))

        cur = norm_img(cur_u16)
        prev = norm_img(prev_u16) if si > 0 else np.zeros_like(cur)
        mask = (mask_bin > 0).astype(np.float32)

        if self.aug is not None:
            params = (
                self.aug.hflip and (np.random.rand() < 0.5),
                np.random.uniform(-self.aug.max_rot_deg, self.aug.max_rot_deg),
                np.random.uniform(-self.aug.intensity_jitter, self.aug.intensity_jitter),
                int(np.random.randint(-self.aug.lateral_shift, self.aug.lateral_shift + 1)),
                (np.random.rand() < self.aug.prev_dropout),
            )
            cur, prev, mask = self._apply_aug(cur, prev, mask, params)

        cond = mask_to_cond(mask)
        return {
            "cur":  torch.from_numpy(np.ascontiguousarray(cur))[None].float(),
            "prev": torch.from_numpy(np.ascontiguousarray(prev))[None].float(),
            "cond": torch.from_numpy(np.ascontiguousarray(cond))[None].float(),
            "mask": torch.from_numpy(np.ascontiguousarray(mask))[None].float(),
        }


def hrf_statistics(volumes: list[dict], slice_axis: int = 0) -> dict:
    """Summarise real HRF (for Stage-1 priors + validation targets)."""
    from scipy import ndimage
    stats = {"per_volume": [], "foci_sizes": [], "slice_prevalence": []}
    for v in volumes:
        if not v["mask"]:
            continue
        m = load_volume(v["mask"]) > 0
        lbl, n = ndimage.label(m)
        sizes = ndimage.sum(m, lbl, index=np.arange(1, n + 1)).astype(int).tolist()
        pres = [int(np.take(m, i, axis=slice_axis).sum() > 0) for i in range(m.shape[slice_axis])]
        stats["per_volume"].append({"eye": v["eye"], "n_foci": int(n),
                                    "nonzero_voxels": int(m.sum()),
                                    "slices_with_hrf": int(sum(pres))})
        stats["foci_sizes"].extend(sizes)
        stats["slice_prevalence"].append(float(np.mean(pres)))
    return stats
