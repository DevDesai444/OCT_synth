"""
Stage 1 - AI HRF-layout generator (invents WHERE and WHAT the foci are).

Constraint: only 2 real masks exist, so a full-volume 3D diffusion would memorise them.
We therefore learn at the level where there IS signal -- the hundreds of individual foci:

  (a) FociShapeDiffusion: a compact 3D DDPM trained on fixed-size foci patches cropped from
      the real masks. It GENERATES NOVEL foci shapes (not copies of real pixels).
  (b) Spatial/count prior: KDE over real foci centroids (normalised coords) + empirical
      count and per-depth-prevalence distributions, sampled to decide how many foci and where.
  (c) compose(): drop generated novel shapes at sampled positions -> a novel sparse 3D mask.

No real image pixels are ever copied (that is Stage-2's job, fully synthesised). The foci
morphology is diffusion-generated; only the spatial layout is sampled from a learned prior.
novelty_report() guards against the shape model memorising real foci.
"""
from __future__ import annotations
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from . import data as D

PATCH = 24                      # foci patch cube side (covers real foci; max real focus ~ hundreds vox)
VOL_SHAPE = (500, 900, 500)     # (slices, H, W) full mask volume


# ----------------------------------------------------------------------------- #
# Foci extraction -> training patches + spatial statistics
# ----------------------------------------------------------------------------- #
def extract_foci(volumes: list[dict]):
    """Return (patches[N,PATCH^3] float {0,1}, centroids_norm[N,3], sizes[N], per-vol prevalence)."""
    patches, centroids, sizes, prevalence, counts = [], [], [], [], []
    half = PATCH // 2
    for v in volumes:
        if not v["mask"]:
            continue
        m = D.load_volume(v["mask"]) > 0
        lbl, n = ndimage.label(m)
        counts.append(n)
        coms = ndimage.center_of_mass(m, lbl, index=np.arange(1, n + 1))
        szs = ndimage.sum(m, lbl, index=np.arange(1, n + 1))
        pres = [float(m[i].sum() > 0) for i in range(m.shape[0])]
        prevalence.append(pres)
        for (cz, cy, cx), s in zip(coms, szs):
            z, y, x = int(round(cz)), int(round(cy)), int(round(cx))
            z0, y0, x0 = np.clip([z-half, y-half, x-half], 0, None)
            patch = m[z0:z0+PATCH, y0:y0+PATCH, x0:x0+PATCH].astype(np.float32)
            pp = np.zeros((PATCH, PATCH, PATCH), np.float32)
            pp[:patch.shape[0], :patch.shape[1], :patch.shape[2]] = patch
            patches.append(pp)
            centroids.append([cz/m.shape[0], cy/m.shape[1], cx/m.shape[2]])
            sizes.append(float(s))
    return (np.stack(patches), np.array(centroids), np.array(sizes),
            np.array(prevalence), np.array(counts))


# ----------------------------------------------------------------------------- #
# Compact 3D DDPM for novel foci morphology
# ----------------------------------------------------------------------------- #
class Tiny3DUNet(nn.Module):
    def __init__(self, ch=32, tdim=64):
        super().__init__()
        self.tproj = nn.Sequential(nn.Linear(1, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.in_conv = nn.Conv3d(1, ch, 3, padding=1)
        self.d1 = nn.Conv3d(ch, ch*2, 4, stride=2, padding=1)
        self.d2 = nn.Conv3d(ch*2, ch*4, 4, stride=2, padding=1)
        self.mid = nn.Conv3d(ch*4, ch*4, 3, padding=1)
        self.u2 = nn.ConvTranspose3d(ch*4, ch*2, 4, stride=2, padding=1)
        self.u1 = nn.ConvTranspose3d(ch*4, ch, 4, stride=2, padding=1)
        self.out = nn.Conv3d(ch*2, 1, 3, padding=1)
        self.temb = nn.Linear(tdim, ch*4)
        self.act = nn.SiLU()

    def forward(self, x, t):
        te = self.tproj(t.float().view(-1, 1))
        h0 = self.act(self.in_conv(x))
        h1 = self.act(self.d1(h0))
        h2 = self.act(self.d2(h1))
        h2 = self.act(self.mid(h2) + self.temb(te).view(-1, h2.shape[1], 1, 1, 1))
        u = self.act(self.u2(h2))
        u = self.act(self.u1(torch.cat([u, h1], 1)))
        return self.out(torch.cat([u, h0], 1))


@dataclass
class LayoutCfg:
    epochs: int = 2000
    lr: float = 2e-4
    batch_size: int = 32
    timesteps: int = 1000
    out_dir: str = "/content/ckpts_stage1"


def _betas(T): return torch.linspace(1e-4, 0.02, T)


def train_layout(volumes, device="cuda", out_dir="/content/ckpts_stage1", cfg: LayoutCfg = None):
    cfg = cfg or LayoutCfg(out_dir=out_dir)
    os.makedirs(cfg.out_dir, exist_ok=True)
    patches, centroids, sizes, prevalence, counts = extract_foci(volumes)
    print(f"[stage1] {len(patches)} real foci extracted; count/vol={counts.tolist()}")
    X = torch.from_numpy(patches)[:, None].float().to(device) * 2 - 1    # [-1,1]
    beta = _betas(cfg.timesteps).to(device); alpha = 1 - beta
    abar = torch.cumprod(alpha, 0)
    net = Tiny3DUNet().to(device); opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
    for ep in range(cfg.epochs):
        idx = torch.randint(0, X.shape[0], (min(cfg.batch_size, X.shape[0]),), device=device)
        x0 = X[idx]; t = torch.randint(0, cfg.timesteps, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        a = abar[t].view(-1, 1, 1, 1, 1)
        xt = a.sqrt()*x0 + (1-a).sqrt()*noise
        pred = net(xt, t)
        loss = F.mse_loss(pred, noise)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 200 == 0:
            print(f"[stage1] ep {ep} loss {loss.item():.4f}", flush=True)
    torch.save({"net": net.state_dict()}, os.path.join(cfg.out_dir, "foci_ddpm.pt"))
    # bundle the sampled priors with the model for sampling/compose
    return {"net": net, "device": device, "beta": beta, "abar": abar, "timesteps": cfg.timesteps,
            "centroids": centroids, "sizes": sizes, "prevalence": prevalence, "counts": counts,
            "real_patches": patches}


@torch.no_grad()
def _sample_shapes(model, k):
    net, beta, abar, T, device = (model["net"], model["beta"], model["abar"],
                                  model["timesteps"], model["device"])
    alpha = 1 - beta
    x = torch.randn(k, 1, PATCH, PATCH, PATCH, device=device)
    for t in reversed(range(T)):
        tt = torch.full((k,), t, device=device)
        eps = net(x, tt)
        a, ab = alpha[t], abar[t]
        mean = (x - (1-a)/(1-ab).sqrt()*eps) / a.sqrt()
        x = mean + (beta[t].sqrt()*torch.randn_like(x) if t > 0 else 0)
    return (x.clamp(-1, 1).cpu().numpy()[:, 0] > 0).astype(np.uint8)   # binarise


def sample_layouts(model, n=10, seed=0):
    """Generate n NOVEL full-resolution 3D HRF masks from generated shapes + learned spatial prior."""
    rng = np.random.default_rng(seed)
    counts, centroids, prevalence = model["counts"], model["centroids"], model["prevalence"]
    cmin, cmax = int(counts.min()), int(counts.max())
    out = []
    for _ in range(n):
        n_foci = int(rng.integers(cmin, cmax + 1))
        shapes = _sample_shapes(model, n_foci)               # novel generated foci
        # positions: perturb real centroids (KDE-lite) to keep anatomically plausible depth/band
        base = centroids[rng.integers(0, len(centroids), size=n_foci)]
        jitter = rng.normal(0, 0.03, size=base.shape)
        pos = np.clip(base + jitter, 0, 0.999)
        mask = np.zeros(VOL_SHAPE, np.uint8)
        half = PATCH // 2
        for (fz, fy, fx), sh in zip(pos, shapes):
            z = int(fz*VOL_SHAPE[0]); y = int(fy*VOL_SHAPE[1]); x = int(fx*VOL_SHAPE[2])
            z0, y0, x0 = z-half, y-half, x-half
            zs, ys, xs = max(z0,0), max(y0,0), max(x0,0)
            ze, ye, xe = min(z0+PATCH,VOL_SHAPE[0]), min(y0+PATCH,VOL_SHAPE[1]), min(x0+PATCH,VOL_SHAPE[2])
            sub = sh[zs-z0:ze-z0, ys-y0:ye-y0, xs-x0:xe-x0]
            mask[zs:ze, ys:ye, xs:xe] = np.maximum(mask[zs:ze, ys:ye, xs:xe], sub*255)
        out.append(mask)
    return out


def novelty_report(sampled_masks, volumes):
    """Guard against memorisation: generated-foci IoU to nearest REAL focus should be < ~0.9."""
    real_patches, *_ = extract_foci(volumes)
    real = (real_patches > 0).reshape(len(real_patches), -1)
    from scipy import ndimage as ndi
    worst = 0.0; checked = 0
    for m in sampled_masks:
        lbl, n = ndi.label(m > 0)
        half = PATCH // 2
        coms = ndi.center_of_mass(m > 0, lbl, index=np.arange(1, n + 1))
        for cz, cy, cx in coms:
            z, y, x = int(cz), int(cy), int(cx)
            p = (m[z-half:z+half, y-half:y+half, x-half:x+half] > 0).astype(np.uint8)
            if p.shape != (PATCH, PATCH, PATCH):
                continue
            pf = p.reshape(1, -1).astype(bool)
            inter = (pf & real).sum(1); union = (pf | real).sum(1).clip(1)
            iou = float((inter/union).max()); worst = max(worst, iou); checked += 1
    return {"foci_checked": checked, "max_iou_to_real": round(worst, 3),
            "verdict": "OK (novel)" if worst < 0.9 else "WARNING: possible memorisation"}
