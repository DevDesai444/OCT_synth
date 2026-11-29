"""
Validation suite - the gate that decides whether the synthetic data is worth anything.

  1. qc_render_vs_real : visual montage, rendered vs real B-scans (coherence + foci sanity).
  2. memorization_check: nearest-neighbour SSIM of synthetic slices to the 1000 real B-scans.
                         High (~1.0) => reproducing patient 098, not synthesising.
  3. hrf_realism       : foci size/count distributions, synthetic vs real.
  4. coherence         : mean slice-to-slice SSIM of a volume (flicker => incoherent 3D).
  5. full_report       : aggregates 2-4 into JSON.
  6. export_for_lopo   : stage synthetic eyes for the EXISTING MedSAM2 leave-one-patient-out
                         harness (the decisive real-held-out test); MedSAM2 is not reimplemented here.

NOTE: downstream LOPO uses REAL held-out data only; never evaluate on synthetic-mixed sets
(that reproduces the earlier frozen-branch "no collapse" artifact).
"""
from __future__ import annotations
import os
import glob
import json
import numpy as np
import tifffile
from skimage.metrics import structural_similarity as ssim
from scipy import ndimage

from . import data as D


# ----------------------------------------------------------------------------- #
def qc_render_vs_real(renderer, ds, n=6, out="/content/qc_stage2.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    idxs = np.random.choice(len(ds), n, replace=False)
    fig, ax = plt.subplots(n, 3, figsize=(9, 3 * n))
    for r, i in enumerate(idxs):
        b = ds[int(i)]
        with torch.no_grad():
            rendered = renderer.render_slice(b["prev"][None].to(renderer.device),
                                             b["cond"][None].to(renderer.device), seed=0)
        real = b["cur"][0].numpy(); gen = rendered[0, 0].cpu().numpy(); msk = b["mask"][0].numpy()
        for c, (title, im) in enumerate([("real", real), ("rendered", gen), ("mask", msk)]):
            ax[r, c].imshow(im, cmap="gray"); ax[r, c].set_title(title); ax[r, c].axis("off")
    plt.tight_layout(); plt.savefig(out, dpi=90); plt.close()
    print("[qc] wrote", out)
    return out


def _slices_from_volume(vol, k=24, axis=0):
    idx = np.linspace(0, vol.shape[axis] - 1, k).astype(int)
    return [np.take(vol, i, axis=axis) for i in idx]


def memorization_check(synth_dir, vols, k_per_vol=24):
    """Max SSIM of sampled synthetic slices to the real B-scan bank. ~1.0 => memorised."""
    real_bank = []
    for v in vols:
        img = D.load_volume(v["img"])
        real_bank += [D.norm_img(D.to_frame(s)) for s in _slices_from_volume(img, 40)]
    real_bank = np.stack(real_bank)
    worst = 0.0; vals = []
    for ip in sorted(glob.glob(os.path.join(synth_dir, "synth_eye_*_16bit.tif"))):
        sv = D.load_volume(ip)
        for s in _slices_from_volume(sv, k_per_vol):
            sn = D.norm_img(D.to_frame(s))
            best = max(ssim(sn, r, data_range=2.0) for r in real_bank)
            vals.append(best); worst = max(worst, best)
    return {"mean_nn_ssim": round(float(np.mean(vals)), 3) if vals else None,
            "max_nn_ssim": round(float(worst), 3),
            "verdict": "OK" if worst < 0.97 else "WARNING: near-duplicate of real data"}


def hrf_realism(synth_dir, vols):
    def foci_stats(mask):
        lbl, n = ndimage.label(mask > 0)
        sizes = ndimage.sum(mask > 0, lbl, index=np.arange(1, n + 1)) if n else np.array([])
        return n, sizes
    real_n, real_sizes = [], []
    for v in vols:
        if v["mask"]:
            n, s = foci_stats(D.load_volume(v["mask"])); real_n.append(n); real_sizes += s.tolist()
    syn_n, syn_sizes = [], []
    for mp in sorted(glob.glob(os.path.join(synth_dir, "synth_mask_*.tif"))):
        n, s = foci_stats(D.load_volume(mp)); syn_n.append(n); syn_sizes += s.tolist()
    def summ(a): a = np.array(a); return {} if a.size == 0 else {
        "mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2),
        "p95": round(float(np.percentile(a, 95)), 2)}
    return {"real_count": summ(real_n), "synth_count": summ(syn_n),
            "real_foci_size": summ(real_sizes), "synth_foci_size": summ(syn_sizes)}


def coherence(volume, k=50):
    """Mean SSIM between adjacent slices (higher = smoother depth; compare to real)."""
    idx = np.linspace(0, volume.shape[0] - 2, k).astype(int)
    vals = [ssim(D.norm_img(D.to_frame(volume[i])), D.norm_img(D.to_frame(volume[i + 1])),
                 data_range=2.0) for i in idx]
    return round(float(np.mean(vals)), 3)


def full_report(synth_dir, vols, out="/content/validation.json"):
    rep = {"memorization": memorization_check(synth_dir, vols),
           "hrf_realism": hrf_realism(synth_dir, vols)}
    # coherence: synthetic vs real reference
    syn = sorted(glob.glob(os.path.join(synth_dir, "synth_eye_*_16bit.tif")))
    rep["coherence_synth"] = [coherence(D.load_volume(p)) for p in syn[:3]]
    rep["coherence_real"] = [coherence(D.load_volume(v["img"])) for v in vols]
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    return rep


def export_for_lopo(synth_dir, out_dir="/content/lopo_pack"):
    """Stage synthetic image/mask .tif pairs in images/ + labels/ for the MedSAM2 LOPO harness."""
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)
    import shutil
    for ip in sorted(glob.glob(os.path.join(synth_dir, "synth_eye_*_16bit.tif"))):
        k = os.path.basename(ip).split("_")[2]
        shutil.copy(ip, os.path.join(out_dir, "images", f"synth{k}_16bit_log.tif"))
        mp = ip.replace("synth_eye_", "synth_mask_").replace("_16bit", "").replace(f"_{k}", f"_{k}")
        mp = os.path.join(synth_dir, f"synth_mask_{k}.tif")
        if os.path.exists(mp):
            shutil.copy(mp, os.path.join(out_dir, "labels", f"Mask_merged_synth{k}_16bit_log.tif"))
    print("[lopo] staged ->", out_dir)
    return out_dir
