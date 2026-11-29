# OCT Synthetic HRF Eyes

AI-generated synthetic 3D OCT volumes with hyper-reflective foci (HRF), to enlarge a
data-bound HRF-segmentation project (only 1 real patient: 098 OD + OS).

**Each synthetic sample = one eye = a `.tif` image volume (`500×900×500` uint16) + a matching
`.tif` HRF mask (uint8 0/255).** Foci are AI-generated (not copy-pasted); masks are correct by
construction. One eye at a time, no OS/OD relationship modeled.

## Pipeline (two stages)
- **Stage 1 — `stage1_layout.py`**: a compact 3D DDPM learns foci *morphology* from the hundreds
  of real foci and generates **novel** foci shapes; a learned spatial/count prior places them →
  novel sparse 3D HRF masks. `novelty_report()` guards against memorization.
- **Stage 2 — `stage2_render.py`**: Stable Diffusion v1.5 (frozen VAE + **fully fine-tuned** UNet,
  no LoRA), widened to condition each B-scan on `[prev-slice latent | HRF-mask]`. The prev-slice
  conditioning is the **trained** 2.5D depth-coherence mechanism.
- **`generate.py`**: autoregressive slice-by-slice volume rendering → 3D `.tif` (image + mask).
- **`validate.py`**: memorization (NN-SSIM), HRF realism, 3D coherence, and `export_for_lopo()`
  to feed the existing MedSAM2 **leave-one-patient-out** test — the decisive metric, on **real
  held-out data only**.

## Run (Colab A100, account `crce.9580.ce@gmail.com`)
Open `notebooks/OCT_Synth_Colab.ipynb` → A100 runtime → set Kaggle Secrets
(`KAGGLE_USERNAME`, `KAGGLE_KEY`) → run cells top to bottom. Data pulls from private Kaggle
`devdesai444/oct-hrf-data2`. No Drive on `crce`: checkpoints/outputs save to `/content` and are
downloaded or pushed link-only to private Kaggle.

## Honest scope
Generative models cannot invent a *new patient* from one patient. These volumes are
augmentation/regularization; value is proven only by a downstream LOPO gain on real held-out
data, never by image realism alone.
