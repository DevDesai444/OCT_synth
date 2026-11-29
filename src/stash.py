"""
Durable preservation to a PRIVATE Kaggle dataset.

crce Colab has no Drive and /content is wiped on idle-timeout (we lost a trained checkpoint + a
rendered eye that way once). So: push checkpoints DURING training and each eye the moment it is
written -- never a post-hoc stash. Datasets are created PRIVATE (synthetic data + weights stay
confidential, consistent with the rest of the project).

Auth: needs KAGGLE_USERNAME / KAGGLE_KEY in env (loaded from Colab Secrets). No-op with a warning
if the kaggle CLI or creds are missing, so a preservation hiccup never kills a training run.
"""
from __future__ import annotations
import json
import os
import shutil
import subprocess


def _have_kaggle() -> bool:
    if shutil.which("kaggle") is None:
        print("[stash] kaggle CLI not found -- skipping push", flush=True)
        return False
    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        print("[stash] KAGGLE_USERNAME/KAGGLE_KEY not set -- skipping push", flush=True)
        return False
    return True


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    print("[stash] +", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout[-1500:], flush=True)
    if r.returncode != 0 and r.stderr:
        print("[stash] STDERR:", r.stderr[-1500:], flush=True)
    return r


def push_dir_to_kaggle(local_dir: str, slug: str, title: str | None = None) -> bool:
    """Create (first time) or version (thereafter) a PRIVATE Kaggle dataset from local_dir.

    slug = 'owner/dataset-name' (lowercase, hyphens). Returns True on success, False otherwise --
    callers treat a False as "not preserved yet", never as fatal.
    """
    if not _have_kaggle():
        return False
    os.makedirs(local_dir, exist_ok=True)
    title = (title or slug.split("/")[-1])[:50]
    meta = {"title": title, "id": slug, "licenses": [{"name": "CC0-1.0"}]}
    with open(os.path.join(local_dir, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f)
    status = subprocess.run(["kaggle", "datasets", "status", slug],
                            capture_output=True, text=True)
    blob = (status.stdout + status.stderr).lower()
    exists = status.returncode == 0 and "not found" not in blob and "404" not in blob
    if exists:
        r = _run(["kaggle", "datasets", "version", "-p", local_dir,
                  "-m", f"update {title}", "--dir-mode", "zip"])
    else:
        # `create` makes the dataset PRIVATE by default
        r = _run(["kaggle", "datasets", "create", "-p", local_dir, "--dir-mode", "zip"])
    ok = r.returncode == 0
    print(f"[stash] {'OK' if ok else 'FAILED'} -> {slug}", flush=True)
    return ok


def stash_checkpoint(ckpt_path: str, slug: str, staging: str = "/content/_ckpt_stash") -> bool:
    """Push a single checkpoint file as the whole (small) dataset -- call at each save point."""
    if not os.path.exists(ckpt_path):
        return False
    os.makedirs(staging, exist_ok=True)
    dst = os.path.join(staging, os.path.basename(ckpt_path))
    if os.path.abspath(ckpt_path) != os.path.abspath(dst):
        shutil.copy(ckpt_path, dst)
    return push_dir_to_kaggle(staging, slug, title=slug.split("/")[-1])
