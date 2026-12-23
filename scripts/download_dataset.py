"""
Download the BhashaSetu-2 dataset (all splits) and the COMET model to the local HuggingFace cache.

Run this once on a node with internet access (e.g. login node) before
launching training jobs on compute nodes with HF_DATASETS_OFFLINE=1.

Usage:
  uv run scripts/download_dataset.py
"""

import sys

if __name__ != "__main__":
    sys.exit(0)

import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lcm_scripts.device_utils import report_cpu_only

from dotenv import load_dotenv

load_dotenv()

from datasets import load_dataset

repo_id = "ParamTh/BhashaSetu-2"
hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

report_cpu_only("dataset download, no model involved")
print(f"Downloading {repo_id} to {hf_home} ...")
# All three splits: dev and test are the official human-translated
# validation/test sets, which every MT step loads.
for split in ("train", "validation", "test"):
    ds = load_dataset(repo_id, split=split)
    print(f"  {split}: {len(ds)} rows")

# COMET-22 is fetched from the Hub on first use; compute nodes are offline.
comet = os.environ.get("COMET_MODEL", "Unbabel/wmt22-comet-da")
try:
    from huggingface_hub import snapshot_download

    snapshot_download(comet)
    print(f"  cached {comet}")
except Exception as e:  # COMET is optional; scoring reports NaN without it
    print(f"  could not cache {comet}: {e}")
print(f"Done. Cached at: {hf_home}")
