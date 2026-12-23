#!/bin/bash
#SBATCH -J blt-lcm-pipeline
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --partition=a100-galvani
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Runs scripts/auto_setup.sh (the full ACL pipeline) as one Slurm job.
# The driver keeps per-step markers and every step resumes from its own
# checkpoint, so a job that hits its time limit is simply resubmitted.
#
# Usage, from the repo root on the login node:
#   1. Download data once (compute nodes have no internet):
#        uv run scripts/download_dataset.py
#   2. Smoke test -- entropy model + BLT concept space only. Check the log:
#      reconstruction chrF++ must clear 50 and cross-lingual chrF++ must be
#      well above ~9 (the collapsed v1 value) before you launch the rest.
#        scripts/sbatch.sh scripts/submit_pipeline.sh 'entropy'
#        scripts/sbatch.sh scripts/submit_pipeline.sh 'decoder'
#   3. Everything else (already-finished steps are skipped):
#        scripts/sbatch.sh scripts/submit_pipeline.sh
#      or one slice at a time, e.g. only the BLT grid:
#        scripts/sbatch.sh scripts/submit_pipeline.sh 'mt:f*'
#
# $1 is an --only glob over step ids (see: bash scripts/auto_setup.sh --list).

ONLY=${1:-}

REPO_DIR=${SLURM_SUBMIT_DIR:-$(realpath "$(dirname "$0")/..")}
cd "$REPO_DIR" || exit 1
mkdir -p logs
[ -f .env ] && set -a && source .env && set +a

# Compute nodes are offline: use the dataset and models fetched on the login node.
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

echo "Job started:  $(date)  on $(hostname)  only='${ONLY:-<all>}'"
START=$(date +%s)
source "$REPO_DIR/scripts/report_gpu.sh"

if [[ -n "$ONLY" ]]; then
    bash scripts/auto_setup.sh --only "$ONLY"
else
    bash scripts/auto_setup.sh
fi
STATUS=$?

echo "Job finished: $(date)  exit=$STATUS"
echo "Total elapsed: $(( $(date +%s) - START ))s"
exit $STATUS
