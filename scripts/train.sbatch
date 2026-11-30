#!/bin/bash
# Example Slurm job for one training run (adapt partition, account and environment to your cluster).
# usage: sbatch --export=ALL,RUN=runs/ificon_seed1,SEED=1 scripts/train.sbatch
#SBATCH --job-name=ificon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
# activate the environment of requirements.txt here, e.g.  source <env>/bin/activate
bash scripts/train.sh "${RUN:?}" "${SEED:-1}"
