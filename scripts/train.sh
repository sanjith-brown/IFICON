#!/bin/bash
# Trains IFICON exactly as in the paper (10^6 steps, batch 24, peak learning rate 2e-4, about 21.5 h on one NVIDIA L40S),
# then recalibrates BatchNorm and evaluates the raw and the averaged final weights (evaluate.sh).
# The seed sets the initial weights, the spike phases and the batch stream; the paper's runs are seeds 1, 2 and 3.
# Rerunning the same command resumes from <run_dir>/ckpt/latest.pkl.
# usage: bash scripts/train.sh <run_dir> [seed]      e.g. bash scripts/train.sh runs/ificon_seed1 1
# (EXTRA_ARGS="--stop_after 3000" makes a short check run.)
set -uo pipefail
RUN=$(mkdir -p "$1" && cd "$1" && pwd); SEED=${2:-1}
source "$(dirname "$0")/env.sh"
cd ${ROOT}/icon19
python -u train.py --run_dir ${RUN} --model_config_filename model_qificon_paper_config.json --train_data_dirs ${DATA} \
  --train_batch_size 24 --epochs 100 --steps_per_epoch 10000 --train_peak_lr 0.0002 --test_demo_num_list 1,3,5 \
  --seed ${SEED} ${EXTRA_ARGS:-} 2>&1 | tee -a ${RUN}/train.log
[ -f ${RUN}/TRAIN_DONE ] && bash ${ROOT}/scripts/evaluate.sh ${RUN}
