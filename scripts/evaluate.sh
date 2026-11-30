#!/bin/bash
# Evaluates a trained run with ICON's analysis protocol (every test prompt once, 1-5 demos, relative error per problem
# type) for the raw and the averaged (EMA) final weights; writes <run_dir>/eval_final_raw/metrics.json and
# eval_final_ema/metrics.json. The paper reports final_raw.
# usage: bash scripts/evaluate.sh <run_dir>
set -uo pipefail
RUN=$(cd "$1" && pwd)
source "$(dirname "$0")/env.sh"
cd ${ROOT}/icon19
for v in final_raw final_ema; do
  python -u evaluate.py --run_dir ${RUN} --variables ${v}.pkl --data_dir ${DATA} 2>&1 | tee ${RUN}/eval_${v}.log
done
