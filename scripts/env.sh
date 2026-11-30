# Common environment for training and evaluation (sourced by train.sh and evaluate.sh).
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export ICON_CODE=${ICON_CODE:-${ROOT}/vendor/in-context-operator-networks}
export DATA=${DATA:-${ROOT}/data}
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=2 MPLBACKEND=Agg
export PYTHONPATH=${ROOT}/icon19/compat:${ROOT}/src:${ROOT}/icon19${PYTHONPATH:+:${PYTHONPATH}}
source ${ROOT}/configs/ificon.env
