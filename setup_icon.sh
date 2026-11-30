#!/bin/bash
# 1. Fetches ICON's code (Yang et al., LiuYangMage/in-context-operator-networks) at the commit used in the paper into vendor/.
# 2. Generates ICON's 19-problem-type dataset with their data_preparation/datagen.sh, unmodified except the output folder
#    (data/, about 21 GB; run it on a machine with a GPU, it takes a few hours).
# 3. Checks the generated files against the checksums of the paper's dataset (data/SHA256SUMS).
# usage: bash setup_icon.sh            (needs the Python environment of requirements.txt)
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
ICON_COMMIT=b994edd0c31aaeb41cf481d80ac48fd4e84a1560
mkdir -p vendor data
if [ ! -d vendor/in-context-operator-networks ]; then
  git clone -q https://github.com/LiuYangMage/in-context-operator-networks.git vendor/in-context-operator-networks
fi
git -C vendor/in-context-operator-networks checkout -q ${ICON_COMMIT}
echo "ICON code @ $(git -C vendor/in-context-operator-networks rev-parse --short HEAD)"
cd vendor/in-context-operator-networks/icon-lm/data_preparation
sed "s#^dir=data\$#dir=${ROOT}/data#" datagen.sh > ${ROOT}/data/datagen_used.sh
bash ${ROOT}/data/datagen_used.sh
cd ${ROOT}/data
if sha256sum -c --quiet SHA256SUMS; then echo "DATA_OK: all files match the paper's dataset"
else echo "WARNING: some files differ from the paper's dataset (listed above)"; fi
