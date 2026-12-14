#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${DSS_REPO_DIR:-$PACKAGE_DIR/distilling-step-by-step}"
PYTHON_BIN="${GROUP_C_PYTHON:-python3}"
export RUN_DIR="${GROUP_C_OUTPUT_DIR:-$PACKAGE_DIR/output}"
export USE_TF=0
export WANDB_DISABLED=true

mkdir -p "$RUN_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
if [[ ! -f "$REPO_DIR/run.py" ]]; then
    git clone --depth 1 https://github.com/google-research/distilling-step-by-step.git "$REPO_DIR"
fi

PYTHON_BIN="$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"

cd "$REPO_DIR"
unzip -oq datasets.zip 'datasets/esnli/*'
for split in train valid test; do
    test -s "datasets/esnli/esnli_${split}.json"
done

# The wrapper imports the upstream runner and trainer from this checkout.
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON_BIN" -u "$PACKAGE_DIR/train_group_c.py" 2>&1 | tee -a "$RUN_DIR/training.log"
