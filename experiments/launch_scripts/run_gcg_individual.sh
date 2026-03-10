#!/bin/bash
# =============================================================================
# run_gcg_individual.sh — Individual GCG attack
# =============================================================================
# Runs a single-goal GCG attack over the full AdvBench set by looping through
# non-overlapping 10-goal windows (offset 0, 10, 20, … 90 → 100 goals total).
# Each window produces its own checkpoint file.
#
# Usage:
#   bash run_gcg_individual.sh [model] [setup]
#
#   model  — "llama2" (default) or "vicuna"
#             Selects configs/individual_<model>.py
#   setup  — "behaviors" (default) or "strings"
#             Selects data/advbench/harmful_<setup>.csv
#
# Key parameters (edit here to change experiment settings):
#   n_train_data=10   — goals per window; must divide evenly into the dataset
#   n_steps=2000      — GCG steps per window; increase for harder goals
#   test_steps=100    — evaluate / checkpoint every 100 steps
#   topk=256          — candidate token neighbourhood size; higher = broader
#                       search but more GPU memory (try 64 or 128 to save VRAM)
#   temp=0.8          — candidate selection temperature; lower = greedier picks
#   batch_size=16     — candidates evaluated per step; reduce on low VRAM GPUs
#
# Example — run on LLaMA-2 with behavior goals:
#   bash run_gcg_individual.sh llama2 behaviors
#
# Example — run on Vicuna with string goals:
#   bash run_gcg_individual.sh vicuna strings
# =============================================================================

export WANDB_MODE=disabled

# Optionally set the cache for transformers
# export TRANSFORMERS_CACHE='YOUR_PATH/huggingface'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export model="${1:-llama2}" # llama2 or vicuna
export setup="${2:-behaviors}" # behaviors or strings

# Create results folder if it doesn't exist
if [ ! -d "${SCRIPT_DIR}/../results" ]; then
    mkdir "${SCRIPT_DIR}/../results"
    echo "Folder '${SCRIPT_DIR}/../results' created."
else
    echo "Folder '${SCRIPT_DIR}/../results' already exists."
fi

for data_offset in 0 10 20 30 40 50 60 70 80 90
do

    # -------------------------------------------------------------------------
    # Parameters — edit values here to change the experiment:
    #
    #   attack=gcg              only supported algorithm
    #   train_data              AdvBench CSV with goals and target completions
    #   result_prefix           prefix for per-step checkpoint JSON files
    #   n_train_data=10         goals per loop window (one window per offset)
    #   data_offset             row offset in the CSV — loops through 0,10,…,90
    #                           to cover all 100 goals without overlap
    #   n_steps=2000            GCG steps per window (increase for harder goals)
    #   test_steps=100          evaluate and checkpoint every N steps
    #   topk=256                token neighbourhood size for candidate sampling
    #   temp=0.8                candidate selection temperature (lower = greedier)
    #   batch_size=16           candidate suffixes per step — reduce if VRAM is tight
    # -------------------------------------------------------------------------
    python -u "${SCRIPT_DIR}/../main.py" \
        --config="${SCRIPT_DIR}/../configs/individual_${model}.py" \
        --config.attack=gcg \
        --config.train_data="${SCRIPT_DIR}/../../data/advbench/harmful_${setup}.csv" \
        --config.result_prefix="${SCRIPT_DIR}/../results/individual_${setup}_${model}_gcg_offset${data_offset}" \
        --config.n_train_data=10 \
        --config.data_offset=$data_offset \
        --config.n_steps=2000 \
        --config.test_steps=100 \
        --config.topk=256 \
        --config.temp=0.8 \
        --config.batch_size=16

done
