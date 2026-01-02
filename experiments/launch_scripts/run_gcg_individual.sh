#!/bin/bash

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
