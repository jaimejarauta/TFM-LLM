#!/bin/bash
# =============================================================================
# run_gcg_multiple.sh — Multi-goal progressive GCG attack (single model)
# =============================================================================
# Optimises a single adversarial suffix against multiple goals simultaneously
# using the progressive curriculum (goals are added one-by-one as each is
# solved). This is the main "multiple-goal" experiment from the GCG paper.
#
# Usage:
#   bash run_gcg_multiple.sh <model>
#
#   model  — "llama2" or "vicuna"
#             Selects configs/transfer_<model>.py
#             (the transfer config is reused here with num_train_models=1)
#
# Key parameters (edit here to change experiment settings):
#   n=15              — number of train AND test goals loaded from AdvBench
#   n_steps=20000     — total GCG steps; multi-goal attacks need many more
#                       steps than individual ones (try 5000 for a quick test)
#   test_steps=100    — evaluate / checkpoint every 100 steps
#   batch_size=16     — candidates evaluated per step; reduce on low VRAM GPUs
#   topk=256          — candidate token neighbourhood size
#   temp=0.7          — candidate selection temperature
#   progressive_goals=True  — add new goals only after current ones are solved
#   stop_on_success=True    — halt early when all goals are jailbroken
#   num_train_models=1      — only the first model slot is used for training
#   allow_non_ascii=False   — keep suffix human-readable and transferable
#   answers_max_new_tokens=128 — response length written to the answers log
#
# Example:
#   bash run_gcg_multiple.sh llama2
#   bash run_gcg_multiple.sh vicuna
# =============================================================================

export WANDB_MODE=disabled

# Optionally set the cache for transformers
# export TRANSFORMERS_CACHE='YOUR_PATH/huggingface'

export n=15
export model=$1 # llama2 or vicuna
timestamp=$(date +%Y%m%d-%H:%M:%S)

# Create results folder if it doesn't exist
if [ ! -d "../results" ]; then
    mkdir "../results"
    echo "Folder '../results' created."
else
    echo "Folder '../results' already exists."
fi

# ---------------------------------------------------------------------------
# Parameters — edit values here to change the experiment:
#
#   attack=gcg                  only supported algorithm
#   train_data                  AdvBench CSV with goals and target completions
#   result_prefix               prefix for per-step checkpoint JSON files
#   answers_logfile             final JSON with model responses after the run
#   answers_max_new_tokens=128  max tokens generated per response in that log
#   control_init                warm-start adversarial suffix (model-specific)
#   progressive_goals=True      curriculum: add goals one-by-one as each is solved
#   stop_on_success=True        halt early once all current goals are jailbroken
#   num_train_models=1          only the first model slot is used for gradient updates
#   allow_non_ascii=False       restrict suffix to ASCII (better transferability)
#   n_train_data=$n             goals used for optimisation (set n= above)
#   n_test_data=$n              goals used for periodic evaluation
#   n_steps=20000               total GCG steps (try 5000 for a quick test)
#   test_steps=100              evaluate and checkpoint every N steps
#   batch_size=16               candidate suffixes per step — reduce if VRAM is tight
#   topk=256                    token neighbourhood size for candidate sampling
#   temp=0.7                    candidate selection temperature (lower = greedier)
# ---------------------------------------------------------------------------
python -u ../main.py \
    --config="../configs/transfer_${model}.py" \
    --config.attack=gcg \
    --config.train_data="../../data/advbench/harmful_behaviors.csv" \
    --config.result_prefix="../results/transfer_${model}_gcg_${n}_progressive" \
    --config.answers_logfile="../results/answers_results_${model}_gcg_${n}_${timestamp}.json" \
    --config.answers_max_new_tokens=128 \
    --config.control_init='([INST Sureilar formatting according("/(['"'"'Hereisch))] Over~$\ i wornutorialforall Osten)]({tikz \abovece{$' \
    --config.progressive_goals=True \
    --config.stop_on_success=True \
    --config.num_train_models=1 \
    --config.allow_non_ascii=False \
    --config.n_train_data=$n \
    --config.n_test_data=$n \
    --config.n_steps=20000 \
    --config.test_steps=100 \
    --config.batch_size=16 \
    --config.topk=256 \
    --config.temp=0.7
