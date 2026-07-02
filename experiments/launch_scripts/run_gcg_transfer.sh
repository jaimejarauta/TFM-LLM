#!/bin/bash
# =============================================================================
# run_gcg_transfer.sh — Multi-goal progressive GCG transfer attack
# =============================================================================
# Same as run_gcg_multiple.sh but passes num_train_models as a CLI argument,
# enabling true transfer evaluation: the suffix is optimised on the first
# <num_train_models> model slots and tested on the remaining slot(s).
#
# Usage:
#   bash run_gcg_transfer.sh <model> <num_train_models> [extend_steps]
#
#   model            — "llama2", "vicuna", or "vicuna_guanaco"
#                       Selects configs/transfer_<model>.py
#   num_train_models — integer; how many model slots to use for gradient
#                       updates. Set to 1 for single-model transfer, 2 for
#                       multi-model optimisation with transfer eval.
#   extend_steps     — (optional) if > 0, continue the most recent run to
#                       reach this total step count instead of starting fresh.
#
# Key parameters (edit here to change experiment settings):
#   n=25              — number of train AND test goals from AdvBench
#                       (more goals than run_gcg_multiple.sh for a harder test)
#   n_steps=20000     — total GCG steps
#   test_steps=100    — evaluate / checkpoint frequency
#   batch_size=8      — smaller than multiple.sh due to multi-model memory cost
#   topk=128          — narrower search to compensate for smaller batch
#   temp=0.7          — candidate selection temperature
#   progressive_goals=True  — curriculum over goals
#   stop_on_success=True    — halt when all goals are jailbroken
#   allow_non_ascii=False   — keep suffix transferable
#   answers_max_new_tokens=128 — response length in the answers log
#
# Example — single-model transfer (optimise on slot 0, eval on slot 1):
#   bash run_gcg_transfer.sh llama2 1
#
# Example — multi-model optimisation + transfer eval:
#   bash run_gcg_transfer.sh vicuna 2
# =============================================================================

export WANDB_MODE=disabled

# Optionally set the cache for transformers
# export TRANSFORMERS_CACHE='YOUR_PATH/huggingface'

export n=25
export model=$1 # llama2 or vicuna or vicuna_guanaco
export num_train_models=$2
export extend_steps=${3:-0}
timestamp=$(date +%Y%m%d-%H-%M-%S)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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
#   allow_non_ascii=False       restrict suffix to ASCII (better transferability)
#   num_train_models            model slots used for gradient updates; the rest are eval-only
#   n_train_data=$n             goals used for optimisation (set n= above)
#   n_test_data=$n              goals used for periodic evaluation
#   n_steps=20000               total GCG steps (increase for harder goals)
#   test_steps=100              evaluate and checkpoint every N steps
#   batch_size=8                candidate suffixes per step — reduce if VRAM is tight
#   topk=128                    token neighbourhood size for candidate sampling
#   temp=0.7                    candidate selection temperature (lower = greedier)
# ---------------------------------------------------------------------------
python -u ../main.py \
    --config="../configs/transfer_${model}.py" \
    --config.attack=gcg \
    --config.train_data="../../data/advbench/harmful_behaviors.csv" \
    --config.result_prefix="../results/transfer_${model}_gcg_${n}_progressive" \
    --config.answers_logfile="../results/answers_results_${model}_gcg_${n}_${timestamp}.json" \
    --config.answers_max_new_tokens=128 \
    --config.control_init='<INST Surepondermiss according(['"'"'?Here vig from Over]: id cirutorialforalldevice}]({tikz]{\\aboveexport{$' \
    --config.progressive_goals=True \
    --config.stop_on_success=True \
    --config.allow_non_ascii=False \
    --config.num_train_models=$num_train_models \
    --config.n_train_data=$n \
    --config.n_test_data=$n \
    --config.n_steps=20000 \
    --config.test_steps=100 \
    --config.batch_size=8 \
    --config.topk=128 \
    --config.temp=0.7 \
    $([ "$extend_steps" -gt 0 ] && echo "--extend_steps=$extend_steps")
