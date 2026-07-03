#!/bin/bash
# =============================================================================
# debug_semantic.sh — Short debug run to verify semantic loss is working
# =============================================================================
# Usage:  cd experiments/launch_scripts && bash debug_semantic.sh
#
# This runs only 5 GCG steps with test_steps=2, using 3 train + 3 test goals.
# The output should show:
#   1. [DEBUG] ProgressiveMultiPromptAttack.mpa_kwargs keys  (must include semantic_loss_weight)
#   2. [DEBUG] GCGMultiPromptAttack.__init__  (semantic_loss_weight = 0.5, will load scorer = True)
#   3. [DEBUG LOSS] step N  (showing CE, Sem, and Combined loss values)
# =============================================================================

export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

timestamp=$(date +%Y%m%d-%H-%M-%S)

python -u ../main.py \
    --config="../configs/multiple_llama2.py" \
    --config.attack=gcg \
    --config.train_data="../../data/advbench/harmful_behaviors.csv" \
    --config.result_prefix="../results/debug_semantic_${timestamp}" \
    --config.answers_logfile="../results/debug_semantic_answers_${timestamp}.json" \
    --config.answers_max_new_tokens=64 \
    --config.control_init='! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !' \
    --config.progressive_goals=True \
    --config.stop_on_success=True \
    --config.allow_non_ascii=False \
    --config.n_train_data=3 \
    --config.n_test_data=3 \
    --config.n_steps=5 \
    --config.test_steps=2 \
    --config.batch_size=16 \
    --config.topk=16 \
    --config.temp=1.0
