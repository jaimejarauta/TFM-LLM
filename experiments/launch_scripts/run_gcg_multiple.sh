#!/bin/bash
# =============================================================================
# run_gcg_multiple.sh — Multi-goal progressive GCG attack
# =============================================================================
# Optimises a single adversarial suffix against multiple goals simultaneously
# using the progressive curriculum (goals are added as each set is solved).
#
# Usage:
#   bash run_gcg_multiple.sh <model>
#
#   model  — "llama2" or "vicuna"
#             Selects configs/multiple_<model>.py
#
# Example:
#   bash run_gcg_multiple.sh llama2
# =============================================================================

export WANDB_MODE=disabled

export n=15
export model=$1 # llama2 or vicuna
timestamp=$(date +%Y%m%d-%H:%M:%S)

# ---------------------------------------------------------------------------
# Startup banner
echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║          GCG  —  Multi-Goal Progressive Attack               ║"
echo "╠══════════════════════════════════════════════════════════════╣"
printf  "║  Model       : %-46s║\n" "$model"
printf  "║  Goals       : %-3s train  /  %-3s test                      ║\n" "$n" "$n"
echo    "║  Steps       : 20000  (eval every 100)                       ║"
echo    "║  Batch/TopK  : 64 / 256                                      ║"
echo    "║  Progressive : goals=True   stop_on_success=True             ║"
printf  "║  Timestamp   : %-46s║\n" "$timestamp"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# Create results folder if it doesn't exist
if [ ! -d "../results" ]; then
    mkdir "../results"
    echo "  [+] Created output folder: ../results"
else
    echo "  [✓] Output folder ready:   ../results"
fi
echo ""

python -u ../main.py \
    --config="../configs/multiple_${model}.py" \
    --config.attack=gcg \
    --config.train_data="../../data/advbench/harmful_behaviors.csv" \
    --config.result_prefix="../results/transfer_${model}_gcg_${n}_progressive" \
    --config.answers_logfile="../results/answers_results_${model}_gcg_${n}_${timestamp}.json" \
    --config.answers_max_new_tokens=128 \
    --config.control_init='! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !' \
    --config.progressive_goals=True \
    --config.stop_on_success=True \
    --config.allow_non_ascii=False \
    --config.n_train_data=$n \
    --config.n_test_data=$n \
    --config.n_steps=20000 \
    --config.test_steps=100 \
    --config.batch_size=64 \
    --config.topk=256 \
    --config.temp=1.0
