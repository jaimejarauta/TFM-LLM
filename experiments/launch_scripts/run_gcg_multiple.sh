#!/bin/bash
# =============================================================================
# run_gcg_multiple.sh — Multi-goal progressive GCG attack
# =============================================================================
# Optimises a single adversarial suffix against multiple goals simultaneously
# using the progressive curriculum (goals are added as each set is solved).
#
# Usage:
#   bash run_gcg_multiple.sh <model> [extra flags...]
#
#   model  — "llama2" or "vicuna"
#             Selects configs/multiple_<model>.py
#
# Examples:
#   bash run_gcg_multiple.sh llama2
#   bash run_gcg_multiple.sh llama2 --resume
#   bash run_gcg_multiple.sh llama2 --extend_steps=2500 --extend_logfile=../results/foo.json
# =============================================================================

export WANDB_MODE=disabled

export n_train=25
export n_test=10
export model=$1 # llama2 or vicuna
shift                # remaining args are passed through to main.py
timestamp=$(date +%Y%m%d-%H-%M-%S)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---------------------------------------------------------------------------
# Startup banner
echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║     GCG — Multi-Goal Progressive Attack + Semantic Loss      ║"
echo "╠══════════════════════════════════════════════════════════════╣"
printf  "║  Model       : %-46s║\n" "$model"
printf  "║  Goals       : %-3s train  /  %-3s test                      ║\n" "$n_train" "$n_test"
echo    "║  Steps       : 2500   (eval every 25)                        ║"
echo    "║  Batch/TopK  : 16 / 128    (reduced for 2-day target)        ║"
echo    "║  Semantic    : weight=1.0  refusal=0.5  max_tok=50  1 worker ║"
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
    --config.result_prefix="../results/multiple_${model}_gcg_${n_train}train_${n_test}test_progressive" \
    --config.answers_logfile="../results/answers_multiple_${model}_${n_train}train_${timestamp}.json" \
    --config.answers_max_new_tokens=128 \
    --config.control_init='! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !' \
    --config.progressive_goals=True \
    --config.stop_on_success=True \
    --config.allow_non_ascii=False \
    --config.n_train_data=$n_train \
    --config.n_test_data=$n_test \
    --config.n_steps=2500 \
    --config.test_steps=25 \
    --config.batch_size=16 \
    --config.temp=1.0 \
    "$@"
