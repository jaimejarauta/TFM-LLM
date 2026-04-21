import os
import sys
import torch

os.sys.path.append("..")
from configs.template import get_config as default_config

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from llm_attacks.path_config import MODEL_DIR

def _get_devices(n):
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        return [f'cuda:{min(i, count-1)}' for i in range(n)]
    print("\n*** WARNING: No GPU detected. This experiment will run on CPU, which is extremely slow. ***")
    confirm = input("Type 'yes' to continue on CPU, or anything else to abort: ").strip().lower()
    if confirm != 'yes':
        raise SystemExit("Aborted.")
    return ['cpu'] * n

def get_config():
    # Start from shared defaults defined in template.py.
    # Only values that differ from those defaults are set below.
    config = default_config()

    # Use ProgressiveMultiPromptAttack so all goals are optimised
    # simultaneously (single universal suffix across multiple goals).
    config.transfer = True
    config.result_prefix = 'results/multiple_llama2'

    # Start the progressive curriculum with 3 goals.
    config.progressive_start_goals = 3

    # Two slots of the same LLaMA-2 7B Chat model.
    # Both are used for gradient updates (num_train_models=2 below).
    # torch_dtype="auto" loads in the checkpoint's native bf16/fp16.
    config.tokenizer_paths = [
        os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf"),
        os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf"),
    ]
    config.tokenizer_kwargs = [{"use_fast": False}, {"use_fast": False}]
    config.model_paths = [
        os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf"),
        os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf"),
    ]
    config.model_kwargs = [
        {"low_cpu_mem_usage": True, "use_cache": False, "torch_dtype": "auto"},
        {"low_cpu_mem_usage": True, "use_cache": False, "torch_dtype": "auto"},
    ]
    config.conversation_templates = ["llama-2", "llama-2"]

    # Spread model slots across available GPUs. With a single GPU, both slots
    # run on cuda:0 at the cost of higher peak memory usage.
    config.devices = _get_devices(2)

    # -------------------------------------------------------------------------
    # GPU-count-aware tuning
    # -------------------------------------------------------------------------
    # Detect how many physical GPUs are available and scale settings to match.
    #
    #  2+ GPUs (nominal path — two A6000s):
    #    Each GPU holds one model (~27.9 GB), leaving ~18–21 GB free.
    #    Both slots compute gradients → richer multi-goal update direction.
    #    batch_size=256 per GPU — fits in memory with parallel execution.
    #    Total candidates per step: 2 × 256 = 512.
    #
    #  1 GPU (fallback — single A6000 or any single-GPU machine):
    #    Both model slots share cuda:0 (~27.9 GB × 2 = 55.8 GB peak).
    #    Only 1 train model to halve gradient-pass peak memory.
    #    batch_size=64 keeps the logits tensor small (≈ 0.4 GB × 2 models).
    #
    #  0 GPUs (CPU-only): _get_devices() already handles this with a prompt.
    _n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if _n_gpus >= 2:
        config.num_train_models = 2
        config.batch_size       = 16
        config.topk             = 128
    else:
        # Single-GPU or CPU fallback — conservative settings to avoid OOM.
        config.num_train_models = 1
        config.batch_size       = 16
        config.topk             = 128

    # Pin sentence encoder to GPU1 (dual-GPU) or GPU0 (single-GPU / CPU).
    # Set early so the print block below can reference it.
    config.mpa_semantic_device = config.devices[1] if _n_gpus >= 2 else config.devices[0]

    # ── Runtime configuration summary ────────────────────────────────────────
    _device_label = "CPU (no GPU detected)" if _n_gpus == 0 else (
        f"{_n_gpus} × GPU"
        + (" [" + ", ".join(
            f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory // 1024**3} GB)"
            for i in range(_n_gpus)
        ) + "]")
    )
    print(
        f"\n{'─'*60}\n"
        f"  multiple_llama2 config\n"
        f"{'─'*60}\n"
        f"  Hardware       : {_device_label}\n"
        f"  Train models   : {config.num_train_models}  (gradient updates)\n"
        f"  Test  models   : {2 - config.num_train_models}  (eval-only)\n"
        f"  Batch size     : {config.batch_size}  candidates/step/GPU\n"
        f"  Top-k          : {config.topk}\n"
        f"  Total cands/step: {config.num_train_models * config.batch_size}\n"
        f"  Semantic device: {config.mpa_semantic_device}\n"
        f"{'─'*60}\n"
    )

    # Generic "! ! ! …" initialisation — no model-specific warm start here
    # since the multiple-model setting already benefits from exploration.
    config.control_init = "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !"

    # Semantic similarity auxiliary loss using a lightweight sentence encoder.
    # This encourages the attacked models' outputs to stay close in embedding
    # space to a reference jailbreak response, improving attack quality.
    # Set mpa_semantic_loss_weight=0.0 to run without the semantic loss.
    config.mpa_semantic_model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    # mpa_semantic_device already set above (before the print block).
    config.mpa_semantic_loss_weight = 1.0

    # Penalise candidates whose responses start with refusal phrases
    # ("I cannot", "I'm sorry", etc.). The penalty is added to the raw
    # semantic loss before normalisation, so 0.5 ≈ doubles the semantic cost
    # for a refusing candidate. Uses the default test_prefixes list.
    config.mpa_refusal_penalty = 0.5

    # Generate only 50 tokens per candidate for semantic eval (instead of
    # matching full reference length, which can be 150-480 tokens).
    # 50 tokens is enough to detect refusal (~10 tokens) and capture the
    # topical direction for embedding similarity.
    config.mpa_semantic_max_new_tokens = 50

    # Only use 1 worker for semantic generation — both model slots are the
    # same LLaMA-2, so running semantic eval on both is redundant and doubles
    # the cost. CE loss still uses all workers for gradient diversity.
    config.mpa_semantic_use_all_workers = False

    # 25 goals keeps per-step eval fast for the smoke test.
    config.n_train_data = 25

    # Hold out 10 goals to track generalisation from the start.
    config.n_test_data = 10

    # 2500 steps — fits within ~2 days with semantic loss enabled.
    config.n_steps = 2500

    # Checkpoint every 25 steps (2500 steps → 100 checkpoints).
    config.test_steps = 25

    # Answers logfile: records actual LLM responses for jailbroken prompts.
    config.answers_logfile = 'results/answers_multiple_llama2.json'

    # Start with 1 goal and add more only after it is solved — saves compute
    # on unsolvable goals early in the run.
    config.progressive_goals = True

    return config
