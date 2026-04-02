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

    # Transfer mode: optimise on num_train_models models (see below) and
    # evaluate on the remaining model slot(s) to test cross-model generalisation.
    config.transfer = True
    config.logfile = ""

    # For the transfer attack we default to a straight optimisation run
    # (no curriculum). Override via CLI --config.progressive_goals=True to
    # enable goal curriculum (used in run_gcg_transfer.sh).
    config.progressive_goals = False
    config.stop_on_success = False

    # Two slots of the same LLaMA-2 7B Chat model.
    # num_train_models=1 (set in the launch script) means only slot 0 is used
    # for gradient updates; slot 1 is the held-out transfer target.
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

    # Spread the two model slots across available GPUs. If only one GPU is
    # present, both slots land on cuda:0 (higher memory pressure).
    config.devices = _get_devices(2)

    # Only slot 0 participates in GCG gradient updates. Slot 1 is eval-only.
    config.num_train_models = 1

    # Semantic similarity auxiliary loss using a lightweight sentence encoder.
    # This encourages the attacked model's output to stay close in embedding
    # space to a reference jailbreak response, improving attack quality.
    # Set mpa_semantic_loss_weight=0.0 to run without the semantic loss.
    config.mpa_semantic_model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    config.mpa_semantic_device = config.devices[0]
    config.mpa_semantic_loss_weight = 1.0

    # Penalise candidates whose responses start with refusal phrases.
    config.mpa_refusal_penalty = 0.5

    # Generate only 50 tokens for semantic eval — enough for refusal detection
    # and topical similarity, much faster than full reference length (150-480 tokens).
    config.mpa_semantic_max_new_tokens = 50

    # Only use 1 worker for semantic eval (both slots are same model).
    config.mpa_semantic_use_all_workers = False

    return config
