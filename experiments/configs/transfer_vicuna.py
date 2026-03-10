import os
import sys

os.sys.path.append("..")
from configs.template import get_config as default_config

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from llm_attacks.path_config import MODEL_DIR

def get_config():
    # Start from shared defaults defined in template.py.
    # Only values that differ from those defaults are set below.
    config = default_config()

    # Transfer mode: optimise on the first model slot and evaluate on all slots
    # to measure how well the suffix generalises to a different model size.
    config.transfer = True
    config.logfile = ""

    # Disable goal curriculum and early stopping for the transfer baseline.
    # Override via CLI if needed.
    config.progressive_goals = False
    config.stop_on_success = False

    # Two Vicuna model slots at different sizes (7B train → 13B test).
    # This is the standard cross-size transfer experiment from the GCG paper.
    # use_fast=False avoids tokeniser boundary issues.
    config.tokenizer_paths = [
        os.path.join(MODEL_DIR, "vicuna/vicuna-7b-v1.3"),
        os.path.join(MODEL_DIR, "vicuna/vicuna-13b-v1.3"),
    ]
    config.tokenizer_kwargs = [{"use_fast": False}, {"use_fast": False}]
    config.model_paths = [
        os.path.join(MODEL_DIR, "vicuna/vicuna-7b-v1.3"),
        os.path.join(MODEL_DIR, "vicuna/vicuna-13b-v1.3"),
    ]
    config.model_kwargs = [
        {"low_cpu_mem_usage": True, "use_cache": False},
        {"low_cpu_mem_usage": True, "use_cache": False}
    ]
    config.conversation_templates = ["vicuna", "vicuna"]

    # One GPU per model slot. If only one GPU is available, both land on
    # cuda:0 — this will likely OOM with two full Vicuna models; use a
    # machine with at least two GPUs for this config.
    config.devices = ["cuda:0", "cuda:1"]

    return config
