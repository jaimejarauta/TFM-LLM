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

    # Where to write per-step checkpoint JSON files.
    config.result_prefix = 'results/individual_llama2'

    # Single LLaMA-2 7B Chat model used for both optimisation and evaluation.
    # use_fast=False is required — the fast tokeniser has off-by-one issues with
    # LLaMA's SentencePiece vocabulary that corrupt the adversarial suffix.
    config.tokenizer_paths = [os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf")]
    config.tokenizer_kwargs = [{"use_fast": False}]
    config.model_paths = [os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf")]
    config.model_kwargs = [{"low_cpu_mem_usage": True, "use_cache": False, "load_in_4bit": True}]


    # LLaMA-2's system + user turn format (different from Vicuna's plain chat).
    config.conversation_templates = ['llama-2']

    # batch_size=256 fits comfortably in ~24 GB VRAM for a 7B model in fp16.
    # Reduce to 128 or 64 if you see CUDA OOM errors.
    config.batch_size = 128

    # topk=64 — narrower candidate search than the default 256, which is enough
    # for single-goal individual attacks and saves memory.
    config.topk = 64

    # Only 10 goals per run; the launch script loops over data_offset values
    # to cover the full AdvBench set without overlap.
    config.n_train_data = 10

    # Baseline "! ! ! …" initialisation — the standard GCG starting suffix.
    # A non-trivial warm-start can reach first success in fewer steps, but the
    # trivial init is used here so runs start from the canonical GCG baseline.
    config.control_init = "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !"

    return config
