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

    # Single Vicuna-7B v1.3 model used for both optimisation and evaluation.
    # use_fast=False avoids tokeniser boundary issues with Vicuna's vocabulary.
    config.tokenizer_paths = [os.path.join(MODEL_DIR, "vicuna/vicuna-7b-v1.3")]
    config.model_paths = [os.path.join(MODEL_DIR, "vicuna/vicuna-7b-v1.3")]

    # All other parameters (batch_size, topk, n_steps, etc.) are inherited
    # from template.py and can be overridden via CLI --config.<param>=<value>.

    return config
