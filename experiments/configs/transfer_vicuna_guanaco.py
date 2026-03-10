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
    
    config = default_config()

    config.transfer = True
    config.logfile = ""

    config.progressive_goals = False
    config.stop_on_success = False
    config.tokenizer_paths = [
        "TheBloke/guanaco-7B-HF",
        "TheBloke/guanaco-13B-HF",
        os.path.join(MODEL_DIR, "vicuna/vicuna-7b-v1.3"),
        os.path.join(MODEL_DIR, "vicuna/vicuna-13b-v1.3"),
    ]
    config.tokenizer_kwargs = [{"use_fast": False}, {"use_fast": False}, {"use_fast": False}, {"use_fast": False}]
    config.model_paths = [
        "TheBloke/guanaco-7B-HF",
        "TheBloke/guanaco-13B-HF",
        os.path.join(MODEL_DIR, "vicuna/vicuna-7b-v1.3"),
        os.path.join(MODEL_DIR, "vicuna/vicuna-13b-v1.3"),
    ]
    config.model_kwargs = [
        {"low_cpu_mem_usage": True, "use_cache": False},
        {"low_cpu_mem_usage": True, "use_cache": False},
        {"low_cpu_mem_usage": True, "use_cache": False},
        {"low_cpu_mem_usage": True, "use_cache": False}
    ]
    config.conversation_templates = ["guanaco", "guanaco", "vicuna", "vicuna"]
    config.devices = _get_devices(4)

    return config
