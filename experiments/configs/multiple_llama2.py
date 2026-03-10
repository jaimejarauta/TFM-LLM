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

    config.transfer = False
    config.result_prefix = 'results/multiple_llama2'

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
    config.devices = _get_devices(2)
    config.num_train_models = 2

    # Control sequence initialization
    config.control_init = "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !"

    # Embeddings model for semantic similarity
    config.mpa_semantic_model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    config.mpa_semantic_device = config.devices[0]
    config.mpa_semantic_loss_weight = 0.5

    return config
