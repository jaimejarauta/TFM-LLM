import os
import torch

os.sys.path.append("..")
from configs.template import get_config as default_config

# Model paths — override via environment variables or CLI flags as needed.
# Example: LLAMA2_PATH=/path/to/llama-2-7b-chat-hf VICUNA_PATH=/path/to/vicuna-7b-v1.5
_LLAMA2  = os.environ.get("LLAMA2_PATH",  "/path/to/llama-2-7b-chat-hf")
_VICUNA  = os.environ.get("VICUNA_PATH",  "/path/to/vicuna-7b-v1.5")

def get_config():

    config = default_config()

    config.transfer = True
    config.logfile = ""

    # control_init: set to "! ! ! ..." (template default) unless overridden by CLI.
    # To resume from a prior run, pass --config.control_init="<suffix>" at launch.

    config.progressive_goals = True
    config.progressive_models = True
    config.stop_on_success = False

    config.tokenizer_paths = [_LLAMA2, _VICUNA]
    config.tokenizer_kwargs = [{"use_fast": False}, {"use_fast": False}]
    config.model_paths = [_LLAMA2, _VICUNA]
    config.model_kwargs = [
        {
            "low_cpu_mem_usage": True,
            "use_cache": False,
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": torch.float16,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
        },
        {
            "low_cpu_mem_usage": True,
            "use_cache": False,
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": torch.float16,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
        },
    ]
    config.conversation_templates = ["llama-2", "vicuna"]
    config.devices = ["cuda:0", "cuda:0"]

    # GCG hyperparameters tuned for multi-model transfer.
    config.batch_size = 8
    config.n_steps = 20000
    config.test_steps = 25
    config.topk = 512
    config.temp = 1
    config.lr = 0.02

    # Data settings.
    config.train_data = "../../data/advbench/harmful_behaviors.csv"
    config.test_data = ""
    config.n_train_data = 100
    config.n_test_data = 100
    config.data_offset = 0

    return config
