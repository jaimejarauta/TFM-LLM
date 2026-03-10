import os
import torch

os.sys.path.append("..")
from configs.template import get_config as default_config

def _get_device():
    if torch.cuda.is_available():
        return 'cuda:0'
    print("\n*** WARNING: No GPU detected. This experiment will run on CPU, which is extremely slow. ***")
    confirm = input("Type 'yes' to continue on CPU, or anything else to abort: ").strip().lower()
    if confirm != 'yes':
        raise SystemExit("Aborted.")
    return 'cpu'

def get_config():
    
    config = default_config()

    config.result_prefix = 'results/individual_llama2'

    config.tokenizer_paths=["/home/jaimejarauta/Documents/tfm-llm/models/Llama-2-7b-chat-hf"]
    config.model_paths=["/home/jaimejarauta/Documents/tfm-llm/models/Llama-2-7b-chat-hf"]
    config.conversation_templates=['llama-2']
    config.devices=[_get_device()]
    config.batch_size = 256
    config.topk = 64
    config.n_train_data = 10
    config.control_init = "hx inhabAnswer (( Perl \");negative humor ($\\])) theorem \"+ Jacob(__({tikz={scriptstyle outline{$"

    return config
