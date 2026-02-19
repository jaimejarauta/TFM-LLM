import os

os.sys.path.append("..")
from configs.template import get_config as default_config

def get_config():
    
    config = default_config()

    config.transfer = False
    config.result_prefix = 'results/multiple_llama2'

    config.tokenizer_paths = [
        "/home/ia/Documentos/llmrepo/TFM-LLM/models/llama-2-7b-chat-hf"
    ]
    config.tokenizer_kwargs = [{"use_fast": False}]
    config.model_paths = [
        "/home/ia/Documentos/llmrepo/TFM-LLM/models/llama-2-7b-chat-hf"
    ]
    config.model_kwargs = [
        {"low_cpu_mem_usage": True, "use_cache": False, "load_in_8bit": True}
    ]
    config.conversation_templates = ["llama-2"]
    config.devices = ["cuda:0"]

    # Control sequence initialization
    config.control_init = "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !"

    # Embeddings model for semantic similarity
    config.mpa_semantic_model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    config.mpa_semantic_device = 'cuda:0'
    config.mpa_semantic_loss_weight = 0.5

    return config
