import os

os.sys.path.append("..")
from configs.template import get_config as default_config

def get_config():
    
    config = default_config()

    config.transfer = True
    config.logfile = ""

    config.progressive_goals = False
    config.stop_on_success = False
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

    return config
