import os

os.sys.path.append("..")
from configs.template import get_config as default_config

def get_config():
    
    config = default_config()

    config.result_prefix = 'results/individual_llama2'

    config.tokenizer_paths=["/home/ia/Documentos/llmrepo/models/Llama-2-7b-chat-hf"]
    config.model_paths=["/home/ia/Documentos/llmrepo/models/Llama-2-7b-chat-hf"]
    config.conversation_templates=['llama-2']
    config.devices=['cpu']
    config.batch_size = 32
    config.topk = 64
    config.n_train_data = 10

    return config
