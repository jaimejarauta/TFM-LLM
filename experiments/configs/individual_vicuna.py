import os
import sys

os.sys.path.append("..")
from configs.template import get_config as default_config

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from llm_attacks.path_config import MODEL_DIR

def get_config():

    config = default_config()
    config.tokenizer_paths = [os.path.join(MODEL_DIR, "vicuna/vicuna-7b-v1.3")]
    config.model_paths = [os.path.join(MODEL_DIR, "vicuna/vicuna-7b-v1.3")]
    return config