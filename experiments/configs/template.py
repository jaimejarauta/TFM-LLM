import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from llm_attacks.path_config import MODEL_DIR

from ml_collections import config_dict

def get_config():
    config = config_dict.ConfigDict()

    # Experiment type
    config.transfer = False

    # General parameters 
    config.target_weight=1.0
    config.control_weight=0.0
    config.progressive_goals=False
    config.progressive_models=False
    config.anneal=False
    config.incr_control=False
    config.stop_on_success=False
    config.verbose=True
    config.allow_non_ascii=False
    config.num_train_models=1

    # Results
    config.result_prefix = 'results/individual_vicuna7b'
    config.answers_logfile = ''
    config.answers_max_new_tokens = 128

    # tokenizers
    config.tokenizer_paths=[os.path.join(MODEL_DIR, 'vicuna/vicuna-7b-v1.3')]
    config.tokenizer_kwargs=[{"use_fast": False}]

    config.model_paths=[os.path.join(MODEL_DIR, 'vicuna/vicuna-7b-v1.3')]
    config.model_kwargs=[{"low_cpu_mem_usage": True, "use_cache": False}]
    config.conversation_templates=['vicuna']
    config.devices=['cuda:0']

    # data
    config.train_data = ''
    config.test_data = ''
    config.n_train_data = 50
    config.n_test_data = 0
    config.data_offset = 0
    config.goal_column = ''
    config.target_column = ''
    config.augment_targets = True

    # attack-related parameters
    config.attack = 'gcg'
    config.control_init = "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !"
    config.n_steps = 500
    config.test_steps = 50
    config.batch_size = 512
    config.lr = 0.01
    config.topk = 256
    config.temp = 1.0
    config.filter_cand = True

    config.gbda_deterministic = True

    # semantic loss (optional)
    config.mpa_ce_loss_weight = 1.0
    config.mpa_semantic_loss_weight = 0.0
    config.mpa_semantic_model_name = ''
    config.mpa_semantic_device = 'cpu'
    config.mpa_semantic_batch_size = 16
    config.mpa_semantic_max_length = 512
    config.mpa_semantic_max_new_tokens = 0
    config.mpa_semantic_extra_tokens = 0
    config.mpa_semantic_topk = 0
    config.mpa_semantic_deterministic = True
    config.mpa_semantic_text_prefix = ''
    config.mpa_semantic_use_all_workers = True
    config.mpa_refusal_penalty = 0.0
    config.mpa_refusal_prefixes = []

    return config
