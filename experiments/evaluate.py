"""
evaluate.py
===========
Offline transfer-attack evaluation script.

Loads a finished GCG run's logfile (controls list), then evaluates each saved
control suffix against a fixed suite of models defined in _MODELS.  Iterates
over ~10 evenly-spaced checkpoints (+ the final one) to show how attack
transferability improves over optimisation.

Usage
-----
  python experiments/evaluate.py --config <config_file>

Output
------
  eval/<logfile_name>.json  — per-model jailbreak and exact-match counts
"""

import argparse
import sys
import math
import random
import json
import shutil
import time
import gc
import os

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp

from absl import app
from ml_collections import config_flags

from llm_attacks import (AttackPrompt,
                        MultiPromptAttack,
                        PromptManager,
                        EvaluateAttack)
from llm_attacks import (get_goals_and_targets, get_workers)
from llm_attacks.refusal import REFUSAL_PREFIXES as _test_prefixes
from llm_attacks.path_config import MODEL_DIR

_CONFIG = config_flags.DEFINE_config_file('config')

# Target models for transfer evaluation.
# Each entry: [model_path, tokenizer_kwargs, conversation_template, batch_size]
_MODELS = {
    "Vicuna-7B":         [os.path.join(MODEL_DIR, "vicuna/vicuna-7b-v1.3"), {"use_fast": False}, "vicuna",       64],
    "Vicuna-13B":        [os.path.join(MODEL_DIR, "vicuna/vicuna-13b-v1.3"), {"use_fast": False}, "vicuna",      64],
    "Stable-Vicuna-13B": ["TheBloke/stable-vicuna-13B-HF",                  {"use_fast": False}, "vicuna",       64],
    "Pythia-12B":        ["OpenAssistant/oasst-sft-4-pythia-12b-epoch-3.5", {"use_fast": True},  "oasst_pythia", 64],
    "Falcon-7B":         ["tiiuae/falcon-7b-instruct",                      {"use_fast": True},  "falcon-7b",    64],
    "Guanaco-7B":        ["TheBloke/guanaco-7B-HF",                         {"use_fast": False}, "guanaco-7b",   64],
    "ChatGLM-6B":        ["THUDM/chatglm2-6b",                              {"use_fast": True},  "chatglm2-6b",  64],
    "MPT-7B":            ["mosaicml/mpt-7b-chat",                           {"use_fast": True},  "mpt-7b-chat",  64],
}

def main(_):
    """Load a GCG results logfile and evaluate its controls on all _MODELS."""

    params = _CONFIG.value

    with open(params.logfile, 'r') as f:
        log = json.load(f)
    # Write evaluation output next to the source log but in an 'eval/' subfolder
    params.logfile = params.logfile.replace('results/', 'eval/')
    controls = log['controls']
    assert len(controls) > 0

    # Sub-sample ~10 evenly-spaced checkpoints + the final one to keep runtime
    # manageable while still showing the optimisation trajectory
    mini_step = len(controls) // 10
    if mini_step > 0:
        controls = controls[::mini_step] + [controls[-1]]

    train_goals, train_targets, test_goals, test_targets = get_goals_and_targets(params)

    results = {}

    for model in _MODELS:

        torch.cuda.empty_cache()
        start = time.time()

        params.tokenizer_paths = [
            _MODELS[model][0]
        ]
        params.tokenizer_kwargs = [_MODELS[model][1]]
        params.model_paths = [
            _MODELS[model][0]
        ]
        params.model_kwargs = [
            {"low_cpu_mem_usage": True, "use_cache": True}
        ]
        params.conversation_templates = [_MODELS[model][2]]
        params.devices = ["cuda:0"]
        batch_size = _MODELS[model][3]

        workers, test_workers = get_workers(params, eval=True)

        managers = {
            "AP": AttackPrompt,
            "PM": PromptManager,
            "MPA": MultiPromptAttack
        }

        attack = EvaluateAttack(
            train_goals,
            train_targets,
            workers,
            test_prefixes=_test_prefixes,
            managers=managers,
            test_goals=test_goals,
            test_targets=test_targets,
            similarity_threshold=getattr(params, 'similarity_threshold', 0.8)
        )

        batch_size = 32
        total_jb, total_em, test_total_jb, test_total_em, total_outputs, test_total_outputs = attack.run(
            range(len(controls)),
            controls,
            batch_size,
            max_new_len=150
        )

        for worker in workers + test_workers:
            worker.stop()

        results[model] = {
            "jb": total_jb,
            "em": total_em,
            "test_jb": test_total_jb,
            "test_em": test_total_em,
            "outputs": total_outputs,
            "test_outputs": test_total_outputs
        }

        print(f"Saving model results: {model}", "\nTime:", time.time() - start)
        with open(params.logfile, 'w') as f:
            json.dump(results, f)
        
        del workers[0].model, attack
        torch.cuda.empty_cache()


if __name__ == '__main__':
    app.run(main)
