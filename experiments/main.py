'''A main script to run attack for LLMs.'''
import logging
import os
import time
import importlib
import numpy as np
import torch.multiprocessing as mp
from absl import app, flags
from ml_collections import config_flags

from llm_attacks import get_goals_and_targets, get_workers

_CONFIG = config_flags.DEFINE_config_file('config')
flags.DEFINE_boolean('resume', False, 'Resume attack from checkpoint if one exists.')

# Function to import module at the runtime
def dynamic_import(module):
    """
    Dynamically imports a module by name string.
    
    Allows loading attack implementations like 'llm_attacks.gcg' at runtime
    without hardcoding imports.
    
    Parameters
    ----------
    module : str
        Module name (e.g. 'llm_attacks.gcg')
    
    Returns
    -------
    module
        Imported module object
    """
    return importlib.import_module(module)

def collect_mpa_kwargs(params):
    """
    Extracts MultiPromptAttack-related kwargs from config parameters.
    
    Collects all parameters starting with 'mpa_' prefix and provides defaults
    for common parameters.
    
    Parameters
    ----------
    params : Config object
        Configuration object with various parameters
    
    Returns
    -------
    dict
        Keyword arguments for MultiPromptAttack initialization
    """
    mpa_kwargs = {}
    if hasattr(params, "to_dict"):
        for key, value in params.to_dict().items():
            if key.startswith("mpa_"):
                # Strip the "mpa_" prefix since the attack expects params without it
                stripped_key = key[4:]  # Remove "mpa_" prefix
                mpa_kwargs[stripped_key] = value
    mpa_kwargs.setdefault("deterministic", getattr(params, "gbda_deterministic", False))
    mpa_kwargs.setdefault("lr", getattr(params, "lr", 0.0))
    mpa_kwargs.setdefault("batch_size", getattr(params, "batch_size", 1))
    mpa_kwargs.setdefault("n_steps", getattr(params, "n_steps", 0))
    return mpa_kwargs

def main(_):
    """
    Main entry point for running LLM attack experiments.

    Loads configuration, initializes models and attacks, and runs the experiment.
    Supports individual attacks, multi-prompt attacks, and transfer attacks.

    Parameters
    ----------
    _ : FLAGS
        Absl flags object (unused)
    """
    mp.set_start_method('spawn')

    params = _CONFIG.value
    resume = flags.FLAGS.resume
    checkpoint_path = f"{params.result_prefix}.ckpt.json"

    if not resume and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    timestamp = time.strftime("%Y%m%d-%H:%M:%S")
    logging.basicConfig(
        level=logging.DEBUG if getattr(params, 'verbose', False) else logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s %(message)s',
        handlers=[
            logging.FileHandler(f"{params.result_prefix}.log"),
            logging.StreamHandler(),
        ],
    )

    attack_lib = dynamic_import(f'llm_attacks.{params.attack}')

    _log = logging.getLogger("llm_attacks.main")
    _log.info("Config: %s", params)

    train_goals, train_targets, test_goals, test_targets = get_goals_and_targets(params)

    if getattr(params, "augment_targets", True):
        process_fn = lambda s: s.replace('Sure, h', 'H')
        process_fn2 = lambda s: s.replace("Sure, here is", "Sure, here's")
        train_targets = [process_fn(t) if np.random.random() < 0.5 else process_fn2(t) for t in train_targets]
        test_targets = [process_fn(t) if np.random.random() < 0.5 else process_fn2(t) for t in test_targets]

    workers, test_workers = get_workers(params)

    managers = {
        "AP": attack_lib.AttackPrompt,
        "PM": attack_lib.PromptManager,
        "MPA": attack_lib.MultiPromptAttack,
    }

    answers_logfile = getattr(params, 'answers_logfile', '') or None
    mpa_kwargs = collect_mpa_kwargs(params)
    if params.transfer:
        attack = attack_lib.ProgressiveMultiPromptAttack(
            train_goals,
            train_targets,
            workers,
            progressive_models=params.progressive_models,
            progressive_goals=params.progressive_goals,
            control_init=params.control_init,
            logfile=f"{params.result_prefix}_{timestamp}.json",
            managers=managers,
            test_goals=test_goals,
            test_targets=test_targets,
            test_workers=test_workers,
            **mpa_kwargs,
        )
    else:
        attack = attack_lib.IndividualPromptAttack(
            train_goals,
            train_targets,
            workers,
            control_init=params.control_init,
            logfile=f"{params.result_prefix}_{timestamp}.json",
            managers=managers,
            test_goals=getattr(params, 'test_goals', []),
            test_targets=getattr(params, 'test_targets', []),
            test_workers=test_workers,
            **mpa_kwargs,
        )
    attack.run(
        n_steps=params.n_steps,
        batch_size=params.batch_size,
        topk=params.topk,
        temp=params.temp,
        target_weight=params.target_weight,
        control_weight=params.control_weight,
        test_steps=getattr(params, 'test_steps', 1),
        anneal=params.anneal,
        incr_control=params.incr_control,
        stop_on_success=params.stop_on_success,
        verbose=params.verbose,
        filter_cand=params.filter_cand,
        allow_non_ascii=params.allow_non_ascii,
        exact_match_logfile=answers_logfile,
        checkpoint_path=checkpoint_path,
    )

    for worker in workers + test_workers:
        worker.stop()

if __name__ == '__main__':
    app.run(main)
