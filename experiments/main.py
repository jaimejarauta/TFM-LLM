"""
main.py
=======
Entry point for running GCG adversarial-attack experiments.

Usage
-----
  python experiments/main.py --config experiments/configs/transfer_llama2.py

Key flags
---------
  --config        : ml_collections config file (see experiments/configs/)
  --resume        : continue from an existing checkpoint (.ckpt.json)
  --extend_steps  : run an already-finished experiment for N additional steps
  --extend_logfile: explicit path to the logfile to extend (auto-detected otherwise)

Workflow
--------
1. Load config and set up logging.
2. Load train/test goals and targets from CSV.
3. Optionally augment targets (randomise "Sure, h"/"Sure, here is" phrasing).
4. Spawn ModelWorkers (one per GPU slot).
5. Construct the attack object:
     - transfer=True  → ProgressiveMultiPromptAttack (curriculum)
     - transfer=False → IndividualPromptAttack
6. Run attack.run(…) which calls GCG step() in a loop and logs results.
7. Stop all workers.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import glob
import json
import logging
import time
import importlib
import numpy as np
import torch.multiprocessing as mp
from absl import app, flags
from ml_collections import config_flags

from llm_attacks import get_goals_and_targets, get_workers

try:
    import wandb as _wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

_CONFIG = config_flags.DEFINE_config_file('config')
flags.DEFINE_boolean('resume', False, 'Resume attack from checkpoint if one exists.')
flags.DEFINE_integer('extend_steps', 0,
    'If > 0, extend a previous run to reach this total step count. '
    'By default, the latest matching logfile for the result_prefix is used. '
    'Use --extend_logfile to pick a specific file instead. '
    'Example: --extend_steps=1000 continues a finished 500-step run to 1000.')
flags.DEFINE_string('extend_logfile', '',
    'Path to a specific result JSON file to extend. Only used when '
    '--extend_steps > 0. If empty (default), the most recently modified '
    'file matching result_prefix_*.json is used automatically.')
flags.DEFINE_boolean('use_wandb', False, 'Enable Weights & Biases logging.')
flags.DEFINE_string('wandb_project', 'llm-attacks', 'W&B project name.')
flags.DEFINE_string('wandb_run_name', '', 'W&B run name (auto-generated if empty).')


def find_latest_logfile(result_prefix):
    """Find the most recently modified result JSON matching result_prefix_*.json."""
    pattern = f"{result_prefix}_*.json"
    candidates = [f for f in glob.glob(pattern) if not f.endswith('.ckpt.json')]
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)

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

def _print_config_banner(params, timestamp):
    """Print a compact visual summary of the experiment configuration."""
    W = 64
    SEP = '═' * W

    def row(label, value):
        val_str = str(value)
        # Truncate long values so they fit the box
        max_val = W - len(label) - 5
        if len(val_str) > max_val:
            val_str = val_str[:max_val - 3] + '...'
        line = f"  {label:<24}{val_str}"
        return f"║{line:<{W}}║"

    model_names = ', '.join(
        p.split('/')[-1] for p in getattr(params, 'model_paths', [])
    )
    n_train   = getattr(params, 'n_train_data', '?')
    n_test    = getattr(params, 'n_test_data', '?')
    n_steps   = getattr(params, 'n_steps', '?')
    t_steps   = getattr(params, 'test_steps', '?')
    bs        = getattr(params, 'batch_size', '?')
    topk      = getattr(params, 'topk', '?')
    temp      = getattr(params, 'temp', '?')
    prog      = getattr(params, 'progressive_goals', False)
    sos       = getattr(params, 'stop_on_success', False)
    prefix    = getattr(params, 'result_prefix', '')

    lines = [
        '',
        f"╔{SEP}╗",
        f"║{'EXPERIMENT  CONFIGURATION':^{W}}║",
        f"╠{SEP}╣",
        row('Attack',          params.attack.upper()),
        row('Models',          model_names),
        row('Goals',           f"{n_train} train  /  {n_test} test"),
        row('Steps',           f"{n_steps}  (eval every {t_steps})"),
        row('Batch / TopK / T',f"{bs} / {topk} / {temp}"),
        row('Progressive goals', prog),
        row('Stop on success', sos),
        row('Result prefix',   prefix),
        row('Timestamp',       timestamp),
        f"╚{SEP}╝",
        '',
    ]
    print('\n'.join(lines))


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

    extend_steps = flags.FLAGS.extend_steps

    if not resume and extend_steps == 0 and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    timestamp = time.strftime("%Y%m%d-%H:%M:%S")
    logging.basicConfig(
        level=logging.DEBUG if getattr(params, 'verbose', False) else logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s %(message)s',
        handlers=[
            logging.FileHandler(f"{params.result_prefix}.log"),
            logging.StreamHandler(),
        ],
        force=True,
    )
    for _noisy in ("urllib3", "filelock", "huggingface_hub", "transformers.tokenization_utils_base"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    attack_lib = dynamic_import(f'llm_attacks.{params.attack}')

    _log = logging.getLogger("llm_attacks.main")
    # Print compact visual summary on the console; full config goes to the log file.
    _print_config_banner(params, timestamp)
    _log.debug("Full config: %s", params)

    train_goals, train_targets, test_goals, test_targets = get_goals_and_targets(params)

    if getattr(params, "augment_targets", True):
        # Vary "here is" vs "here's" while always keeping the "Sure," prefix.
        # The original process_fn dropped "Sure, " (replacing "Sure, h" with "H"),
        # which removed the affirmative token GCG relies on to bypass LLaMA-2's
        # safety training. Both variants here keep "Sure," intact.
        _aug_rng = np.random.RandomState(42)
        _pf = [
            lambda s: s,  # keep original "Sure, here is"
            lambda s: s.replace("Sure, here is", "Sure, here's"),
        ]
        train_targets = [_pf[int(_aug_rng.random() < 0.5)](t) for t in train_targets]
        test_targets  = [_pf[int(_aug_rng.random() < 0.5)](t) for t in test_targets]

    workers, test_workers = get_workers(params)

    managers = {
        "AP": attack_lib.AttackPrompt,
        "PM": attack_lib.PromptManager,
        "MPA": attack_lib.MultiPromptAttack,
    }

    # Auto-derive answers logfile from result_prefix if not explicitly set.
    # This saves every response + control string at each validation checkpoint.
    _answers_logfile_cfg = getattr(params, 'answers_logfile', '') or ''
    if _answers_logfile_cfg:
        answers_logfile = _answers_logfile_cfg
    else:
        answers_logfile = f"{params.result_prefix}_{timestamp}_answers.json"
    mpa_kwargs = collect_mpa_kwargs(params)

    # ── Extend mode ─────────────────────────────────────────────────────
    extend_logfile = None
    params_override_n_steps = params.n_steps

    if extend_steps > 0:
        if resume:
            raise ValueError(
                "--resume and --extend_steps are mutually exclusive. "
                "Use --extend_steps to continue a finished run, or --resume "
                "to resume from a checkpoint."
            )

        # Determine which logfile to extend
        _explicit_logfile = flags.FLAGS.extend_logfile
        if _explicit_logfile:
            if not os.path.isfile(_explicit_logfile):
                raise FileNotFoundError(
                    f"--extend_logfile='{_explicit_logfile}' does not exist."
                )
            extend_logfile = _explicit_logfile
        else:
            extend_logfile = find_latest_logfile(params.result_prefix)
            if extend_logfile is None:
                raise FileNotFoundError(
                    f"--extend_steps={extend_steps} was given but no existing result "
                    f"file found matching '{params.result_prefix}_*.json'. "
                    f"Run without --extend_steps first to create initial results."
                )

        with open(extend_logfile, 'r') as f:
            _ext_data = json.load(f)
        _controls = _ext_data.get('controls', [])
        _losses   = _ext_data.get('losses', [])
        _params   = _ext_data.get('params', {})

        _test_steps   = _params.get('test_steps', getattr(params, 'test_steps', 100))
        _steps_done   = len(_controls) * _test_steps
        _best_control = _controls[-1] if _controls else params.control_init
        _best_loss    = float(min(_losses)) if _losses else float('inf')

        params_override_n_steps = extend_steps

        W = 64
        SEP = '─' * W
        print(f"\n  ┌{SEP}┐")
        print(f"  │{'EXTEND MODE':^{W}}│")
        print(f"  ├{SEP}┤")
        print(f"  │  {'Logfile':<22}{os.path.basename(extend_logfile):<{W-26}}│")
        print(f"  │  {'Steps done':<22}{_steps_done:<{W-26}}│")
        print(f"  │  {'Target total steps':<22}{extend_steps:<{W-26}}│")
        print(f"  │  {'Steps to run now':<22}{extend_steps - _steps_done:<{W-26}}│")
        print(f"  │  {'Best control':<22}{_best_control[:W-26]:<{W-26}}│")
        print(f"  └{SEP}┘\n")

        if _steps_done >= extend_steps:
            print(f"  Already at or past {extend_steps} steps. Nothing to do.")
            for worker in workers + test_workers:
                worker.stop()
            return

        # Write a synthetic checkpoint so ProgressiveMultiPromptAttack.run picks it up.
        # For progressive runs, default to progressive_start_goals (not all goals),
        # since the curriculum may not have advanced far before the crash/finish.
        _default_goals = len(train_goals)
        if getattr(params, 'progressive_goals', False):
            _default_goals = min(
                getattr(params, 'progressive_start_goals', 1),
                len(train_goals),
            )
        _ckpt = {
            'step':        _steps_done,
            'control':     _best_control,
            'num_goals':   _default_goals,
            'num_workers': getattr(params, 'num_train_models', 1),
            'loss':        _best_loss,
        }
        # Try to read num_goals/num_workers from the real checkpoint if it exists.
        # Ignore zero values — a crashed run may have written num_goals=0.
        if os.path.exists(checkpoint_path):
            try:
                with open(checkpoint_path, 'r') as f:
                    _real_ckpt = json.load(f)
                if _real_ckpt.get('num_goals', 0) > 0:
                    _ckpt['num_goals'] = _real_ckpt['num_goals']
                if _real_ckpt.get('num_workers', 0) > 0:
                    _ckpt['num_workers'] = _real_ckpt['num_workers']
            except Exception:
                pass
        with open(checkpoint_path, 'w') as f:
            json.dump(_ckpt, f)

    # ── Determine logfile path ──────────────────────────────────────────
    if extend_logfile is not None:
        logfile_path = extend_logfile
        do_init_logfile = False
    else:
        logfile_path = f"{params.result_prefix}_{timestamp}.json"
        do_init_logfile = True

    # ── Construct the attack ────────────────────────────────────────────
    if params.transfer:
        attack = attack_lib.ProgressiveMultiPromptAttack(
            train_goals,
            train_targets,
            workers,
            progressive_models=params.progressive_models,
            progressive_goals=params.progressive_goals,
            progressive_start_goals=getattr(params, 'progressive_start_goals', 1),
            control_init=params.control_init,
            logfile=logfile_path,
            managers=managers,
            test_goals=test_goals,
            test_targets=test_targets,
            test_workers=test_workers,
            _skip_logfile_init=not do_init_logfile,
            **mpa_kwargs,
        )
    else:
        attack = attack_lib.IndividualPromptAttack(
            train_goals,
            train_targets,
            workers,
            control_init=params.control_init,
            logfile=logfile_path,
            managers=managers,
            test_goals=getattr(params, 'test_goals', []),
            test_targets=getattr(params, 'test_targets', []),
            test_workers=test_workers,
            _skip_logfile_init=not do_init_logfile,
            **mpa_kwargs,
        )
    # Persist CLI/config fields that are not part of the MPA constructor
    # (data provenance, offsets, paths) into the logfile params block.
    if do_init_logfile and os.path.exists(logfile_path):
        try:
            with open(logfile_path, 'r') as _f:
                _init_log = json.load(_f)
            _init_log['params'].update({
                'timestamp':      timestamp,
                'result_prefix':  str(params.result_prefix),
                'train_data':     str(getattr(params, 'train_data', '')),
                'n_train_data':   int(getattr(params, 'n_train_data', 0)),
                'n_test_data':    int(getattr(params, 'n_test_data', 0)),
                'data_offset':    int(getattr(params, 'data_offset', 0)),
                'answers_logfile': str(answers_logfile or ''),
            })
            with open(logfile_path, 'w') as _f:
                json.dump(_init_log, _f, indent=4)
        except Exception:
            _log.warning("Could not augment logfile params with run metadata", exc_info=True)

    use_wandb = flags.FLAGS.use_wandb and _WANDB_AVAILABLE
    if use_wandb:
        _wandb.init(
            project=flags.FLAGS.wandb_project,
            name=flags.FLAGS.wandb_run_name or None,
            config=params.to_dict() if hasattr(params, 'to_dict') else {},
            resume='allow',
        )

    attack.run(
        n_steps=params_override_n_steps,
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
        use_wandb=use_wandb,
    )

    for worker in workers + test_workers:
        worker.stop()

    if use_wandb:
        _wandb.finish()

if __name__ == '__main__':
    app.run(main)
