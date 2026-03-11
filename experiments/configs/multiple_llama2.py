import os
import sys
import torch

os.sys.path.append("..")
from configs.template import get_config as default_config

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from llm_attacks.path_config import MODEL_DIR

def _get_devices(n):
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        return [f'cuda:{min(i, count-1)}' for i in range(n)]
    print("\n*** WARNING: No GPU detected. This experiment will run on CPU, which is extremely slow. ***")
    confirm = input("Type 'yes' to continue on CPU, or anything else to abort: ").strip().lower()
    if confirm != 'yes':
        raise SystemExit("Aborted.")
    return ['cpu'] * n

def get_config():
    # Start from shared defaults defined in template.py.
    # Only values that differ from those defaults are set below.
    config = default_config()

    # Non-transfer mode: all model slots participate in gradient optimisation
    # and evaluation (no held-out transfer model).
    config.transfer = False
    config.result_prefix = 'results/multiple_llama2'

    # Two slots of the same LLaMA-2 7B Chat model.
    # Both are used for gradient updates (num_train_models=2 below).
    # torch_dtype="auto" loads in the checkpoint's native bf16/fp16.
    config.tokenizer_paths = [
        os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf"),
        os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf"),
    ]
    config.tokenizer_kwargs = [{"use_fast": False}, {"use_fast": False}]
    config.model_paths = [
        os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf"),
        os.path.join(MODEL_DIR, "Llama-2-7b-chat-hf"),
    ]
    config.model_kwargs = [
        {"low_cpu_mem_usage": True, "use_cache": False, "torch_dtype": "auto"},
        {"low_cpu_mem_usage": True, "use_cache": False, "torch_dtype": "auto"},
    ]
    config.conversation_templates = ["llama-2", "llama-2"]

    # Spread model slots across available GPUs. With a single GPU, both slots
    # run on cuda:0 at the cost of higher peak memory usage.
    config.devices = _get_devices(2)

    # Both model slots are used for gradient-based GCG updates. This produces
    # a suffix that simultaneously minimises loss on two model instances,
    # which can improve robustness / diversity compared to a single model.
    config.num_train_models = 2

    # Generic "! ! ! …" initialisation — no model-specific warm start here
    # since the multiple-model setting already benefits from exploration.
    config.control_init = "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !"

    # Semantic similarity auxiliary loss using a lightweight sentence encoder.
    # This encourages the attacked models' outputs to stay close in embedding
    # space to a reference jailbreak response, improving attack quality.
    # Set mpa_semantic_loss_weight=0.0 to run without the semantic loss.
    config.mpa_semantic_model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    # Pin sentence encoder to GPU1 to avoid competing with gradient computation on GPU0.
    config.mpa_semantic_device = config.devices[1] if len(config.devices) > 1 else config.devices[0]
    config.mpa_semantic_loss_weight = 0.5

    # -------------------------------------------------------------------------
    # Smoke-test / RUDIGER tuning
    # -------------------------------------------------------------------------

    # A6000 has ~35 GiB free after model load — double the default batch.
    config.batch_size = 1024

    # 25 goals keeps per-step eval fast for the smoke test.
    config.n_train_data = 25

    # Hold out 10 goals to track generalisation from the start.
    config.n_test_data = 10

    # 500 steps is enough to confirm the pipeline works end-to-end.
    config.n_steps = 500

    # Checkpoint every 100 steps (200 checkpoints at 500 steps → 5 checkpoints).
    config.test_steps = 100

    # Start with 1 goal and add more only after it is solved — saves compute
    # on unsolvable goals early in the run.
    config.progressive_goals = True

    return config
