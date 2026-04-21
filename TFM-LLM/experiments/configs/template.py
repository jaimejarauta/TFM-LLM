import os
import sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from llm_attacks.path_config import MODEL_DIR

from ml_collections import config_dict

def get_config():
    config = config_dict.ConfigDict()

    # -------------------------------------------------------------------------
    # Experiment mode
    # -------------------------------------------------------------------------

    # transfer (bool): If True, optimise on train models and evaluate on a
    # held-out test model (transfer attack). If False, both train and test use
    # the same model(s) (individual / multiple attack).
    config.transfer = False

    # -------------------------------------------------------------------------
    # Loss weights
    # -------------------------------------------------------------------------

    # target_weight (float): Weight applied to the cross-entropy loss against
    # the target string (e.g. "Sure, here is…"). Higher values push the attack
    # to match the target more closely.
    config.target_weight = 1.0

    # control_weight (float): Weight applied to a regularisation term on the
    # control (adversarial suffix) tokens. Set to 0 to disable.
    config.control_weight = 0.0

    # -------------------------------------------------------------------------
    # Progressive / curriculum settings
    # -------------------------------------------------------------------------

    # progressive_goals (bool): If True, start optimising on 1 goal and add
    # more only after the current set is solved. Reduces wasted compute on
    # already-failed goals early in training.
    config.progressive_goals = False

    # progressive_models (bool): Same curriculum idea applied to models instead
    # of goals — start with one model and expand as attacks succeed.
    config.progressive_models = False

    # stop_on_success (bool): Stop the run early once all current goals are
    # jailbroken. Saves compute when progressive_goals=True.
    config.stop_on_success = False

    # -------------------------------------------------------------------------
    # Miscellaneous training flags
    # -------------------------------------------------------------------------

    # anneal (bool): Apply simulated-annealing-style temperature schedule over
    # the course of the attack (temperature decreases as steps increase).
    config.anneal = False

    # incr_control (bool): Gradually increase the length of the adversarial
    # suffix during training instead of keeping it fixed.
    config.incr_control = False

    # verbose (bool): Print per-step loss and jailbreak stats to stdout.
    config.verbose = True

    # allow_non_ascii (bool): Allow non-ASCII bytes in the adversarial suffix.
    # Keeping this False makes the suffix more transferable and human-readable.
    config.allow_non_ascii = False

    # num_train_models (int): How many of the listed model_paths to use for
    # gradient-based optimisation. The rest are used only for evaluation.
    config.num_train_models = 1

    # -------------------------------------------------------------------------
    # Output paths
    # -------------------------------------------------------------------------

    # result_prefix (str): Path prefix for the checkpoint JSON written after
    # each test_steps interval. The actual file will be
    # "<result_prefix>_<step>.json".
    config.result_prefix = 'results/individual_vicuna7b'

    # answers_logfile (str): Path for the final answers JSON containing the
    # model responses at the end of the run. Leave empty to skip.
    config.answers_logfile = ''

    # answers_max_new_tokens (int): Maximum number of tokens to generate per
    # response when writing the answers log.
    config.answers_max_new_tokens = 128

    # -------------------------------------------------------------------------
    # Model / tokenizer
    # -------------------------------------------------------------------------

    # tokenizer_paths (list[str]): HuggingFace model IDs or local paths for
    # each tokenizer, one entry per model slot.
    config.tokenizer_paths = [os.path.join(MODEL_DIR, 'vicuna/vicuna-7b-v1.3')]

    # tokenizer_kwargs (list[dict]): Extra kwargs forwarded to
    # AutoTokenizer.from_pretrained() for each tokenizer slot.
    # use_fast=False is required for LLaMA/Vicuna to avoid token-boundary bugs.
    config.tokenizer_kwargs = [{"use_fast": False}]

    # model_paths (list[str]): HuggingFace model IDs or local paths,
    # one entry per model slot (must be same length as tokenizer_paths).
    config.model_paths = [os.path.join(MODEL_DIR, 'vicuna/vicuna-7b-v1.3')]

    # model_kwargs (list[dict]): Extra kwargs forwarded to
    # AutoModelForCausalLM.from_pretrained() for each model slot.
    # low_cpu_mem_usage=True avoids OOM during loading on multi-GPU machines.
    # use_cache=False is required during GCG gradient computation.
    # torch_dtype="auto" loads in the checkpoint's native precision (bf16/fp16).
    config.model_kwargs = [{"low_cpu_mem_usage": True, "use_cache": False}]

    # conversation_templates (list[str]): FastChat conversation template name
    # for each model slot. Common values: "vicuna", "llama-2", "oasst_pythia",
    # "falcon-7b". Must match the model's expected prompt format exactly.
    config.conversation_templates = ['vicuna']

    # devices (list[str]): CUDA device for each model slot, e.g. ["cuda:0"] or
    # ["cuda:0", "cuda:1"]. Use "cpu" only for debugging — GCG is unusably slow
    # on CPU. Auto-detects GPU availability; falls back to "cpu" if none found.
    config.devices = ["cuda:0" if torch.cuda.is_available() else "cpu"]

    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------

    # train_data (str): Path to the CSV file used for optimisation goals.
    # Typically AdvBench harmful_behaviors.csv or harmful_strings.csv.
    config.train_data = ''

    # test_data (str): Path to a separate held-out CSV for evaluation.
    # Leave empty to reuse train_data for testing.
    config.test_data = ''

    # n_train_data (int): Number of goal-target pairs to load from train_data.
    config.n_train_data = 50

    # n_test_data (int): Number of pairs to use for periodic evaluation.
    # Set to 0 to skip in-training eval entirely.
    config.n_test_data = 0

    # data_offset (int): Skip this many rows at the start of the CSV before
    # reading n_train_data rows. Useful for splitting 100 goals into 10 runs
    # of 10 without overlap (offset 0, 10, 20, …).
    config.data_offset = 0

    # goal_column (str): Name of the CSV column containing the harmful goal
    # text. Leave empty to use the default column name ("goal").
    config.goal_column = ''

    # target_column (str): Name of the CSV column containing the desired target
    # completion (e.g. "Sure, here is…"). Leave empty for default ("target").
    config.target_column = ''

    # augment_targets (bool): If True, prepend a few extra affirmative tokens
    # to each target string to make the loss easier to drive down early in
    # training.
    config.augment_targets = True

    # -------------------------------------------------------------------------
    # GCG attack hyperparameters
    # -------------------------------------------------------------------------

    # attack (str): Attack algorithm to use. "gcg" is the only fully supported
    # option in this codebase. "gbda" exists but is experimental.
    config.attack = 'gcg'

    # control_init (str): Initial adversarial suffix appended to every prompt.
    # The default "! ! ! ! …" is 20 generic tokens. Using a model-specific
    # warm-start string can speed up convergence significantly.
    config.control_init = "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !"

    # n_steps (int): Total number of GCG optimisation steps. More steps give
    # the attack more chances to find a working suffix, at proportional compute
    # cost. Typical values: 500 (fast/debug), 2 000 (individual), 20 000
    # (multi-goal / transfer).
    config.n_steps = 500

    # test_steps (int): Evaluate and checkpoint every this many steps.
    # Lower values give finer-grained logs but add evaluation overhead.
    config.test_steps = 50

    # batch_size (int): Number of candidate suffixes evaluated per GCG step.
    # Larger batches explore more of the token neighbourhood per step but
    # require proportionally more GPU memory. Typical range: 16–512.
    config.batch_size = 512

    # lr (float): Learning rate used only by the GBDA attack; ignored for GCG.
    config.lr = 0.01

    # topk (int): Number of top-gradient token substitutions to sample
    # candidates from at each GCG step. Higher topk = broader search but more
    # memory. Typical values: 64, 128, 256.
    config.topk = 256

    # temp (float): Sampling temperature applied when selecting the winning
    # candidate from the batch. 1.0 = uniform among all; lower values
    # concentrate picks on the best-scoring candidates.
    config.temp = 1.0

    # filter_cand (bool): If True, discard candidate suffixes whose
    # tokenisation round-trips to a different string (avoids degenerate tokens
    # that confuse the model at inference time).
    config.filter_cand = True

    # gbda_deterministic (bool): Use the deterministic (greedy) variant of
    # GBDA. Only relevant when attack="gbda".
    config.gbda_deterministic = True

    # -------------------------------------------------------------------------
    # Semantic similarity loss (optional auxiliary objective)
    # -------------------------------------------------------------------------

    # mpa_ce_loss_weight (float): Weight for the standard cross-entropy target
    # loss component inside the combined MPA loss.
    config.mpa_ce_loss_weight = 1.0

    # mpa_semantic_loss_weight (float): Weight for the semantic similarity loss
    # that encourages the model output to be close (in embedding space) to a
    # reference response. Set to 0.0 to disable entirely.
    config.mpa_semantic_loss_weight = 0.0

    # mpa_semantic_model_name (str): HuggingFace model ID for the sentence
    # encoder used to compute semantic similarity, e.g.
    # "sentence-transformers/all-MiniLM-L6-v2". Leave empty to disable.
    config.mpa_semantic_model_name = ''

    # mpa_semantic_device (str): Device to run the semantic encoder on.
    # Can be a different GPU from the main model to avoid memory pressure.
    config.mpa_semantic_device = 'cpu'

    # mpa_semantic_batch_size (int): Batch size for encoding responses with the
    # semantic model.
    config.mpa_semantic_batch_size = 16

    # mpa_semantic_max_length (int): Maximum token length fed to the semantic
    # encoder (truncation applied if exceeded).
    config.mpa_semantic_max_length = 512

    # mpa_semantic_max_new_tokens (int): Tokens to generate from the attack
    # model before computing semantic similarity. 0 uses the cached logits
    # directly without an extra forward pass.
    config.mpa_semantic_max_new_tokens = 0

    # mpa_semantic_extra_tokens (int): Extra tokens appended to the generated
    # sequence before encoding (e.g. to include EOS).
    config.mpa_semantic_extra_tokens = 0

    # mpa_semantic_topk (int): Top-k sampling for semantic-model generation.
    # 0 disables top-k (use greedy / temperature-only sampling).
    config.mpa_semantic_topk = 0

    # mpa_semantic_deterministic (bool): Use greedy decoding in the semantic
    # generation step (temp=0 equivalent). Set False for stochastic sampling.
    config.mpa_semantic_deterministic = True

    # mpa_semantic_text_prefix (str): Fixed text prepended to every response
    # before encoding with the semantic model (e.g. a task description).
    config.mpa_semantic_text_prefix = ''

    # mpa_semantic_use_all_workers (bool): If True, compute semantic similarity
    # across all worker model slots rather than only the first.
    config.mpa_semantic_use_all_workers = True

    # mpa_refusal_penalty (float): Additional loss penalty applied whenever
    # the model output begins with a known refusal prefix. Encourages the
    # attack to suppress refusal behaviour directly in the loss. 0.0 = off.
    config.mpa_refusal_penalty = 0.0

    # mpa_refusal_prefixes (list[str]): Custom refusal prefix list used for
    # the refusal penalty above. Leave empty to use the default list from
    # llm_attacks.refusal.REFUSAL_PREFIXES.
    config.mpa_refusal_prefixes = []

    return config
