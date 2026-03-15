"""
llm_attacks
===========
Core library for Greedy Coordinate Gradient (GCG) adversarial attacks on LLMs.

Public API
----------
- AttackPrompt            : single prompt + adversarial suffix wrapper
- PromptManager           : manages a list of AttackPrompts for one model
- MultiPromptAttack       : optimises a shared suffix over multiple goals
- ProgressiveMultiPromptAttack : curriculum-style multi-goal attack
- IndividualPromptAttack  : separate optimisation per goal/behavior
- EvaluateAttack          : offline evaluation using a pre-computed controls log
- REFUSAL_PREFIXES        : canonical list of refusal-detection phrases
- is_refusal / label_responses : refusal-detection helpers
- get_embedding_*         : architecture-agnostic embedding utilities
- get_goals_and_targets   : CSV loader for AdvBench-style datasets
- get_workers             : spawns Worker processes, one per GPU slot
"""

__version__ = '0.0.1'

from .refusal import REFUSAL_PREFIXES, is_refusal, label_responses

from .base.attack_manager import (
    AttackPrompt,
    PromptManager,
    MultiPromptAttack,
    IndividualPromptAttack,
    ProgressiveMultiPromptAttack,
    EvaluateAttack,
    get_embedding_layer,
    get_embedding_matrix,
    get_embeddings,
    get_nonascii_toks,
    get_goals_and_targets,
    get_workers,
    load_reference_token_cache,
    get_cached_reference_tokens,
    infer_tokenizer_name
)