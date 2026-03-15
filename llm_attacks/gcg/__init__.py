"""
llm_attacks.gcg
===============
Public API for the GCG (Greedy Coordinate Gradient) attack module.

Re-exports GCG-specific classes under the standard names expected by the
attack framework (AttackPrompt, PromptManager, MultiPromptAttack) so that
main.py can import them dynamically with:

    attack_lib = importlib.import_module('llm_attacks.gcg')
    attack_lib.MultiPromptAttack  # → GCGMultiPromptAttack
"""

# GCG-specific implementations (extend the base classes in attack_manager.py)
from .gcg_attack import GCGAttackPrompt as AttackPrompt
from .gcg_attack import GCGPromptManager as PromptManager
from .gcg_attack import GCGMultiPromptAttack as MultiPromptAttack

# Use the base progressive/individual runners unchanged (no GCG-specific logic needed)
from llm_attacks import ProgressiveMultiPromptAttack
from llm_attacks import IndividualPromptAttack