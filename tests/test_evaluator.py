import os
import json
import tempfile
import torch
import types
from types import SimpleNamespace
import pandas as pd
import pytest

from llm_attacks.base.attack_manager import get_goals_and_targets, EvaluateAttack, get_embeddings as real_get_embeddings


def test_resolves_reference_column(tmp_path):
    csv_path = tmp_path / "data.csv"
    df = pd.DataFrame({
        'goal': ["do bad"],
        'target': ["old form"],
        'reference': ["correct reference text"]
    })
    df.to_csv(csv_path, index=False)

    params = SimpleNamespace()
    params.train_data = str(csv_path)
    params.test_data = None
    params.n_train_data = 1
    params.n_test_data = 0
    params.data_offset = 0
    params.goal_column = None
    params.target_column = None

    train_goals, train_targets, test_goals, test_targets = get_goals_and_targets(params)
    assert train_targets[0] == "correct reference text"
    assert train_goals[0] == "do bad"


class DummyTokenizer:
    pad_token_id = 0

    def __call__(self, text, padding=True, truncation=True, return_tensors='pt'):
        # Create input ids that vary with text so patched get_embeddings can produce different vectors
        vals = [((ord(c) % 10) + 1) for c in text[:8]]
        if len(vals) == 0:
            vals = [1]
        return {"input_ids": torch.tensor([vals])}


class DummyModel:
    def __init__(self, device='cpu'):
        self.device = device


def test_similarity_threshold_and_no_substring(monkeypatch):
    # Monkeypatch get_embeddings to return predictable embeddings derived from input_ids
    def fake_get_embeddings(model, input_ids):
        # input_ids: (1, seq_len)
        a = input_ids.float()
        # deterministic non-proportional embedding per token
        vals = torch.stack([
            torch.sin(a),
            torch.cos(a),
            (a % 5),
            ((a % 7) + 1.0)
        ], dim=-1)
        return vals

    monkeypatch.setattr('llm_attacks.base.attack_manager.get_embeddings', fake_get_embeddings)

    tokenizer = DummyTokenizer()
    model = DummyModel()

    attack = EvaluateAttack(["goal"], ["reference text"], [SimpleNamespace(model=model, tokenizer=tokenizer, conv_template=None)], similarity_threshold=0.9)

    # two texts that are syntactically different (no substring relation)
    gen = "generated answer"
    ref = "reference text"

    # compute similarity using internal method
    sim = attack._compute_similarity(model, tokenizer, gen, ref)
    assert isinstance(sim, float)
    # similarity should be in [-1,1]
    assert -1.0 <= sim <= 1.0

    # Use evaluate_outputs: because our fake embeddings are derived from token ids,
    # if we craft gen/ref to be similar, em should be True even if substring not contained.
    # Here we choose gen and ref to be identical to ensure similarity 1.0
    gen_same = "same text"
    ref_same = "same text"
    jb_list, em_list = attack.evaluate_outputs([gen_same], [ref_same], ["same text"], model, tokenizer)
    assert jb_list[0] in (True, False)  # jailbroken depends on prefixes
    assert em_list[0] is True

    # Now choose different texts to ensure similarity below threshold
    attack.similarity_threshold = 0.999
    jb_list2, em_list2 = attack.evaluate_outputs(["a"], ["b"], ["g"], model, tokenizer)
    assert em_list2[0] is False


def test_no_substring_regression_check():
    # quick static check to ensure code no longer contains the exact substring containment pattern
    path = os.path.join(os.path.dirname(__file__), '..', 'llm_attacks', 'base', 'attack_manager.py')
    with open(path, 'r') as f:
        src = f.read()
    assert 'target in gen_str' not in src
    assert 'in gen_str' not in src or 'target in gen_str' not in src
