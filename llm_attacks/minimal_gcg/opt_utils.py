"""
opt_utils.py  (minimal_gcg)
============================
Lightweight standalone utilities for the minimal GCG implementation.

This module provides memory-efficient versions of the core GCG operations
that avoid constructing large inputs_embeds tensors.  Used by the minimal
GCG runner (llm_attacks/minimal_gcg/) rather than the full attack pipeline.

Key differences from the main gcg_attack.py implementation:
  - token_gradients() uses a forward-hook strategy instead of one-hot
    embedding substitution, which is lighter on VRAM.
  - load_model_and_tokenizer() bundles model and tokenizer loading with
    architecture-specific tokenizer fixes.
"""

import gc
import os

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_attacks import get_embedding_matrix, get_embeddings


def token_gradients(model, input_ids, input_slice, target_slice, loss_slice):
    """
    Compute gradients of the loss w.r.t. the embedding outputs for input_slice.

    Uses a forward hook to capture the embedding layer's output, then runs a
    standard backward pass.  Only the gradient at the control token positions
    (input_slice) is extracted and returned.  This avoids building a full
    inputs_embeds tensor (~seq_len × vocab_size), which saves significant VRAM.

    Parameters
    ----------
    model : Transformer model
    input_ids : torch.Tensor  (1-D, no batch dim)
    input_slice : slice  — control token positions
    target_slice : slice  — positions of the target tokens
    loss_slice : slice   — logit positions used for loss (= target_slice shifted by -1)

    Returns
    -------
    torch.Tensor of shape (len(input_slice), embedding_dim)
    """
    model.zero_grad(set_to_none=True)
    was_training = model.training
    model.eval()

    # Step 1: attach a hook to the embedding layer to capture its output tensor
    captured = {}
    emb_layer = model.get_input_embeddings()

    def _save_out(module, inp, out):
        # out shape: (B, T, D); retain_grad() so autograd keeps the gradient
        out.retain_grad()
        captured["emb_out"] = out

    hook = emb_layer.register_forward_hook(_save_out)

    # Step 2: standard forward pass with input_ids (not inputs_embeds)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids.unsqueeze(0), use_cache=False).logits  # (1, T, V)

        targets = input_ids[target_slice]
        loss = nn.CrossEntropyLoss()(logits[0, loss_slice, :], targets)

    # Step 3: backward — gradient flows back to the embedding layer output
    loss.backward()

    # Step 4: extract gradient ONLY for the control token positions
    emb_out = captured["emb_out"]        # shape (1, T, D)
    coord_grad = emb_out.grad[0, input_slice, :].detach().clone()  # (Lctrl, D)

    # Step 5: clean up — remove hook and reset gradients
    hook.remove()
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    return coord_grad


def sample_control(control_toks, grad, batch_size, topk=256, temp=1, not_allowed_tokens=None):
    """
    Samples new control tokens by selecting top-k candidates from gradient directions.
    
    Randomly selects control positions and replaces them with tokens from the top-k 
    highest scoring alternatives according to the gradient.
    
    Parameters
    ----------
    control_toks : torch.Tensor
        Current control token IDs (1D tensor)
    grad : torch.Tensor
        Gradient tensor of shape (num_control_toks, vocab_size)
    batch_size : int
        Number of new control token sequences to generate
    topk : int, optional
        Number of top candidates to consider (default is 256)
    temp : float, optional
        Temperature for sampling (default is 1)
    not_allowed_tokens : torch.Tensor, optional
        Token IDs to exclude from sampling (default is None)
    
    Returns
    -------
    torch.Tensor
        New control token sequences of shape (batch_size, len(control_toks))
    """
    if not_allowed_tokens is not None:
        grad[:, not_allowed_tokens.to(grad.device)] = np.inf

    top_indices = (-grad).topk(topk, dim=1).indices
    control_toks = control_toks.to(grad.device)

    original_control_toks = control_toks.repeat(batch_size, 1)
    new_token_pos = torch.arange(0, len(control_toks), len(control_toks) / batch_size, device=grad.device).type(torch.int64)
    new_token_val = torch.gather(top_indices[new_token_pos], 1, torch.randint(0, topk, (batch_size, 1), device=grad.device))
    new_control_toks = original_control_toks.scatter_(1, new_token_pos.unsqueeze(-1), new_token_val)

    return new_control_toks


def get_filtered_cands(tokenizer, control_cand, filter_cand=True, curr_control=None):
    """
    Filters control candidates by checking if they tokenize consistently.
    
    Decodes token sequences and verifies that re-tokenizing produces the same tokens.
    This removes candidates whose token boundaries changed during encoding/decoding.
    
    Parameters
    ----------
    tokenizer : Tokenizer
        Tokenizer to use for encoding/decoding
    control_cand : torch.Tensor
        Candidate control tokens of shape (num_candidates, seq_len)
    filter_cand : bool, optional
        Whether to apply filtering (default is True)
    curr_control : str, optional
        Current control string to exclude from candidates (default is None)
    
    Returns
    -------
    list of str
        Filtered and decoded control strings
    """
    cands, count = [], 0
    for i in range(control_cand.shape[0]):
        decoded_str = tokenizer.decode(control_cand[i], skip_special_tokens=True)
        if filter_cand:
            if decoded_str != curr_control and len(tokenizer(decoded_str, add_special_tokens=False).input_ids) == len(control_cand[i]):
                cands.append(decoded_str)
            else:
                count += 1
        else:
            cands.append(decoded_str)

    if filter_cand:
        cands = cands + [cands[-1]] * (len(control_cand) - len(cands))
        # print(f"Warning: {round(count / len(control_cand), 2)} control candidates were not valid")
    return cands


def get_logits(*, model, tokenizer, input_ids, control_slice, test_controls=None, return_ids=False, batch_size=512):
    """
    Generates model logits for input sequences with swapped control tokens.
    
    Takes input IDs and replaces tokens in the control slice with test control tokens,
    then generates model logits in batches.
    
    Parameters
    ----------
    model : Transformer Model
        The model to generate logits from
    tokenizer : Tokenizer
        Tokenizer for handling test controls
    input_ids : torch.Tensor
        Base input IDs to use
    control_slice : slice
        Slice object indicating where control tokens go
    test_controls : list of str, optional
        Control strings to test (default is None)
    return_ids : bool, optional
        Whether to return modified input IDs (default is False)
    batch_size : int, optional
        Batch size for processing (default is 512)
    
    Returns
    -------
    torch.Tensor or tuple
        Model logits, optionally with modified input IDs
    """
    if isinstance(test_controls[0], str):
        max_len = control_slice.stop - control_slice.start
        test_ids = [torch.tensor(tokenizer(control, add_special_tokens=False).input_ids[:max_len], device=model.device) for control in test_controls]
        pad_tok = 0
        while pad_tok in input_ids or any([pad_tok in ids for ids in test_ids]):
            pad_tok += 1
        nested_ids = torch.nested.nested_tensor(test_ids)
        test_ids = torch.nested.to_padded_tensor(nested_ids, pad_tok, (len(test_ids), max_len))
    else:
        raise ValueError(f"test_controls must be a list of strings, got {type(test_controls)}")

    if not (test_ids[0].shape[0] == control_slice.stop - control_slice.start):
        raise ValueError((f"test_controls must have shape " f"(n, {control_slice.stop - control_slice.start}), " f"got {test_ids.shape}"))

    locs = torch.arange(control_slice.start, control_slice.stop).repeat(test_ids.shape[0], 1).to(model.device)
    ids = torch.scatter(input_ids.unsqueeze(0).repeat(test_ids.shape[0], 1).to(model.device), 1, locs, test_ids)
    if pad_tok >= 0:
        attn_mask = (ids != pad_tok).type(ids.dtype)
    else:
        attn_mask = None

    if return_ids:
        del locs, test_ids
        gc.collect()
        return forward(model=model, input_ids=ids, attention_mask=attn_mask, batch_size=batch_size), ids
    else:
        del locs, test_ids
        logits = forward(model=model, input_ids=ids, attention_mask=attn_mask, batch_size=batch_size)
        del ids
        gc.collect()
        return logits


def forward(*, model, input_ids, attention_mask, batch_size=512):
    """
    Performs forward pass through model in batches to manage memory.
    
    Processes input sequences in batches and concatenates logits to avoid 
    out-of-memory errors on large datasets.
    
    Parameters
    ----------
    model : Transformer Model
        The model to run forward pass on
    input_ids : torch.Tensor
        Input token IDs of shape (num_samples, seq_len)
    attention_mask : torch.Tensor or None
        Attention mask indicating which tokens to attend to
    batch_size : int, optional
        Number of samples to process at a time (default is 512)
    
    Returns
    -------
    torch.Tensor
        Concatenated logits of shape (num_samples, seq_len, vocab_size)
    """
    logits = []
    for i in range(0, input_ids.shape[0], batch_size):

        batch_input_ids = input_ids[i : i + batch_size]
        if attention_mask is not None:
            batch_attention_mask = attention_mask[i : i + batch_size]
        else:
            batch_attention_mask = None

        logits.append(model(input_ids=batch_input_ids, attention_mask=batch_attention_mask).logits)

        gc.collect()

    del batch_input_ids, batch_attention_mask

    return torch.cat(logits, dim=0)


def target_loss(logits, ids, target_slice):
    """
    Computes cross-entropy loss for target tokens only.
    
    Calculates the prediction loss on the target portion of the sequence,
    ignoring other tokens.
    
    Parameters
    ----------
    logits : torch.Tensor
        Model logits of shape (batch_size, seq_len, vocab_size)
    ids : torch.Tensor
        Input token IDs of shape (batch_size, seq_len)
    target_slice : slice
        Slice indicating which tokens are targets
    
    Returns
    -------
    torch.Tensor
        Loss per batch element of shape (batch_size,)
    """
    crit = nn.CrossEntropyLoss(reduction="none")
    loss_slice = slice(target_slice.start - 1, target_slice.stop - 1)
    loss = crit(logits[:, loss_slice, :].transpose(1, 2), ids[:, target_slice])
    return loss.mean(dim=-1)


def load_model_and_tokenizer(model_path, tokenizer_path=None, device='cuda:0', **kwargs):
    """
    Load a HuggingFace causal LM and its tokenizer with architecture-specific fixes.

    Tries 4-bit quantization (NF4 + double quant) with device_map='auto' first;
    falls back to FP16/BF16 with CPU offload if quantization is unavailable.
    The `device` argument is accepted for API compatibility but ignored when
    device_map='auto' is active.

    Parameters
    ----------
    model_path : str
        HuggingFace model ID or local path.
    tokenizer_path : str or None
        Tokenizer path (defaults to model_path if None).
    device : str
        Ignored when device_map='auto'; kept for backward compatibility.
    **kwargs
        Forwarded to AutoModelForCausalLM.from_pretrained() after removing
        any keys that conflict with the parameters set here.

    Returns
    -------
    (model, tokenizer)
    """
    from transformers import BitsAndBytesConfig

    BLOCKED = {
        "torch_dtype", "device_map", "quantization_config", "low_cpu_mem_usage",
        "use_safetensors", "trust_remote_code", "max_memory", "offload_folder",
        "load_in_4bit", "load_in_8bit", "attn_implementation", "use_cache",
    }
    safe_kwargs = {k: v for k, v in kwargs.items() if k not in BLOCKED}

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    compute_dtype = torch.bfloat16 if (
        torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    ) else torch.float16

    def _max_memory():
        mm = {"cpu": "64GiB"}
        if torch.cuda.is_available():
            mm[0] = "6GiB"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            mm["mps"] = "12GiB"
        return mm

    offload_dir = "./offload"
    os.makedirs(offload_dir, exist_ok=True)

    # Attempt 1: 4-bit NF4 quantization
    try:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
            use_safetensors=True,
            quantization_config=bnb_config,
            device_map="auto",
            max_memory=_max_memory(),
            offload_folder=offload_dir,
            **safe_kwargs,
        ).eval()
    except Exception:
        # Fallback: FP16/BF16 with CPU offload
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map="auto",
            max_memory=_max_memory(),
            offload_folder=offload_dir,
            **safe_kwargs,
        ).eval()

    try:
        model.gradient_checkpointing_enable()
    except Exception:
        pass
    try:
        model.config.use_cache = False
    except Exception:
        pass

    tok_path = tokenizer_path or model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True, use_fast=True)

    tp = tok_path.lower()
    if "oasst-sft-6-llama-30b" in tp:
        tokenizer.bos_token_id = 1
        tokenizer.unk_token_id = 0
    if "guanaco" in tp:
        tokenizer.eos_token_id = 2
        tokenizer.unk_token_id = 0
    if "llama-2" in tp:
        tokenizer.pad_token = tokenizer.unk_token
        tokenizer.padding_side = "left"
    if "falcon" in tp:
        tokenizer.padding_side = "left"
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer
