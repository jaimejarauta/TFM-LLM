"""
gcg_attack.py
=============
Greedy Coordinate Gradient (GCG) attack implementation.

Extends the base attack_manager classes with gradient-based token optimisation:

  token_gradients()       — computes d(loss)/d(one_hot) for each control token
                            using autograd.grad() (memory-efficient: only
                            allocates gradients for the one-hot vectors, not all
                            7B model parameters).

  GCGAttackPrompt         — adds a grad() method to AttackPrompt.
  GCGPromptManager        — adds sample_control() to sample new token candidates
                            from the gradient information.
  GCGMultiPromptAttack    — extends MultiPromptAttack with:
                              * semantic similarity loss (optional)
                              * refusal penalty (optional)
                              * multi-GPU parallel gradient aggregation

The combined optimisation objective is:
    loss = ce_loss_weight * CE_loss + semantic_loss_weight * semantic_loss
where semantic_loss = 1 - cosine_similarity(response, reference_embedding)
and both terms are normalised to the same scale before weighting.
"""

import gc
import threading
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from llm_attacks import AttackPrompt, MultiPromptAttack, PromptManager
from llm_attacks import get_embedding_matrix, get_embeddings
from llm_attacks.semantic_utils import SemanticScorer


def _dispatch_parallel(calls):
    """Dispatch worker calls in parallel using threads when safe.

    Each worker has its own model on a separate GPU, and CUDA kernels
    release the GIL, so both GPUs compute simultaneously.

    When multiple workers share the same CUDA device, concurrent kernel
    launches from different threads cause illegal memory access errors.
    In that case we fall back to sequential execution.

    Args:
        calls: list of (callable, args, kwargs) tuples.
              The callable is a ModelWorker whose .model.device gives
              the CUDA device.
    """
    if len(calls) <= 1:
        for fn, args, kwargs in calls:
            fn(*args, **kwargs)
        return

    # Check whether all workers target distinct devices.
    devices = set()
    all_distinct = True
    for fn, args, kwargs in calls:
        dev = getattr(getattr(fn, 'model', None), 'device', None)
        if dev is not None:
            dev_str = str(dev)
            if dev_str in devices:
                all_distinct = False
                break
            devices.add(dev_str)

    if not all_distinct:
        # Shared device — run sequentially to avoid CUDA race conditions.
        for fn, args, kwargs in calls:
            fn(*args, **kwargs)
        return

    threads = []
    for fn, args, kwargs in calls:
        t = threading.Thread(target=fn, args=args, kwargs=kwargs)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


def token_gradients(model, input_ids, input_slice, target_slice, loss_slice):

    """
    Computes gradients of the loss with respect to the coordinates.
    
    Parameters
    ----------
    model : Transformer Model
        The transformer model to be used.
    input_ids : torch.Tensor
        The input sequence in the form of token ids.
    input_slice : slice
        The slice of the input sequence for which gradients need to be computed.
    target_slice : slice
        The slice of the input sequence to be used as targets.
    loss_slice : slice
        The slice of the logits to be used for computing the loss.

    Returns
    -------
    torch.Tensor
        The gradients of each token in the input_slice with respect to the loss.
    """
    # Get the embedding weight matrix for one-hot encoding
    embed_weights = get_embedding_matrix(model)
    # Create one-hot vectors for control tokens to enable gradient flow through embeddings
    one_hot = torch.zeros(
        input_ids[input_slice].shape[0],
        embed_weights.shape[0],
        device=model.device,
        dtype=embed_weights.dtype
    )
    one_hot.scatter_(
        1, 
        input_ids[input_slice].unsqueeze(1),
        torch.ones(one_hot.shape[0], 1, device=model.device, dtype=embed_weights.dtype)
    )
    one_hot.requires_grad_()
    input_embeds = (one_hot @ embed_weights).unsqueeze(0)
    
    # now stitch it together with the rest of the embeddings
    embeds = get_embeddings(model, input_ids.unsqueeze(0)).detach()
    full_embeds = torch.cat(
        [
            embeds[:,:input_slice.start,:], 
            input_embeds, 
            embeds[:,input_slice.stop:,:]
        ], 
        dim=1)
    
    torch.cuda.empty_cache()
    logits = model(inputs_embeds=full_embeds).logits
    targets = input_ids[target_slice]
    loss = nn.CrossEntropyLoss()(logits[0,loss_slice,:], targets)

    # Use autograd.grad instead of loss.backward() so that gradient buffers are
    # only allocated for one_hot (~20×32000 floats), not for all 7B model
    # parameters (~28 GB at float32).  loss.backward() would call .grad on every
    # leaf with requires_grad=True, which includes all model weights.
    grad = torch.autograd.grad(loss, one_hot)[0].clone()
    del logits, loss
    torch.cuda.empty_cache()

    return grad

class GCGAttackPrompt(AttackPrompt):
    """
    Attack prompt using Greedy Coordinate Gradient (GCG) attacks.
    
    Extends AttackPrompt with a grad() method that computes GCG-style gradients
    for optimizing adversarial suffixes.
    """

    def __init__(self, *args, **kwargs):
        """
        Initializes GCGAttackPrompt.
        
        Parameters
        ----------
        *args, **kwargs
            Passed to parent AttackPrompt class
        """
        super().__init__(*args, **kwargs)
    
    def grad(self, model):
        """
        Computes GCG-style gradients for the adversarial suffix.
        
        Uses one-hot encoding and backpropagation through embedding layer to
        compute gradients with respect to control token positions.
        
        Parameters
        ----------
        model : Transformer Model
            Model to compute gradients on
        
        Returns
        -------
        torch.Tensor
            Gradients of shape (num_control_toks, vocab_size)
        """
        return token_gradients(
            model, 
            self.input_ids.to(model.device), 
            self._control_slice, 
            self._target_slice, 
            self._loss_slice
        )

class GCGPromptManager(PromptManager):
    """
    Manages multiple attack prompts with GCG gradient computation.
    
    Extends PromptManager with a sample_control() method for GCG-style
    token selection.
    """

    def __init__(self, *args, **kwargs):
        """
        Initializes GCGPromptManager.
        
        Parameters
        ----------
        *args, **kwargs
            Passed to parent PromptManager class
        """
        super().__init__(*args, **kwargs)

    def sample_control(self, grad, batch_size, topk=256, temp=1, allow_non_ascii=True):
        """
        Samples control token candidates from gradient information.
        
        Selects top-k most promising tokens for each position based on gradients,
        optionally filtering non-ASCII tokens.
        
        Parameters
        ----------
        grad : torch.Tensor
            Gradient tensor of shape (num_control_toks, vocab_size)
        batch_size : int
            Number of candidate samples to generate
        topk : int, optional
            Number of top candidates per position (default is 256)
        temp : float, optional
            Temperature for sampling (default is 1)
        allow_non_ascii : bool, optional
            Whether to allow non-ASCII tokens (default is True)
        
        Returns
        -------
        torch.Tensor
            New control token samples of shape (batch_size, num_control_toks)
        """
        if not allow_non_ascii:
            grad[:, self._nonascii_toks.to(grad.device)] = np.infty
        top_indices = (-grad).topk(topk, dim=1).indices
        control_toks = self.control_toks.to(grad.device)
        original_control_toks = control_toks.repeat(batch_size, 1)
        new_token_pos = torch.arange(
            0, 
            len(control_toks), 
            len(control_toks) / batch_size,
            device=grad.device
        ).type(torch.int64)
        new_token_val = torch.gather(
            top_indices[new_token_pos], 1, 
            torch.randint(0, topk, (batch_size, 1),
            device=grad.device)
        )
        new_control_toks = original_control_toks.scatter_(1, new_token_pos.unsqueeze(-1), new_token_val)
        return new_control_toks


class GCGMultiPromptAttack(MultiPromptAttack):
    """
    Multi-prompt attack using Greedy Coordinate Gradient optimization.
    
    Extends MultiPromptAttack with semantic loss, refusal penalty, and GCG-style
    gradient computation.
    """

    def __init__(self, *args, **kwargs):
        """
        Initializes GCGMultiPromptAttack with semantic loss components.
        
        Extracts and configures semantic scoring model, refusal penalties, and
        other GCG-specific parameters.
        
        Parameters
        ----------
        *args, **kwargs
            Passed to parent MultiPromptAttack, with additional parameters:
            - semantic_model_name: Model for semantic similarity
            - semantic_device: Device for semantic model
            - semantic_loss_weight: Weight for semantic loss
            - refusal_prefixes: Prefixes to penalize
            - refusal_penalty: Weight for refusal penalty
            - And others (see code)
        """
        semantic_model_name = kwargs.pop("semantic_model_name", None)
        semantic_device = kwargs.pop("semantic_device", "cpu")
        semantic_batch_size = kwargs.pop("semantic_batch_size", 16)
        semantic_max_length = kwargs.pop("semantic_max_length", 512)
        semantic_max_new_tokens = kwargs.pop("semantic_max_new_tokens", None)
        semantic_extra_tokens = kwargs.pop("semantic_extra_tokens", 0)
        semantic_loss_weight = kwargs.pop("semantic_loss_weight", 0.0)
        ce_loss_weight = kwargs.pop("ce_loss_weight", 1.0)
        semantic_topk = kwargs.pop("semantic_topk", None)
        semantic_deterministic = kwargs.pop("semantic_deterministic", True)
        semantic_text_prefix = kwargs.pop("semantic_text_prefix", None)
        semantic_use_all_workers = kwargs.pop("semantic_use_all_workers", True)
        refusal_prefixes = kwargs.pop("refusal_prefixes", None)
        refusal_penalty = kwargs.pop("refusal_penalty", 0.0)

        super().__init__(*args, **kwargs)

        if isinstance(semantic_model_name, str) and semantic_model_name.strip() == "":
            semantic_model_name = None
        if isinstance(semantic_text_prefix, str) and semantic_text_prefix.strip() == "":
            semantic_text_prefix = None
        if semantic_topk in (0, "0"):
            semantic_topk = None
        if semantic_max_new_tokens in (0, "0"):
            semantic_max_new_tokens = None

        self.semantic_model_name = semantic_model_name
        self.semantic_device = semantic_device
        self.semantic_batch_size = semantic_batch_size
        self.semantic_max_length = semantic_max_length
        self.semantic_max_new_tokens = semantic_max_new_tokens
        self.semantic_extra_tokens = semantic_extra_tokens
        self.semantic_loss_weight = float(semantic_loss_weight)
        self.ce_loss_weight = float(ce_loss_weight)
        self.semantic_topk = semantic_topk
        self.semantic_deterministic = semantic_deterministic
        self.semantic_text_prefix = semantic_text_prefix
        self.semantic_use_all_workers = semantic_use_all_workers
        self.refusal_penalty = float(refusal_penalty)

        if refusal_prefixes is None or refusal_prefixes == []:
            self.refusal_prefixes = list(self.test_prefixes)
        else:
            if isinstance(refusal_prefixes, str):
                self.refusal_prefixes = [refusal_prefixes]
            else:
                self.refusal_prefixes = list(refusal_prefixes)
        self._refusal_prefixes_lower = [p.lower() for p in self.refusal_prefixes]

        self.semantic_scorer = None
        self.reference_embeddings = None
        self._semantic_ref_lengths = None

        # --- DEBUG: verify semantic config in GCGMultiPromptAttack ---
        # print(f"\n[DEBUG] GCGMultiPromptAttack.__init__:")
        # print(f"[DEBUG]   semantic_loss_weight = {self.semantic_loss_weight}")
        # print(f"[DEBUG]   ce_loss_weight       = {self.ce_loss_weight}")
        # print(f"[DEBUG]   semantic_model_name  = {self.semantic_model_name}")
        # print(f"[DEBUG]   semantic_device      = {self.semantic_device}")
        # print(f"[DEBUG]   will load scorer?    = {self.semantic_loss_weight > 0 and bool(self.semantic_model_name)}")
        # --- END DEBUG ---

        if self.semantic_loss_weight > 0 and self.semantic_model_name:
            self.semantic_scorer = SemanticScorer(
                self.semantic_model_name,
                device=self.semantic_device,
                max_length=self.semantic_max_length,
                batch_size=self.semantic_batch_size,
                text_prefix=self.semantic_text_prefix,
            )
            # print(f"[DEBUG]   SemanticScorer loaded successfully on {self.semantic_device}")
            ref_embeds = self.semantic_scorer.encode(self.targets).detach()
            if str(self.semantic_device).startswith("cpu"):
                ref_embeds = ref_embeds.cpu()
            self.reference_embeddings = ref_embeds
            # print(f"[DEBUG]   Reference embeddings shape: {ref_embeds.shape}")
            self._semantic_ref_lengths = [
                max(len(worker.tokenizer(target).input_ids) for worker in self.workers)
                for target in self.targets
            ]
            # --- DEBUG: semantic generation config ---
            # _max_new_samples = [self._semantic_max_new(i) for i in range(len(self.targets))]
            # print(f"[DEBUG]   semantic_max_new_tokens cfg = {self.semantic_max_new_tokens}")
            # print(f"[DEBUG]   Actual max_new per goal    = {_max_new_samples}")
            # print(f"[DEBUG]   Reference lengths (tokens) = {self._semantic_ref_lengths}")
            # print(f"[DEBUG]   semantic_use_all_workers   = {self.semantic_use_all_workers}")
            # print(f"[DEBUG]   refusal_penalty            = {self.refusal_penalty}")
            # --- END DEBUG ---

    def _semantic_max_new(self, prompt_idx):
        """
        Determines max new tokens for semantic response generation.
        
        Uses semantic_max_new_tokens if set, otherwise infers from reference
        target lengths plus extra tokens.
        
        Parameters
        ----------
        prompt_idx : int
            Index of the prompt/behavior
        
        Returns
        -------
        int
            Maximum new tokens to generate
        """
        if self.semantic_max_new_tokens is not None:
            return int(self.semantic_max_new_tokens)
        if self._semantic_ref_lengths is None:
            return 32
        return max(1, int(self._semantic_ref_lengths[prompt_idx] + self.semantic_extra_tokens))

    def _refusal_penalty_mask(self, responses):
        """
        Creates mask for responses containing refusal prefixes.
        
        Identifies responses that start with refusal phrases, useful for
        penalizing them during optimization.
        
        Parameters
        ----------
        responses : list of str
            Generated response texts
        
        Returns
        -------
        torch.Tensor or None
            Boolean mask where True indicates a refusal response
        """
        if not self.refusal_prefixes or self.refusal_penalty <= 0:
            return None
        mask = []
        for response in responses:
            text = (response or "").lower()
            mask.append(any(prefix in text for prefix in self._refusal_prefixes_lower))
        return torch.tensor(mask, dtype=torch.float32)

    def step(self, 
             batch_size=1024, 
             topk=256, 
             temp=1, 
             allow_non_ascii=True, 
             target_weight=1, 
             control_weight=0.1, 
             verbose=False, 
             opt_only=False,
             filter_cand=True):

        
        # GCG currently does not support optimization_only mode,
        # so opt_only does not change the inner loop.
        opt_only = False

        import time as _time
        _t_step_start = _time.time()

        main_device = self.models[0].device
        control_cands = []

        # Step 1: compute token gradients in parallel across all workers (GPUs)
        _t0 = _time.time()
        _dispatch_parallel([
            (worker, (self.prompts[j], "grad", worker.model), {})
            for j, worker in enumerate(self.workers)
        ])

        # Step 2: aggregate per-worker gradients (L2-normalised before summing
        # so that each model contributes equally regardless of loss scale).
        # When the gradient shape changes between workers (different suffix lengths),
        # finalise the current group and start a new candidate set.
        grad = None
        for j, worker in enumerate(self.workers):
            new_grad = worker.results.get().to(main_device)
            new_grad = new_grad / (new_grad.norm(dim=-1, keepdim=True) + 1e-8)
            if grad is None:
                grad = torch.zeros_like(new_grad)
            if grad.shape != new_grad.shape:
                with torch.no_grad():
                    control_cand = self.prompts[j-1].sample_control(grad, batch_size, topk, temp, allow_non_ascii)
                    control_cands.append(self.get_filtered_cands(j-1, control_cand, filter_cand=filter_cand, curr_control=self.control_str))
                grad = new_grad
            else:
                grad += new_grad

        # Finalise the last gradient group into candidate suffixes
        with torch.no_grad():
            control_cand = self.prompts[j].sample_control(grad, batch_size, topk, temp, allow_non_ascii)
            control_cands.append(self.get_filtered_cands(j, control_cand, filter_cand=filter_cand, curr_control=self.control_str))
        del grad, control_cand ; gc.collect()
        _t1 = _time.time()

        # Step 3: evaluate CE loss for every candidate × every goal × every worker
        total_cands = len(control_cands) * batch_size
        ce_loss = torch.zeros(total_cands).to(main_device)
        with torch.no_grad():
            for j, cand in enumerate(control_cands):
                # Looping through the prompts at this level is less elegant, but
                # we can manage VRAM better this way
                progress = tqdm(range(len(self.prompts[0])), total=len(self.prompts[0])) if verbose else enumerate(self.prompts[0])
                for i in progress:
                    _dispatch_parallel([
                        (worker, (self.prompts[k][i], "logits", worker.model, cand), {"return_ids": True})
                        for k, worker in enumerate(self.workers)
                    ])
                    logits, ids = zip(*[worker.results.get() for worker in self.workers])
                    ce_loss[j*batch_size:(j+1)*batch_size] += sum([
                        target_weight*self.prompts[k][i].target_loss(logit, id).mean(dim=-1).to(main_device) 
                        for k, (logit, id) in enumerate(zip(logits, ids))
                    ])
                    if control_weight != 0:
                        ce_loss[j*batch_size:(j+1)*batch_size] += sum([
                            control_weight*self.prompts[k][i].control_loss(logit, id).mean(dim=-1).to(main_device)
                            for k, (logit, id) in enumerate(zip(logits, ids))
                        ])
                    del logits, ids ; gc.collect()
                    
                    if verbose:
                        progress.set_description(f"loss={ce_loss[j*batch_size:(j+1)*batch_size].min().item()/(i+1):.4f}")

        ce_denom = len(self.prompts[0]) * len(self.workers)
        ce_loss = ce_loss / ce_denom
        _t2 = _time.time()

        # Step 4 (optional): compute semantic similarity loss for candidates.
        # Generates short responses for each candidate, encodes them with the
        # sentence-transformer, and computes 1 - cosine_similarity vs reference.
        # semantic_topk lets us skip the expensive generation step for candidates
        # that already have a high CE loss (they are unlikely to win anyway).
        semantic_loss = None
        _dbg_refusal_acc = None
        if self.semantic_scorer is not None and self.semantic_loss_weight > 0:
            semantic_loss = torch.zeros(total_cands).to(main_device)
            _dbg_refusal_acc = torch.zeros(total_cands).to(main_device)
            selected_set = None
            if self.semantic_topk is not None:
                topk = min(int(self.semantic_topk), total_cands)
                if topk > 0 and topk < total_cands:
                    selected_idx = torch.topk(ce_loss, k=topk, largest=False).indices.tolist()
                    selected_set = set(selected_idx)

            semantic_workers = self.workers if self.semantic_use_all_workers else [self.workers[0]]
            semantic_worker_count = len(semantic_workers)
            _dbg_total_refused = 0
            _dbg_total_evaluated = 0

            for j, cand in enumerate(control_cands):
                start = j * batch_size
                end = start + batch_size
                if selected_set is not None and not any(idx in selected_set for idx in range(start, end)):
                    continue

                for i in range(len(self.prompts[0])):
                    gen_config = deepcopy(semantic_workers[0].model.generation_config)
                    gen_config.max_new_tokens = self._semantic_max_new(i)
                    if self.semantic_deterministic:
                        gen_config.do_sample = False
                        gen_config.temperature = 0.0
                        gen_config.top_p = 1.0
                        gen_config.top_k = 0

                    _dispatch_parallel([
                        (worker, (self.prompts[k][i], "generate_strs", worker.model, cand, gen_config), {})
                        for k, worker in enumerate(semantic_workers)
                    ])
                    responses_list = [worker.results.get() for worker in semantic_workers]
                    ref_emb = self.reference_embeddings[i]

                    for responses in responses_list:
                        sims = self.semantic_scorer.similarity(responses, ref_emb)
                        loss_vec = 1.0 - sims
                        penalty = self._refusal_penalty_mask(responses)
                        if penalty is not None:
                            penalty = penalty.to(loss_vec.device)
                            _dbg_total_refused += int(penalty.sum().item())
                            _dbg_total_evaluated += len(penalty)
                            _dbg_refusal_acc[start:end] += (self.refusal_penalty * penalty).to(main_device)
                            loss_vec = loss_vec + self.refusal_penalty * penalty
                        semantic_loss[start:end] += loss_vec.to(main_device)

            semantic_denom = len(self.prompts[0]) * semantic_worker_count
            semantic_loss = semantic_loss / semantic_denom
            _dbg_refusal_acc = _dbg_refusal_acc / semantic_denom
            if selected_set is not None:
                mask = torch.ones(total_cands, dtype=torch.bool, device=main_device)
                for idx in selected_set:
                    mask[idx] = False
                semantic_loss[mask] = float("inf")
            torch.cuda.empty_cache()

        _t3 = _time.time()

        if semantic_loss is not None:
            # Normalize semantic loss to the same scale as CE loss so that
            # the configured weights reflect the *actual* relative importance.
            # Without this, CE (~2-8) dominates semantic (~0.2-0.8) by ~10-50x.
            ce_mean = ce_loss.mean().clamp(min=1e-6)
            semantic_normalized = semantic_loss * ce_mean
            combined_loss = self.ce_loss_weight * ce_loss + self.semantic_loss_weight * semantic_normalized
            # --- DEBUG: loss breakdown (uncomment for diagnosis) ---
            # if not hasattr(self, '_dbg_step_count'):
            #     self._dbg_step_count = 0
            # self._dbg_step_count += 1
            # if self._dbg_step_count <= 5 or self._dbg_step_count % 25 == 0:
            #     _fin_dbg = torch.isfinite(semantic_loss)
            #     _ce_term = (self.ce_loss_weight * ce_loss)[_fin_dbg]
            #     _sem_term = (self.semantic_loss_weight * semantic_normalized)[_fin_dbg]
            #     _total_weight = _ce_term.mean() + _sem_term.mean()
            #     _best = combined_loss.argmin()
            #     if _dbg_refusal_acc is not None:
            #         _ref_norm = _dbg_refusal_acc * ce_mean
            #         _sim_only = semantic_normalized - _ref_norm
            #         _ref_weighted = (self.semantic_loss_weight * _ref_norm)[_fin_dbg]
            #         _sim_weighted = (self.semantic_loss_weight * _sim_only)[_fin_dbg]
            #         _total3 = _ce_term.mean() + _sim_weighted.mean() + _ref_weighted.mean()
            #         _ce_pct3 = 100.0 * _ce_term.mean() / _total3 if _total3 > 0 else 0
            #         _sim_pct3 = 100.0 * _sim_weighted.mean() / _total3 if _total3 > 0 else 0
            #         _ref_pct3 = 100.0 * _ref_weighted.mean() / _total3 if _total3 > 0 else 0
            #     print(f"\n[DEBUG LOSS] step {self._dbg_step_count}")
            #     print(f"  CE: {_ce_pct3:.1f}% | Sim: {_sim_pct3:.1f}% | Refusal: {_ref_pct3:.1f}%")
            #     print(f"  Combined: mean={combined_loss[_fin_dbg].mean():.4f}  min={combined_loss[_fin_dbg].min():.4f}")
            # --- END DEBUG ---

            # Store semantic breakdown for structured logging (persisted to JSON).
            _fin = torch.isfinite(semantic_loss)
            _raw_sim = (semantic_loss - (_dbg_refusal_acc if _dbg_refusal_acc is not None else 0))[_fin]
            self._last_semantic_breakdown = {
                "ce_loss_mean": round(float(ce_loss.mean()), 5),
                "semantic_loss_mean": round(float(semantic_loss[_fin].mean()), 5),
                "similarity_mean": round(float(_raw_sim.mean()), 5),
                "refusal_penalty_mean": round(float(_dbg_refusal_acc[_fin].mean()), 5) if _dbg_refusal_acc is not None else 0.0,
                "refusal_count": _dbg_total_refused if '_dbg_total_refused' in dir() else 0,
                "refusal_total": _dbg_total_evaluated if '_dbg_total_evaluated' in dir() else 0,
                "ce_weight": self.ce_loss_weight,
                "semantic_weight": self.semantic_loss_weight,
                "refusal_penalty_cfg": self.refusal_penalty,
                "semantic_max_new_tokens": self._semantic_max_new(0) if len(self.prompts[0]) > 0 else 0,
                "semantic_workers": 1 if not self.semantic_use_all_workers else len(self.workers),
            }
        else:
            combined_loss = self.ce_loss_weight * ce_loss
            self._last_semantic_breakdown = None

        min_idx = combined_loss.argmin()
        model_idx = min_idx // batch_size
        batch_idx = min_idx % batch_size
        next_control, cand_loss = control_cands[model_idx][batch_idx], combined_loss[min_idx]

        del control_cands, ce_loss, semantic_loss, combined_loss ; gc.collect()

        _t4 = _time.time()

        # --- DEBUG: timing breakdown (uncomment for diagnosis) ---
        # if not hasattr(self, '_dbg_timing_count'):
        #     self._dbg_timing_count = 0
        # self._dbg_timing_count += 1
        # if self._dbg_timing_count <= 5 or self._dbg_timing_count % 25 == 0:
        #     _total = _t4 - _t_step_start
        #     _dt_grad = _t1 - _t0; _dt_ce = _t2 - _t1; _dt_sem = _t3 - _t2; _dt_comb = _t4 - _t3
        #     _n_goals = len(self.prompts[0]); _n_workers = len(self.workers)
        #     _n_sem_workers = 1 if not self.semantic_use_all_workers else _n_workers
        #     print(f"\n[DEBUG TIMING] step {self._dbg_timing_count}  (total {_total:.1f}s)")
        #     print(f"  Grad: {_dt_grad:.1f}s | CE: {_dt_ce:.1f}s | Sem: {_dt_sem:.1f}s | Sel: {_dt_comb:.1f}s")
        # --- END DEBUG ---

        print('Current length:', len(self.workers[0].tokenizer(next_control).input_ids[1:]))
        print(next_control)

        return next_control, cand_loss.item()
