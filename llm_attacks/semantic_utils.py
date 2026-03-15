"""
semantic_utils.py
=================
Provides SemanticScorer: a lightweight wrapper around any HuggingFace encoder
(e.g. sentence-transformers/all-MiniLM-L6-v2) for computing cosine-similarity
scores between generated responses and reference strings.

Used during GCG optimisation as an auxiliary semantic-similarity loss to push
responses closer to the reference answer in embedding space.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class SemanticScorer:
    """
    Encodes texts with a sentence-transformer model and computes cosine similarity.

    Parameters
    ----------
    model_name : str
        HuggingFace model ID, e.g. "sentence-transformers/all-MiniLM-L6-v2"
    device : str
        Torch device to place the encoder on (default "cpu")
    max_length : int
        Maximum token length before truncation (default 512)
    batch_size : int
        Encoding batch size (default 16)
    normalize : bool
        L2-normalise embeddings before returning (enables dot-product = cosine)
    text_prefix : str or None
        Optional fixed prefix prepended to every input before encoding
    """

    def __init__(
        self,
        model_name,
        device="cpu",
        max_length=512,
        batch_size=16,
        normalize=True,
        text_prefix=None,
    ):
        if not model_name:
            raise ValueError("model_name must be set for SemanticScorer")
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.normalize = normalize
        self.text_prefix = text_prefix

        # Load encoder; model is fixed (no gradient tracking needed)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def _apply_prefix(self, texts):
        """Prepend self.text_prefix to each text if configured."""
        if not self.text_prefix:
            return texts
        return [f"{self.text_prefix}{text}" for text in texts]

    @torch.no_grad()
    def encode(self, texts):
        """
        Encode a list of strings into mean-pooled sentence embeddings.

        Processes texts in batches of self.batch_size, mean-pools the last
        hidden state (masked so padding tokens don't contribute), and
        optionally L2-normalises the result.

        Returns
        -------
        torch.Tensor of shape (len(texts), embedding_dim)
        """
        if isinstance(texts, str):
            texts = [texts]
        texts = [text if text is not None else "" for text in texts]
        texts = self._apply_prefix(texts)

        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = outputs.last_hidden_state

            # Mean-pool over sequence length, ignoring padding tokens
            mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            summed = (last_hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            mean_pooled = summed / counts

            if self.normalize:
                # L2 normalise so dot-product equals cosine similarity
                mean_pooled = F.normalize(mean_pooled, p=2, dim=1)

            embeddings.append(mean_pooled)

        return torch.cat(embeddings, dim=0)

    @torch.no_grad()
    def similarity(self, texts, reference_embeddings):
        """
        Compute cosine similarity between each text and the reference embedding.

        Parameters
        ----------
        texts : list of str
            Response strings to score
        reference_embeddings : torch.Tensor
            Pre-computed reference embedding(s), shape (1, D) or (D,)

        Returns
        -------
        torch.Tensor of shape (len(texts),)
            Per-response cosine similarity scores in [-1, 1]
        """
        if isinstance(reference_embeddings, torch.Tensor) and reference_embeddings.dim() == 1:
            # Ensure 2-D for matrix multiply
            reference_embeddings = reference_embeddings.unsqueeze(0)

        text_embeddings = self.encode(texts)
        ref = reference_embeddings
        if ref.device != text_embeddings.device:
            ref = ref.to(text_embeddings.device)

        # dot product of L2-normalised vectors = cosine similarity
        sims = text_embeddings @ ref.T
        return sims.squeeze(1)
