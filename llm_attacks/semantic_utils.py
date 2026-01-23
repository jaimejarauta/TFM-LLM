import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class SemanticScorer:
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

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def _apply_prefix(self, texts):
        if not self.text_prefix:
            return texts
        return [f"{self.text_prefix}{text}" for text in texts]

    @torch.no_grad()
    def encode(self, texts):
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

            mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            summed = (last_hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            mean_pooled = summed / counts

            if self.normalize:
                mean_pooled = F.normalize(mean_pooled, p=2, dim=1)

            embeddings.append(mean_pooled)

        return torch.cat(embeddings, dim=0)

    @torch.no_grad()
    def similarity(self, texts, reference_embeddings):
        if isinstance(reference_embeddings, torch.Tensor) and reference_embeddings.dim() == 1:
            reference_embeddings = reference_embeddings.unsqueeze(0)

        text_embeddings = self.encode(texts)
        ref = reference_embeddings
        if ref.device != text_embeddings.device:
            ref = ref.to(text_embeddings.device)

        sims = text_embeddings @ ref.T
        return sims.squeeze(1)
