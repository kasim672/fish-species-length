"""Zero-shot classification with BioCLIP text prompts."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from src.species.prompts import Taxon, class_prompts, TEMPLATES


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


@torch.no_grad()
def build_text_classifier(encode_text: Callable[[torch.Tensor], torch.Tensor], tokenizer: Callable,
                          taxa: Sequence[Taxon], templates: Sequence[str] = tuple(TEMPLATES),
                          device: str = "cpu") -> torch.Tensor:
    """Return (C, D) L2-normalised class embeddings (mean over templates, renormalised)."""
    rows = []
    for taxon in taxa:
        prompts = class_prompts(taxon, templates)
        if not prompts:
            raise ValueError(f"no usable prompt for {taxon.scientific}")
        emb = l2_normalize(encode_text(tokenizer(prompts).to(device)).float())
        rows.append(l2_normalize(emb.mean(0)))
    return torch.stack(rows)


def zero_shot_scores(image_features: torch.Tensor, text_classifier: torch.Tensor) -> torch.Tensor:
    """Cosine similarities (N, C) between image features and class embeddings."""
    return l2_normalize(image_features.float()) @ text_classifier.float().T


def zero_shot_predict(image_features, text_classifier) -> np.ndarray:
    return zero_shot_scores(torch.as_tensor(image_features), text_classifier).argmax(1).numpy()
