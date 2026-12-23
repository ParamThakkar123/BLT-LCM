"""Losses shared by concept-space training and the concept-level LCM.

``info_nce`` is the cross-lingual alignment objective: an English sentence and
its Marathi translation must map to nearby concepts, and to concepts far from
the other sentences in the batch. Without it, an encoder trained only on
reconstruction learns one region of concept space per language, and the LCM
has to learn the whole translation as an unconstrained regression.

It is also used next to the LCM's MSE: pure MSE regression of a 1024-d target
is minimised in expectation by predicting the conditional mean, which a
decoder renders as generic text. The contrastive term rewards a prediction
that is closer to ITS reference than to the other references in the batch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """Symmetric InfoNCE over a batch of paired vectors ``a[i] <-> b[i]``.

    Cosine similarity, in-batch negatives. Returns a scalar; 0 for batch < 2
    (there are no negatives to contrast against).
    """
    if a.shape != b.shape or a.dim() != 2:
        raise ValueError(f"expected two [B, D] tensors, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.shape[0] < 2:
        return a.new_zeros(())
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    logits = a @ b.t() / temperature
    target = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


@torch.no_grad()
def retrieval_accuracy(a: torch.Tensor, b: torch.Tensor) -> float:
    """Fraction of rows whose nearest (cosine) ``b`` is their own pair."""
    if a.shape[0] == 0:
        return float("nan")
    sims = F.normalize(a.float(), dim=-1) @ F.normalize(b.float(), dim=-1).t()
    hits = sims.argmax(dim=1) == torch.arange(a.shape[0], device=a.device)
    return float(hits.float().mean())
