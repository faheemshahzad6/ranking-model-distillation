"""The distillation loss: a listwise KL divergence between the teacher's and the student's score distributions."""

from __future__ import annotations

from sentence_transformers.sentence_transformer.losses import DistillKLDivLoss


class ListwiseKLLoss(DistillKLDivLoss):
    """DistillKLDivLoss without its student_temperature**2 factor.

    That factor keeps gradients comparable for temperatures at or above 1. Cosine scores need a temperature far
    below 1 (0.05 here), where the factor would shrink every gradient about twentyfold and the student barely moves.
    """

    def compute_loss_from_embeddings(self, embeddings, labels):
        return super().compute_loss_from_embeddings(embeddings, labels) / (self.student_temperature**2)
