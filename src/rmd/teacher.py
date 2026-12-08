"""The teacher: a cross-encoder that reads query and passage together and returns one relevance logit."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import torch

from rmd.retrieval import device, sync

TEACHER_MAX_LENGTH = 512


def load_teacher(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name, device=device(), max_length=TEACHER_MAX_LENGTH, model_kwargs={"dtype": torch.float16})


def score_pairs(model, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> tuple[np.ndarray, float]:
    """Raw logits (no sigmoid) in input order, plus wall-clock seconds.

    Pairs are scored longest-first so each batch pads to a similar length; logits keep the teacher's full spread.
    """
    order = np.argsort([-(len(q) + len(d)) for q, d in pairs])
    sync()
    start = time.perf_counter()
    scores = model.predict(
        [pairs[i] for i in order],
        batch_size=batch_size,
        activation_fn=torch.nn.Identity(),
        show_progress_bar=False,
    )
    sync()
    seconds = time.perf_counter() - start
    out = np.empty(len(pairs), dtype=np.float32)
    out[order] = np.asarray(scores, dtype=np.float32)
    return out, seconds
