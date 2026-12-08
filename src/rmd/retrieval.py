"""First-stage retrieval: the dense student over the full corpus, and BM25 as a second candidate source."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import torch

# bge-small-en-v1.5 is trained with this instruction on short queries for passage retrieval.
QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
STUDENT_MAX_LENGTH = 256


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sync() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def load_student(name_or_path: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name_or_path, device=device(), prompts={"query": QUERY_PROMPT, "document": ""})
    model.max_seq_length = STUDENT_MAX_LENGTH
    return model


def encode_corpus(model, texts: Sequence[str], batch_size: int = 128) -> tuple[torch.Tensor, float]:
    """Encode documents longest-first (less padding per batch) and return embeddings in the original order."""
    order = np.argsort([-len(t) for t in texts])
    sync()
    start = time.perf_counter()
    emb = model.encode_document(
        [texts[i] for i in order], batch_size=batch_size, normalize_embeddings=True, convert_to_tensor=True
    )
    sync()
    seconds = time.perf_counter() - start
    out = torch.empty_like(emb)
    out[torch.as_tensor(order, device=emb.device)] = emb
    return out, seconds


def encode_queries(model, texts: Sequence[str], batch_size: int = 128) -> torch.Tensor:
    return model.encode_query(list(texts), batch_size=batch_size, normalize_embeddings=True, convert_to_tensor=True)


def dense_search(
    query_emb: torch.Tensor, doc_emb: torch.Tensor, k: int, chunk: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k by cosine similarity, in query chunks to bound memory."""
    idx, val = [], []
    for start in range(0, query_emb.shape[0], chunk):
        scores = query_emb[start : start + chunk] @ doc_emb.T
        top = torch.topk(scores, k=min(k, doc_emb.shape[0]), dim=1)
        idx.append(top.indices.cpu().numpy())
        val.append(top.values.float().cpu().numpy())
    return np.concatenate(idx), np.concatenate(val)


class Bm25:
    def __init__(self, texts: Sequence[str]):
        import bm25s
        import Stemmer

        self._bm25s = bm25s
        self._stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(list(texts), stopwords="en", stemmer=self._stemmer, show_progress=False)
        self.retriever = bm25s.BM25()
        self.retriever.index(tokens, show_progress=False)

    def search(self, queries: Sequence[str], k: int) -> np.ndarray:
        tokens = self._bm25s.tokenize(
            list(queries), stopwords="en", stemmer=self._stemmer, return_ids=False, show_progress=False
        )
        docs, _ = self.retriever.retrieve(tokens, k=k, show_progress=False)
        return np.asarray(docs)
