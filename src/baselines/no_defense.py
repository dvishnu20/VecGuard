"""Baseline 1: Raw FAISS retrieval with no defense."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from src.indexing.faiss_manager import FAISSManager, l2_normalize


class NoDefenseBaseline:
    """Unprotected FAISS retrieval wrapper."""

    name = "No Defense"

    def __init__(self, faiss_manager: FAISSManager, k_eval: int = 10) -> None:
        self.faiss = faiss_manager
        self.k_eval = int(k_eval)
        self.doc_texts: Dict[int, str] = {}
        self.poison_ids: set[int] = set()
        self.latencies_ms: List[float] = []

    def index_corpus(self, vecs: np.ndarray, texts: List[str], ids: Optional[np.ndarray] = None) -> None:
        if ids is None:
            ids = np.arange(len(vecs), dtype=np.int64)
        self.faiss.build(vecs, doc_ids=ids)
        for did, txt in zip(ids.tolist(), texts):
            self.doc_texts[int(did)] = txt

    def ingest_batch(self, ids: np.ndarray, texts: List[str], vecs: np.ndarray, is_poison: bool = False) -> None:
        if is_poison:
            self.poison_ids.update(int(x) for x in ids.tolist())
        for did, txt in zip(ids.tolist(), texts):
            self.doc_texts[int(did)] = txt
        self.faiss.add_with_ids(vecs, ids)

    def search(self, query_text: str, query_vec: np.ndarray, k: Optional[int] = None) -> Dict[str, object]:
        t0 = time.perf_counter()
        k_eff = k or self.k_eval
        q_norm = l2_normalize(query_vec)
        if q_norm.ndim == 1:
            q_norm = q_norm[None, :]
        scores, ids = self.faiss.search(q_norm, k=k_eff, oversample_factor=2)
        dt = (time.perf_counter() - t0) * 1000.0
        self.latencies_ms.append(dt)
        valid = ids[0] >= 0
        out_ids = ids[0][valid].tolist()
        out_scores = scores[0][valid].tolist()
        return {
            "doc_ids": out_ids,
            "scores": out_scores,
            "results": [
                {"doc_id": did, "score": sc, "text": self.doc_texts.get(did, ""), "is_poison": did in self.poison_ids}
                for did, sc in zip(out_ids, out_scores)
            ],
            "latency_ms": {"total": dt},
        }
