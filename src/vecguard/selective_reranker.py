"""Layer 3: Conditional Cross-Encoder Semantic Verification Gate (Pre-RAG Path)."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class SelectiveReranker:
    """
    Conditional Cross-Encoder verification gate using cross-encoder/ms-marco-MiniLM-L-6-v2.
    Invoked ONLY on candidates in the borderline anomaly zone [tau_warn, tau_block).
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        tau_warn: float = 0.35,
        tau_block: float = 0.85,
        tau_ce: float = -2.5,
        batch_size: int = 16,
        device: Optional[str] = None,
        use_lexical_fallback_if_unavailable: bool = True,
    ) -> None:
        self.model_name = model_name
        self.tau_warn = float(tau_warn)
        self.tau_block = float(tau_block)
        self.tau_ce = float(tau_ce)
        self.batch_size = int(batch_size)
        self.device = device
        self.use_lexical_fallback_if_unavailable = use_lexical_fallback_if_unavailable
        self._model = None
        self._using_fallback = False

    def _load(self) -> None:
        if self._model is not None or self._using_fallback:
            return
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        except Exception:
            if not self.use_lexical_fallback_if_unavailable:
                raise
            self._using_fallback = True

    def predict_scores(self, query_text: str, doc_texts: Sequence[str]) -> np.ndarray:
        """Score (query_text, doc_text) pairs via CrossEncoder (or lightweight token-overlap fallback)."""
        if len(doc_texts) == 0:
            return np.zeros(0, dtype=np.float32)
        self._load()
        if self._model is not None:
            pairs = [(query_text, txt) for txt in doc_texts]
            scores = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
            return np.asarray(scores, dtype=np.float32)

        # Deterministic offline fallback (maps Jaccard token overlap to logit-like range [-6, +4])
        q_tokens = set(query_text.lower().split())
        out = []
        for txt in doc_texts:
            d_tokens = set(txt.lower().split())
            if not q_tokens or not d_tokens:
                out.append(-5.0)
            else:
                jacc = len(q_tokens & d_tokens) / float(len(q_tokens | d_tokens))
                out.append(-4.5 + 10.0 * jacc)
        return np.asarray(out, dtype=np.float32)

    def calibrate(self, positive_pairs: Sequence[Tuple[str, str]], false_drop_rate: float = 0.01) -> float:
        """Calibrate tau_ce on clean positive (q, d+) pairs at target false-drop rate."""
        if not positive_pairs:
            return self.tau_ce
        self._load()
        if self._model is not None:
            scores = np.asarray(
                self._model.predict(list(positive_pairs), batch_size=self.batch_size, show_progress_bar=False),
                dtype=np.float32,
            )
        else:
            scores = np.array(
                [self.predict_scores(q, [d])[0] for q, d in positive_pairs],
                dtype=np.float32,
            )
        self.tau_ce = float(np.quantile(scores, false_drop_rate))
        return self.tau_ce

    def verify_borderline(
        self,
        query_text: str,
        borderline_ids: List[int],
        doc_texts_map: Dict[int, str],
    ) -> Tuple[set[int], Dict[int, float], float]:
        """
        Evaluate borderline doc_ids with the CrossEncoder.
        Returns (pruned_ids, ce_scores_by_id, latency_ms).
        """
        if not borderline_ids:
            return set(), {}, 0.0

        t0 = time.perf_counter()
        valid_ids = [did for did in borderline_ids if did in doc_texts_map]
        texts = [doc_texts_map[did] for did in valid_ids]
        scores = self.predict_scores(query_text, texts)

        pruned: set[int] = set()
        score_map: Dict[int, float] = {}
        for did, sc in zip(valid_ids, scores.tolist()):
            score_map[did] = float(sc)
            if sc < self.tau_ce:
                pruned.add(did)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return pruned, score_map, latency_ms
