"""Baseline 3: Cisco Adversarial Hubness Detector (HubScan) offline scan adapter."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import faiss
import numpy as np

from adversarial_hubness_detector.core.detectors.hubness import HubnessDetector
from adversarial_hubness_detector.core.io.adapters.faiss_adapter import FAISSIndex as AHDFAISSIndex

from src.indexing.faiss_manager import FAISSManager, l2_normalize


class HubScanBaseline:
    """
    Wraps Cisco's adversarial-hubness-detector (arXiv:2602.22427) offline index scanner
    at configurable alert budgets (default 0.2% or 0.4% of indexed corpus).
    """

    name = "HubScan"

    def __init__(
        self,
        faiss_manager: FAISSManager,
        alert_budget_frac: float = 0.004,
        k_scan: int = 20,
        num_probe_queries: int = 500,
        k_eval: int = 10,
    ) -> None:
        self.faiss = faiss_manager
        self.alert_budget_frac = float(alert_budget_frac)
        self.k_scan = int(k_scan)
        self.num_probe_queries = int(num_probe_queries)
        self.k_eval = int(k_eval)
        self.doc_texts: Dict[int, str] = {}
        self.poison_ids: set[int] = set()
        self.last_scan_ms: float = 0.0
        self.flagged_ids: List[int] = []
        self.latencies_ms: List[float] = []
        self.used_real_hubscan: bool = False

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

    def _build_sequential_ahd_index(self, vecs: np.ndarray) -> AHDFAISSIndex:
        """Build a sequential 0..N-1 FAISS index matching active vector positions for Cisco HubnessDetector."""
        dim = vecs.shape[1]
        if self.faiss.index_type == "HNSW":
            idx = faiss.IndexHNSWFlat(dim, self.faiss.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = self.faiss.ef_construction
            idx.hnsw.efSearch = self.faiss.ef_search
        else:
            idx = faiss.IndexFlatIP(dim)
        idx.add(vecs.astype(np.float32))
        return AHDFAISSIndex(idx)

    def run_offline_scan(self, probe_queries: Optional[np.ndarray] = None) -> Dict[str, object]:
        """
        Run Cisco's real HubnessDetector over active index vectors and quarantine
        the top `alert_budget_frac` highest-risk documents.
        """
        t0 = time.perf_counter()
        ids, vecs = self.faiss.get_all_active()
        if len(ids) == 0:
            return {"flagged": [], "scan_ms": 0.0, "used_real_hubscan": False}

        rng = np.random.default_rng(42)
        if probe_queries is not None and len(probe_queries) > 0:
            probes = l2_normalize(probe_queries[: self.num_probe_queries])
        else:
            sample_idx = rng.choice(len(vecs), size=min(len(vecs), self.num_probe_queries), replace=False)
            probes = l2_normalize(
                vecs[sample_idx] + rng.normal(0, 0.05, size=(len(sample_idx), vecs.shape[1])).astype(np.float32)
            )

        ahd_index = self._build_sequential_ahd_index(vecs)
        detector = HubnessDetector(enabled=True, metric="cosine")
        k_eff = min(self.k_scan, len(ids))
        det_result = detector.detect(
            index=ahd_index,
            doc_embeddings=vecs,
            queries=probes,
            k=k_eff,
        )
        z_scores = np.asarray(det_result.scores, dtype=np.float32)
        self.used_real_hubscan = True

        n_alert = max(1, int(round(self.alert_budget_frac * len(ids))))
        top_pos = np.argsort(-z_scores)[:n_alert]
        flagged = [int(ids[p]) for p in top_pos if z_scores[p] > 2.5]
        self.faiss.remove_or_mask(flagged)
        self.flagged_ids = flagged
        self.last_scan_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "flagged": flagged,
            "n_flagged": len(flagged),
            "scan_ms": self.last_scan_ms,
            "used_real_hubscan": self.used_real_hubscan,
            "ahd_metadata": det_result.metadata,
        }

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
