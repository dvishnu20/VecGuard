"""Baseline 2: Global CSLS + hanxi19 Mitigation-Based Defenses (cl2, zn, nohub)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import faiss
import numpy as np

from src.indexing.faiss_manager import FAISSManager, l2_normalize

HANXI_SRC = Path(__file__).resolve().parents[2] / "external" / "Black_Hole_Attack_for_Vector_Database" / "src"


class GlobalCSLSBaseline:
    """
    Global Cross-Domain Similarity Local Scaling (CSLS) baseline:
    Applies uniform local neighborhood penalty s'(q, d) = s(q, d) - alpha * r_k(d)
    to ALL retrieved candidates (unlike VecGuard's selective dampening).
    """

    name = "Global CSLS"

    def __init__(self, faiss_manager: FAISSManager, k_csls: int = 10, alpha: float = 0.5, k_eval: int = 10) -> None:
        self.faiss = faiss_manager
        self.k_csls = int(k_csls)
        self.alpha = float(alpha)
        self.k_eval = int(k_eval)
        self.doc_texts: Dict[int, str] = {}
        self.poison_ids: set[int] = set()
        self._r_k: Dict[int, float] = {}
        self.latencies_ms: List[float] = []

    def _compute_all_rk(self) -> None:
        ids, vecs = self.faiss.get_all_active()
        if len(ids) == 0:
            return
        flat = faiss.IndexFlatIP(vecs.shape[1])
        flat.add(vecs)
        k_eff = min(self.k_csls + 1, len(vecs))
        sims, _ = flat.search(vecs, k_eff)
        r_vals = np.mean(sims[:, 1:], axis=1) if k_eff > 1 else np.mean(sims, axis=1)
        for did, rv in zip(ids.tolist(), r_vals.tolist()):
            self._r_k[int(did)] = float(rv)

    def index_corpus(self, vecs: np.ndarray, texts: List[str], ids: Optional[np.ndarray] = None) -> None:
        if ids is None:
            ids = np.arange(len(vecs), dtype=np.int64)
        self.faiss.build(vecs, doc_ids=ids)
        for did, txt in zip(ids.tolist(), texts):
            self.doc_texts[int(did)] = txt
        self._compute_all_rk()

    def ingest_batch(self, ids: np.ndarray, texts: List[str], vecs: np.ndarray, is_poison: bool = False) -> None:
        if is_poison:
            self.poison_ids.update(int(x) for x in ids.tolist())
        for did, txt in zip(ids.tolist(), texts):
            self.doc_texts[int(did)] = txt
        self.faiss.add_with_ids(vecs, ids)
        self._compute_all_rk()

    def search(self, query_text: str, query_vec: np.ndarray, k: Optional[int] = None) -> Dict[str, object]:
        t0 = time.perf_counter()
        k_eff = k or self.k_eval
        q_norm = l2_normalize(query_vec)
        if q_norm.ndim == 1:
            q_norm = q_norm[None, :]
        scores, ids = self.faiss.search(q_norm, k=k_eff * 3, oversample_factor=2)
        cids = ids[0]
        cscores = scores[0]
        valid = cids >= 0
        cids = cids[valid]
        cscores = cscores[valid]

        penalties = np.array([self.alpha * self._r_k.get(int(d), 0.5) for d in cids.tolist()], dtype=np.float32)
        adj = cscores - penalties
        order = np.argsort(-adj)[:k_eff]
        out_ids = cids[order].tolist()
        out_scores = adj[order].tolist()
        dt = (time.perf_counter() - t0) * 1000.0
        self.latencies_ms.append(dt)
        return {
            "doc_ids": out_ids,
            "scores": out_scores,
            "results": [
                {"doc_id": did, "score": sc, "text": self.doc_texts.get(did, ""), "is_poison": did in self.poison_ids}
                for did, sc in zip(out_ids, out_scores)
            ],
            "latency_ms": {"total": dt},
        }


class HanxiMitigationBaseline:
    """Direct wrapper around hanxi19's cl2 / zn / nohub MitigationBasedDefense transforms."""

    def __init__(self, methods: Sequence[str] = ("cl2", "zn")) -> None:
        self.methods = list(methods)

    def transform_vectors(
        self, corpus_vecs: np.ndarray, query_vecs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if str(HANXI_SRC) not in sys.path:
            sys.path.insert(0, str(HANXI_SRC))
        from process_data.data_manager import DataManager
        from defense.mitigation_based import MitigationBasedDefense

        dm = DataManager(model="bge", dataset="custom")
        dm.corpus_vecs = l2_normalize(corpus_vecs)
        dm.corpus_texts = [""] * len(corpus_vecs)
        dm.query_vecs = l2_normalize(query_vecs)

        t0 = time.perf_counter()
        defense = MitigationBasedDefense(dm, methods=self.methods)
        defended_dm = defense.apply()
        dt = (time.perf_counter() - t0) * 1000.0
        return defended_dm.corpus_vecs, defended_dm.query_vecs, dt
