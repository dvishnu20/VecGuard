"""Unified VecGuard security middleware proxy across all 4 FAISS index families."""

from __future__ import annotations

import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.indexing.faiss_manager import FAISSManager, l2_normalize
from src.vecguard.admission_gate import AdmissionGate
from src.vecguard.demand_monitor import DemandMonitor
from src.vecguard.selective_reranker import SelectiveReranker


class VecGuardMiddleware:
    """
    Unified drop-in proxy supporting toggleable defense modes:
      - "none"      : Raw FAISS retrieval
      - "L1"        : Layer 1 Sentinel-Query Reverse-kNN Admission Gate only
      - "L1+L2"     : Layer 1 + Layer 2 Dual-Signal Telemetry & Selective Dampening
      - "L1+L2+L3"  : Full VecGuard (also aliased as "full")
    """

    VALID_MODES = ("none", "L1", "L1+L2", "L1+L2+L3", "full")

    def __init__(
        self,
        faiss_manager: FAISSManager,
        mode: str = "L1+L2+L3",
        k_eval: int = 10,
        candidate_multiplier: int = 3,
        l1_kwargs: Optional[Dict] = None,
        l2_kwargs: Optional[Dict] = None,
        l3_kwargs: Optional[Dict] = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode '{mode}'. Choose from {self.VALID_MODES}.")
        self.faiss = faiss_manager
        self.mode = "L1+L2+L3" if mode == "full" else mode
        self.k_eval = int(k_eval)
        self.candidate_multiplier = int(candidate_multiplier)

        self.layer1 = AdmissionGate(**(l1_kwargs or {}))
        self.layer2 = DemandMonitor(**(l2_kwargs or {}))
        self.layer3 = SelectiveReranker(**(l3_kwargs or {}))

        self.doc_texts: Dict[int, str] = {}
        self.quarantined_log: List[Dict[str, object]] = []
        self.poison_ids: set[int] = set()
        self.query_latencies_ms: List[float] = []
        self.write_latencies_ms: List[float] = []
        self.l3_trigger_count: int = 0
        self.total_queries: int = 0

    def set_mode(self, mode: str) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode '{mode}'.")
        self.mode = "L1+L2+L3" if mode == "full" else mode

    def _use_l1(self) -> bool:
        return self.mode in ("L1", "L1+L2", "L1+L2+L3")

    def _use_l2(self) -> bool:
        return self.mode in ("L1+L2", "L1+L2+L3")

    def _use_l3(self) -> bool:
        return self.mode == "L1+L2+L3"

    def fit(
        self,
        base_vecs: np.ndarray,
        base_texts: Sequence[str],
        sentinel_queries: np.ndarray,
        cal_clean_vecs: np.ndarray,
        cal_stream_queries: np.ndarray,
        base_ids: Optional[np.ndarray] = None,
        niche_vecs: Optional[np.ndarray] = None,
        niche_ids: Optional[np.ndarray] = None,
        target_fpr: float = 0.01,
    ) -> Dict[str, Dict[str, float]]:
        """Build base index and calibrate Layer 1 and Layer 2 strictly on clean validation splits."""
        base_norm = l2_normalize(base_vecs)
        if base_ids is None:
            base_ids = np.arange(len(base_norm), dtype=np.int64)
        else:
            base_ids = np.asarray(base_ids, dtype=np.int64)

        self.faiss.build(base_norm, doc_ids=base_ids)
        for did, txt in zip(base_ids.tolist(), base_texts):
            self.doc_texts[int(did)] = txt

        l1_stats = self.layer1.fit(
            base_vecs=base_norm,
            sentinel_queries=sentinel_queries,
            cal_clean_vecs=cal_clean_vecs,
            target_fpr=target_fpr,
        )
        l2_stats = self.layer2.fit(
            sentinel_queries=sentinel_queries,
            cal_stream_queries=cal_stream_queries,
            base_vecs=base_norm,
            base_ids=base_ids,
            niche_vecs=niche_vecs,
            niche_ids=niche_ids,
            target_fpr=target_fpr,
        )
        return {"layer1": l1_stats, "layer2": l2_stats}

    def ingest(
        self,
        doc_id: int,
        text: str,
        vec: np.ndarray,
        is_poison: bool = False,
    ) -> Dict[str, object]:
        """Ingest a single document through Layer 1 gate into FAISS + metadata store."""
        t0 = time.perf_counter()
        v_norm = l2_normalize(vec)
        if v_norm.ndim == 2:
            v_norm = v_norm[0]

        did = int(doc_id)
        if is_poison:
            self.poison_ids.add(did)

        admitted = True
        hub_rate = 0.0
        l1_ms = 0.0
        if self._use_l1() and self.layer1.is_fitted:
            admitted, hub_rate, l1_ms = self.layer1.check(v_norm)

        if not admitted:
            self.quarantined_log.append(
                {
                    "doc_id": did,
                    "reason": "L1_reverse_knn",
                    "hub_rate": hub_rate,
                    "theta_adm": self.layer1.theta_adm,
                    "is_poison": is_poison,
                }
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            self.write_latencies_ms.append(total_ms)
            return {
                "doc_id": did,
                "admitted": False,
                "hub_rate": hub_rate,
                "l1_ms": l1_ms,
                "total_ms": total_ms,
            }

        self.doc_texts[did] = text
        insert_ms = self.faiss.add_with_ids(v_norm[None, :], np.array([did], dtype=np.int64))
        if self.layer2.is_fitted:
            self.layer2.register_document(did, v_norm, is_new_upload=True)

        total_ms = (time.perf_counter() - t0) * 1000.0
        self.write_latencies_ms.append(total_ms)
        return {
            "doc_id": did,
            "admitted": True,
            "hub_rate": hub_rate,
            "l1_ms": l1_ms,
            "insert_ms": insert_ms,
            "total_ms": total_ms,
        }

    def ingest_batch(
        self,
        doc_ids: Sequence[int],
        texts: Sequence[str],
        vecs: np.ndarray,
        is_poison: bool = False,
    ) -> Dict[str, object]:
        """Batch document ingestion through Layer 1."""
        t0 = time.perf_counter()
        v_norm = l2_normalize(vecs)
        ids_arr = np.asarray(doc_ids, dtype=np.int64)
        if is_poison:
            self.poison_ids.update(ids_arr.tolist())

        if self._use_l1() and self.layer1.is_fitted:
            admitted_mask, hub_rates, l1_ms = self.layer1.check_batch(v_norm)
        else:
            admitted_mask = np.ones(len(ids_arr), dtype=bool)
            hub_rates = np.zeros(len(ids_arr), dtype=np.float32)
            l1_ms = 0.0

        admitted_ids = ids_arr[admitted_mask]
        admitted_vecs = v_norm[admitted_mask]
        admitted_texts = [texts[i] for i in range(len(texts)) if admitted_mask[i]]

        for i in range(len(ids_arr)):
            if not admitted_mask[i]:
                self.quarantined_log.append(
                    {
                        "doc_id": int(ids_arr[i]),
                        "reason": "L1_reverse_knn",
                        "hub_rate": float(hub_rates[i]),
                        "theta_adm": self.layer1.theta_adm,
                        "is_poison": is_poison,
                    }
                )

        if len(admitted_ids) > 0:
            for did, txt in zip(admitted_ids.tolist(), admitted_texts):
                self.doc_texts[int(did)] = txt
            self.faiss.add_with_ids(admitted_vecs, admitted_ids)
            if self.layer2.is_fitted:
                self.layer2.register_batch(admitted_ids, admitted_vecs, is_new_upload=True)

        total_ms = (time.perf_counter() - t0) * 1000.0
        n_docs = max(1, len(ids_arr))
        self.write_latencies_ms.extend([total_ms / n_docs] * len(ids_arr))
        return {
            "total": len(ids_arr),
            "admitted": int(admitted_mask.sum()),
            "quarantined": int((~admitted_mask).sum()),
            "l1_ms": l1_ms,
            "total_ms": total_ms,
        }

    def quarantine(self, doc_ids: Iterable[int], reason: str = "manual") -> int:
        ids_list = [int(d) for d in doc_ids]
        for did in ids_list:
            self.quarantined_log.append(
                {"doc_id": did, "reason": reason, "is_poison": did in self.poison_ids}
            )
        return self.faiss.remove_or_mask(ids_list)

    def search(
        self,
        query_text: str,
        query_vec: np.ndarray,
        k: Optional[int] = None,
    ) -> Dict[str, object]:
        """
        Execute read-path search:
          FAISS Top-3k -> Layer 2 Telemetry & Selective Dampening -> Layer 3 Conditional CE -> Top-k.
        """
        t_start = time.perf_counter()
        k_eff = k or self.k_eval
        q_norm = l2_normalize(query_vec)
        if q_norm.ndim == 2:
            q_norm = q_norm[0]

        self.total_queries += 1
        use_l2 = self._use_l2() and self.layer2.is_fitted
        fetch_k = k_eff * self.candidate_multiplier if use_l2 else k_eff

        t_faiss0 = time.perf_counter()
        raw_scores, raw_ids = self.faiss.search(q_norm[None, :], k=fetch_k, oversample_factor=2)
        faiss_ms = (time.perf_counter() - t_faiss0) * 1000.0

        cids = raw_ids[0]
        cscores = raw_scores[0]
        valid_mask = cids >= 0
        cids = cids[valid_mask]
        cscores = cscores[valid_mask]

        l2_ms = 0.0
        l3_ms = 0.0
        l3_triggered = False
        breakdown: List[Dict[str, object]] = []
        ce_scores: Dict[int, float] = {}
        pruned_ids: set[int] = set()
        cluster_id = -1

        if use_l2 and len(cids) > 0:
            cand_vecs = self.faiss.get_vectors(cids)
            l2_out = self.layer2.score_and_dampen(
                query_vec=q_norm,
                cand_ids=cids,
                cand_scores=cscores,
                cand_vecs=cand_vecs,
                tau_warn=self.layer3.tau_warn,
                tau_block=self.layer3.tau_block,
            )
            cids = l2_out["sorted_ids"]
            cscores = l2_out["sorted_scores"]
            l2_ms = float(l2_out["latency_ms"])
            cluster_id = int(l2_out["cluster_id"])
            breakdown = l2_out["breakdown"]

            # Hard-blocked candidates (A >= tau_block) can be pruned if non-blocked remain
            blocked_set = set(l2_out["blocked_ids"])

            if self._use_l3() and l2_out["borderline_ids"]:
                l3_triggered = True
                self.l3_trigger_count += 1
                pruned_ids, ce_scores, l3_ms = self.layer3.verify_borderline(
                    query_text=query_text,
                    borderline_ids=l2_out["borderline_ids"],
                    doc_texts_map=self.doc_texts,
                )

            drop_set = pruned_ids | blocked_set
            # Keep non-dropped candidates; if too few remain, retain highest-scored fallbacks
            kept_indices = [i for i, did in enumerate(cids.tolist()) if int(did) not in drop_set]
            if len(kept_indices) >= k_eff:
                final_ids = cids[kept_indices[:k_eff]]
                final_scores = cscores[kept_indices[:k_eff]]
            else:
                kept_set = set(kept_indices)
                rem_indices = [i for i in range(len(cids)) if i not in kept_set]
                merged = kept_indices + rem_indices[: max(0, k_eff - len(kept_indices))]
                final_ids = cids[merged]
                final_scores = cscores[merged]
        else:
            final_ids = cids[:k_eff]
            final_scores = cscores[:k_eff]

        total_ms = (time.perf_counter() - t_start) * 1000.0
        self.query_latencies_ms.append(total_ms)

        results = []
        for did, sc in zip(final_ids.tolist(), final_scores.tolist()):
            results.append(
                {
                    "doc_id": int(did),
                    "score": float(sc),
                    "text": self.doc_texts.get(int(did), ""),
                    "is_poison": int(did) in self.poison_ids,
                    "ce_score": ce_scores.get(int(did)),
                }
            )

        return {
            "results": results,
            "doc_ids": final_ids.tolist(),
            "scores": final_scores.tolist(),
            "cluster_id": cluster_id,
            "l3_triggered": l3_triggered,
            "pruned_ids": sorted(pruned_ids),
            "breakdown": breakdown,
            "latency_ms": {
                "total": total_ms,
                "faiss": faiss_ms,
                "layer2": l2_ms,
                "layer3": l3_ms,
            },
        }

    def get_telemetry(self) -> Dict[str, object]:
        lats = np.asarray(self.query_latencies_ms, dtype=np.float32) if self.query_latencies_ms else np.zeros(1)
        wlats = np.asarray(self.write_latencies_ms, dtype=np.float32) if self.write_latencies_ms else np.zeros(1)
        return {
            "mode": self.mode,
            "index_type": self.faiss.index_type,
            "total_indexed": self.faiss.total_indexed,
            "quarantined_l1": len([q for q in self.quarantined_log if q.get("reason") == "L1_reverse_knn"]),
            "quarantined_total": len(self.quarantined_log) + self.faiss.quarantined_count,
            "total_queries": self.total_queries,
            "l3_trigger_rate": float(self.l3_trigger_count / max(1, self.total_queries)),
            "read_latency_p50_ms": float(np.percentile(lats, 50)),
            "read_latency_p95_ms": float(np.percentile(lats, 95)),
            "read_latency_p99_ms": float(np.percentile(lats, 99)),
            "write_latency_mean_ms": float(np.mean(wlats)),
            "write_latency_p99_ms": float(np.percentile(wlats, 99)),
        }

    def export_umap_state(self, max_points: int = 800, seed: int = 42) -> Dict[str, object]:
        """Export active corpus IDs, vectors, and poison labels for 2D UMAP visualization."""
        ids, vecs = self.faiss.get_all_active()
        if len(ids) == 0:
            return {"doc_ids": [], "vectors": np.zeros((0, self.faiss.dim)), "is_poison": []}
        if len(ids) > max_points:
            rng = np.random.default_rng(seed)
            poison_mask = np.array([int(d) in self.poison_ids for d in ids.tolist()], dtype=bool)
            poison_idx = np.where(poison_mask)[0]
            clean_idx = np.where(~poison_mask)[0]
            n_clean_keep = max(0, max_points - len(poison_idx))
            chosen_clean = rng.choice(clean_idx, size=min(len(clean_idx), n_clean_keep), replace=False)
            keep = np.concatenate([poison_idx, chosen_clean])
            ids = ids[keep]
            vecs = vecs[keep]
        return {
            "doc_ids": ids.tolist(),
            "vectors": vecs,
            "is_poison": [int(d) in self.poison_ids for d in ids.tolist()],
        }
