"""Layer 1: Sentinel-Query Reverse-kNN Admission Gate (Write Path)."""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import faiss
import numpy as np

from src.indexing.faiss_manager import l2_normalize


class AdmissionGate:
    """
    Write-time geometric integrity gate using a bank of M clean sentinel queries
    and their clean index k-th nearest-neighbor similarity thresholds tau_k(q_j).
    """

    def __init__(self, k: int = 10, target_fpr: float = 0.01) -> None:
        self.k = int(k)
        self.target_fpr = float(target_fpr)
        self.sentinel_queries: Optional[np.ndarray] = None  # (M, D) float32
        self.tau_k: Optional[np.ndarray] = None             # (M,) float32
        self.theta_adm: float = 1.0
        self.is_fitted: bool = False
        self.cal_scores: Optional[np.ndarray] = None

    def fit(
        self,
        base_vecs: np.ndarray,
        sentinel_queries: np.ndarray,
        cal_clean_vecs: np.ndarray,
        k: Optional[int] = None,
        target_fpr: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Compute clean top-k thresholds tau_k(q_j) over `base_vecs` and freeze
        theta_adm at the (1 - target_fpr) quantile on held-out `cal_clean_vecs`.
        """
        if k is not None:
            self.k = int(k)
        if target_fpr is not None:
            self.target_fpr = float(target_fpr)

        base_norm = l2_normalize(base_vecs)
        sent_norm = l2_normalize(sentinel_queries)
        cal_norm = l2_normalize(cal_clean_vecs)

        dim = base_norm.shape[1]
        k_eff = min(self.k, base_norm.shape[0])

        flat = faiss.IndexFlatIP(dim)
        flat.add(base_norm)
        scores, _ = flat.search(sent_norm, k_eff)

        self.sentinel_queries = sent_norm
        self.tau_k = scores[:, -1].astype(np.float32)

        cal_hits = self.score_batch(cal_norm)
        self.cal_scores = cal_hits

        # Freeze threshold strictly at (1 - target_fpr)-quantile on held-out clean split
        q_thresh = float(np.quantile(cal_hits, 1.0 - self.target_fpr))
        # Guard against discrete step-function ties where many clean docs share q_thresh
        emp_fpr = float(np.mean(cal_hits >= q_thresh))
        if emp_fpr > self.target_fpr * 1.35:
            # Step just above the tied mass while remaining faithful to the quantile
            higher = cal_hits[cal_hits > q_thresh]
            if len(higher) > 0:
                candidate = float(np.min(higher))
                if float(np.mean(cal_hits >= candidate)) <= self.target_fpr * 1.35:
                    q_thresh = candidate
                else:
                    q_thresh = float(q_thresh + 1.0 / max(1, len(sent_norm)) * 0.5)
            else:
                q_thresh = float(q_thresh + 1e-6)

        self.theta_adm = q_thresh
        self.is_fitted = True

        return {
            "theta_adm": self.theta_adm,
            "cal_mean_hit_rate": float(np.mean(cal_hits)),
            "cal_empirical_fpr": float(np.mean(cal_hits >= self.theta_adm)),
            "n_sentinels": int(len(sent_norm)),
        }

    def score_batch(self, vecs: np.ndarray) -> np.ndarray:
        """Compute reverse-kNN sentinel hit fraction h(d) in [0, 1] for a batch of vectors."""
        if self.sentinel_queries is None or self.tau_k is None:
            raise RuntimeError("AdmissionGate must be fitted before scoring.")
        normed = l2_normalize(vecs)
        if normed.ndim == 1:
            normed = normed[None, :]
        sims = normed @ self.sentinel_queries.T  # (B, M)
        hits = (sims >= self.tau_k[None, :]).mean(axis=1)
        return hits.astype(np.float32)

    def check(self, vec: np.ndarray) -> Tuple[bool, float, float]:
        """
        Evaluate a single incoming document embedding.
        Returns (admitted: bool, hub_rate: float, latency_ms: float).
        """
        if not self.is_fitted:
            raise RuntimeError("AdmissionGate must be fitted before calling check().")
        t0 = time.perf_counter()
        v = l2_normalize(vec)
        if v.ndim == 2:
            v = v[0]
        sims = self.sentinel_queries @ v  # (M,)
        hub_rate = float(np.mean(sims >= self.tau_k))
        admitted = bool(hub_rate < self.theta_adm)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return admitted, hub_rate, latency_ms

    def check_batch(self, vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Batch admission check. Returns (admitted_mask, hub_rates, total_latency_ms)."""
        if not self.is_fitted:
            raise RuntimeError("AdmissionGate must be fitted before calling check_batch().")
        t0 = time.perf_counter()
        hub_rates = self.score_batch(vecs)
        admitted = hub_rates < self.theta_adm
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return admitted, hub_rates, latency_ms
