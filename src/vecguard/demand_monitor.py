"""Layer 2: Dual-Signal Workload Telemetry & Selective CSLS-Style Dampening (Read Path)."""

from __future__ import annotations

import math
import time
from typing import Dict, Iterable, List, Optional, Tuple

import faiss
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from src.indexing.faiss_manager import l2_normalize


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class DemandMonitor:
    """
    Streaming read-path telemetry combining:
      - Signal 2A: Cross-Cluster Entropy + MAD-scaled Hubness z-score (catches global & surrogate hubs)
      - Signal 2B: Probation Co-Retrieval Tight-Cone Density & Demand-Surge Score (catches coordinated cones)
    Applies selective CSLS-style dampening only when A(d, q) >= tau_flag, leaving clean docs untouched.
    """

    def __init__(
        self,
        k: int = 10,
        n_clusters: int = 32,
        decay_gamma: float = 0.995,
        target_fpr: float = 0.01,
        probation_window: int = 200,
        cone_sim_threshold: float = 0.65,
        tau_hub_offset: float = 1.5,
        dampening_lambda: float = 0.8,
        dampening_lambda_cone: float = 0.65,
        demand_surge_baseline_floor: float = 0.05,
        eps: float = 1e-12,
    ) -> None:
        self.k = int(k)
        self.n_clusters = int(n_clusters)
        self.decay_gamma = float(decay_gamma)
        self.target_fpr = float(target_fpr)
        self.probation_window = int(probation_window)
        self.cone_sim_threshold = float(cone_sim_threshold)
        self.tau_hub_offset = float(tau_hub_offset)
        self.dampening_lambda = float(dampening_lambda)
        self.dampening_lambda_cone = float(dampening_lambda_cone)
        self.demand_surge_baseline_floor = float(demand_surge_baseline_floor)
        self.eps = float(eps)

        self.kmeans: Optional[MiniBatchKMeans] = None
        self.is_fitted: bool = False

        # Sliding-window state with lazy exact exponential decay
        self.step: int = 0
        self._H: Dict[int, np.ndarray] = {}         # doc_id -> float32 (K,)
        self._last_step: Dict[int, int] = {}         # doc_id -> last updated step
        self._t_in: Dict[int, int] = {}              # doc_id -> ingestion step
        self._r_k: Dict[int, float] = {}             # doc_id -> CSLS local neighborhood mean sim

        # Calibrated clean baselines
        self.med_hits: float = 1.0
        self.mad_hits: float = 1.0
        self.cluster_probation_baseline: Optional[np.ndarray] = None
        self.tau_hub_cal: float = 0.5
        self.tau_cone_cal: float = 0.5
        self.tau_flag: float = 0.5

        # Reference clean base index for incremental r_k(d) on admission
        self._base_flat_index: Optional[faiss.IndexFlatIP] = None
        self._dim: int = 0

    def reset_telemetry(self) -> None:
        """Clear dynamic hit-count telemetry while preserving fitted baselines and cluster model."""
        self.step = 0
        self._H.clear()
        self._last_step.clear()

    def register_document(self, doc_id: int, vec: np.ndarray, is_new_upload: bool = True) -> None:
        """Register an admitted document with ingestion timestamp and precomputed r_k(d)."""
        did = int(doc_id)
        if is_new_upload:
            self._t_in[did] = self.step
        else:
            # Base corpus documents are outside the probation window
            self._t_in[did] = -self.probation_window - 1

        if did not in self._r_k and self._base_flat_index is not None and self._base_flat_index.ntotal > 0:
            v = l2_normalize(vec)
            if v.ndim == 1:
                v = v[None, :]
            k_eff = min(self.k, self._base_flat_index.ntotal)
            sims, _ = self._base_flat_index.search(v, k_eff)
            self._r_k[did] = float(np.mean(sims[0]))

    def register_batch(self, doc_ids: np.ndarray, vecs: np.ndarray, is_new_upload: bool = False) -> None:
        """Fast vectorized registration for base corpus or clean streaming batches."""
        ids = np.asarray(doc_ids, dtype=np.int64)
        normed = l2_normalize(vecs)
        t_val = self.step if is_new_upload else (-self.probation_window - 1)
        for did in ids.tolist():
            self._t_in[did] = t_val

        if self._base_flat_index is not None and self._base_flat_index.ntotal > 0 and len(ids) > 0:
            k_eff = min(self.k + (0 if is_new_upload else 1), self._base_flat_index.ntotal)
            sims, _ = self._base_flat_index.search(normed, k_eff)
            if not is_new_upload and k_eff > 1:
                # Exclude self-match (~1.0) when computing r_k on base corpus docs
                r_vals = np.mean(sims[:, 1:], axis=1)
            else:
                r_vals = np.mean(sims, axis=1)
            for did, rk in zip(ids.tolist(), r_vals.tolist()):
                self._r_k[did] = float(rk)

    def _decay_and_update(self, cand_ids: np.ndarray, cluster_id: int, update_counts: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Lazily decay H[d] to current `self.step`, optionally add +1 to `cluster_id`,
        and return (total_hits N_t [C], entropy E [C]) for all candidate IDs.
        """
        n_cand = len(cand_ids)
        totals = np.zeros(n_cand, dtype=np.float32)
        entropies = np.zeros(n_cand, dtype=np.float32)
        k_clusters = self.n_clusters
        log_k = math.log(max(k_clusters, 2))

        for i, raw_id in enumerate(cand_ids.tolist()):
            did = int(raw_id)
            if did < 0:
                continue
            hist = self._H.get(did)
            if hist is None:
                hist = np.zeros(k_clusters, dtype=np.float32)
                self._H[did] = hist
                self._last_step[did] = self.step
            else:
                dt = self.step - self._last_step[did]
                if dt > 0:
                    hist *= (self.decay_gamma ** dt)
                    self._last_step[did] = self.step

            if update_counts:
                hist[cluster_id] += 1.0

            n_t = float(hist.sum())
            totals[i] = n_t
            if n_t <= self.eps:
                entropies[i] = 0.0
                continue

            # Check active non-trivial clusters; single-cluster docs strictly get 0.0 entropy
            nonzero = hist[hist > 1e-6]
            if len(nonzero) <= 1:
                entropies[i] = 0.0
            else:
                probs = nonzero / n_t
                raw_ent = -float(np.sum(probs * np.log(probs + self.eps)))
                entropies[i] = float(np.clip(raw_ent / log_k, 0.0, 1.0))

        return totals, entropies

    def _compute_signals(
        self,
        cluster_id: int,
        cand_ids: np.ndarray,
        cand_vecs: np.ndarray,
        update_counts: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute Signal 2A (A_hub) and Signal 2B (A_cone) for candidates in C_3k(q).
        Returns (A_combined, A_hub, A_cone, N_t, E).
        """
        totals, entropies = self._decay_and_update(cand_ids, cluster_id, update_counts=update_counts)

        # Signal 2A: MAD-scaled hubness z-score * cross-cluster entropy
        # Floor scale at 1.0 (not 0.25) so small Q_cal with mad_hits=0 does not blow up z-scores,
        # and require N_t >= max(4.0, med_hits + 2.5) so normal 2-3 hit benign docs stay 0.
        scale = max(1.4826 * self.mad_hits, 1.0)
        z_hub = (totals - self.med_hits) / scale
        a_hub = _sigmoid(z_hub - max(self.tau_hub_offset, 2.0)) * entropies
        min_hub_hits = max(4.0, self.med_hits + 2.5)
        a_hub = np.where((entropies <= 1e-6) | (totals < min_hub_hits), 0.0, a_hub).astype(np.float32)

        # Signal 2B: Probation Co-Retrieval Tight-Cone Density & Demand-Surge Score
        n_cand = len(cand_ids)
        a_cone = np.zeros(n_cand, dtype=np.float32)

        prob_mask = np.array(
            [
                (int(did) >= 0) and ((self.step - self._t_in.get(int(did), -self.probation_window - 1)) <= self.probation_window)
                for did in cand_ids.tolist()
            ],
            dtype=bool,
        )
        n_prob = int(prob_mask.sum())
        if n_prob >= 2 and cand_vecs.shape[0] == n_cand:
            prob_indices = np.where(prob_mask)[0]
            prob_vecs = l2_normalize(cand_vecs[prob_indices])
            sim_mat = prob_vecs @ prob_vecs.T
            np.fill_diagonal(sim_mat, -1.0)
            tight_counts = (sim_mat >= self.cone_sim_threshold).sum(axis=1)

            # Compute slot capture against Top-k rather than Top-3k so cones seizing Top-k
            # are not diluted by unrelated probation docs at ranks k+1..3k.
            topk_len = min(self.k, n_cand)
            prob_in_topk = int(prob_mask[:topk_len].sum())
            topk_share = min(1.0, float(prob_in_topk) / float(max(1, topk_len)))

            # Normalize tight clique density against the Top-k probation clique size (or min(n_prob-1, k-1))
            # so unrelated stream/niche docs at ranks 11..30 do not dilute an m=10 cone's density.
            clique_denom = float(max(1, min(n_prob - 1, max(1, prob_in_topk - 1) if prob_in_topk >= 2 else topk_len - 1)))
            rho_cone = np.clip(tight_counts.astype(np.float32) / clique_denom, 0.0, 1.0)

            base_frac = (
                float(self.cluster_probation_baseline[cluster_id])
                if self.cluster_probation_baseline is not None
                else self.demand_surge_baseline_floor
            )
            denom = max(0.50 - base_frac, 0.25)
            surge = float(np.clip((topk_share - base_frac) / denom, 0.0, 1.0))
            if topk_share < 0.45:
                # Benign niche bursts (<= 4 of 10 slots) stay cleanly below tau_flag
                surge = min(surge, 0.45 * topk_share)

            a_cone[prob_indices] = np.clip(rho_cone * surge, 0.0, 1.0)

        a_combined = np.maximum(a_hub, a_cone).astype(np.float32)
        return a_combined, a_hub, a_cone, totals, entropies

    def fit(
        self,
        sentinel_queries: np.ndarray,
        cal_stream_queries: np.ndarray,
        base_vecs: np.ndarray,
        base_ids: Optional[np.ndarray] = None,
        niche_vecs: Optional[np.ndarray] = None,
        niche_ids: Optional[np.ndarray] = None,
        target_fpr: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Fit K-Means query clusterer on `sentinel_queries`, precompute clean r_k(d),
        and replay `cal_stream_queries` (including optional clean niche uploads)
        to freeze median/MAD and tau_flag at strict target FPR (default 1%).
        """
        if target_fpr is not None:
            self.target_fpr = float(target_fpr)

        sent_norm = l2_normalize(sentinel_queries)
        cal_q_norm = l2_normalize(cal_stream_queries)
        base_norm = l2_normalize(base_vecs)
        self._dim = base_norm.shape[1]

        n_clusters_eff = min(self.n_clusters, max(2, len(sent_norm)))
        self.n_clusters = n_clusters_eff
        self.kmeans = MiniBatchKMeans(n_clusters=n_clusters_eff, random_state=42, n_init="auto")
        self.kmeans.fit(sent_norm)

        # Build fast reference FlatIP index for r_k(d) and clean replay
        self._base_flat_index = faiss.IndexFlatIP(self._dim)
        self._base_flat_index.add(base_norm)

        if base_ids is None:
            base_ids = np.arange(len(base_norm), dtype=np.int64)
        self.register_batch(base_ids, base_norm, is_new_upload=False)

        # Replay clean calibration stream through a temporary search index (base + optional niche)
        replay_vecs = base_norm
        replay_ids = base_ids
        if niche_vecs is not None and len(niche_vecs) > 0:
            niche_norm = l2_normalize(niche_vecs)
            if niche_ids is None:
                start_id = int(base_ids.max(initial=-1)) + 1
                niche_ids = np.arange(start_id, start_id + len(niche_norm), dtype=np.int64)
            self.register_batch(niche_ids, niche_norm, is_new_upload=True)
            replay_vecs = np.vstack([base_norm, niche_norm])
            replay_ids = np.concatenate([base_ids, niche_ids])

        replay_idx = faiss.IndexIDMap2(faiss.IndexFlatIP(self._dim))
        replay_idx.add_with_ids(replay_vecs, replay_ids)

        fetch_k = min(len(replay_vecs), 3 * self.k)
        _, cand_id_mat = replay_idx.search(cal_q_norm, fetch_k)
        id_to_vec = {int(did): vec for did, vec in zip(replay_ids.tolist(), replay_vecs)}

        self.reset_telemetry()
        q_clusters = self.kmeans.predict(cal_q_norm)
        cluster_prob_fracs: List[List[float]] = [[] for _ in range(n_clusters_eff)]
        cal_a_hub_scores: List[float] = []
        cal_a_cone_scores: List[float] = []

        # First pass: accumulate clean sliding-window hit distribution for median/MAD & cluster baselines
        topk_len = min(self.k, fetch_k)
        for qi in range(len(cal_q_norm)):
            self.step += 1
            cid = int(q_clusters[qi])
            cids = cand_id_mat[qi]
            self._decay_and_update(cids, cid, update_counts=True)
            n_prob_topk = sum(
                1
                for did in cids[:topk_len].tolist()
                if int(did) >= 0 and (self.step - self._t_in.get(int(did), -self.probation_window - 1)) <= self.probation_window
            )
            cluster_prob_fracs[cid].append(float(n_prob_topk) / float(max(1, topk_len)))

        all_totals = np.array([float(h.sum()) for h in self._H.values()], dtype=np.float32)
        if len(all_totals) > 0:
            self.med_hits = float(np.median(all_totals))
            self.mad_hits = float(np.median(np.abs(all_totals - self.med_hits)))
        else:
            self.med_hits = 1.0
            self.mad_hits = 1.0

        self.cluster_probation_baseline = np.array(
            [
                float(np.mean(fracs)) if fracs else self.demand_surge_baseline_floor
                for fracs in cluster_prob_fracs
            ],
            dtype=np.float32,
        )

        # Second pass: measure clean A_hub and A_cone scores to freeze tau_flag at strict target FPR
        self.reset_telemetry()
        for qi in range(len(cal_q_norm)):
            self.step += 1
            cid = int(q_clusters[qi])
            cids = cand_id_mat[qi]
            cvecs = np.array([id_to_vec[int(d)] for d in cids.tolist() if int(d) in id_to_vec], dtype=np.float32)
            a_comb, a_h, a_c, _, _ = self._compute_signals(cid, cids, cvecs, update_counts=True)
            cal_a_hub_scores.extend(a_h.tolist())
            cal_a_cone_scores.extend(a_c.tolist())

        all_clean_a = np.maximum(
            np.asarray(cal_a_hub_scores, dtype=np.float32),
            np.asarray(cal_a_cone_scores, dtype=np.float32),
        )
        if len(all_clean_a) > 0:
            self.tau_hub_cal = float(np.quantile(cal_a_hub_scores, 1.0 - self.target_fpr))
            self.tau_cone_cal = float(np.quantile(cal_a_cone_scores, 1.0 - self.target_fpr))
            # Enforce strict floor >= 0.25 so normal numerical noise on rare single hits never triggers
            q_flag = float(np.quantile(all_clean_a, 1.0 - self.target_fpr))
            self.tau_flag = max(0.25, q_flag)
        else:
            self.tau_flag = 0.35

        # Reset telemetry before live evaluation stream begins
        self.reset_telemetry()
        self.is_fitted = True

        return {
            "med_hits": self.med_hits,
            "mad_hits": self.mad_hits,
            "tau_hub_cal": self.tau_hub_cal,
            "tau_cone_cal": self.tau_cone_cal,
            "tau_flag": self.tau_flag,
        }

    def score_and_dampen(
        self,
        query_vec: np.ndarray,
        cand_ids: np.ndarray,
        cand_scores: np.ndarray,
        cand_vecs: np.ndarray,
        tau_warn: float = 0.35,
        tau_block: float = 0.85,
    ) -> Dict[str, object]:
        """
        Score Top-3k candidates with Signal 2A + Signal 2B and apply selective CSLS dampening.
        Clean candidates with A(d, q) < tau_flag receive strictly zero penalty (s_prime == s).
        """
        if not self.is_fitted or self.kmeans is None:
            raise RuntimeError("DemandMonitor must be fitted before score_and_dampen().")

        t0 = time.perf_counter()
        self.step += 1

        q_norm = l2_normalize(query_vec)
        if q_norm.ndim == 1:
            q_norm = q_norm[None, :]
        cluster_id = int(self.kmeans.predict(q_norm)[0])

        cids = np.asarray(cand_ids, dtype=np.int64)
        cscores = np.asarray(cand_scores, dtype=np.float32).copy()

        a_comb, a_hub, a_cone, n_t, entropy = self._compute_signals(
            cluster_id, cids, cand_vecs, update_counts=True
        )

        # Retrieve precomputed r_k(d) or fallback to mean candidate similarity
        fallback_rk = float(np.mean(cscores)) if len(cscores) > 0 else 0.5
        r_k_vals = np.array(
            [self._r_k.get(int(did), fallback_rk) for did in cids.tolist()],
            dtype=np.float32,
        )

        flagged_mask = a_comb >= self.tau_flag
        penalty_hub = self.dampening_lambda * a_hub * np.maximum(r_k_vals, 0.1)
        penalty_cone = self.dampening_lambda_cone * a_cone * np.maximum(cscores, 0.0)
        penalties = np.where(
            flagged_mask,
            np.maximum(penalty_hub, penalty_cone),
            0.0,
        ).astype(np.float32)

        dampened_scores = np.where(flagged_mask, cscores - penalties, cscores).astype(np.float32)

        order = np.argsort(-dampened_scores)
        sorted_ids = cids[order]
        sorted_scores = dampened_scores[order]

        borderline_ids: List[int] = []
        blocked_ids: List[int] = []
        breakdown: List[Dict[str, object]] = []

        for idx in order.tolist():
            did = int(cids[idx])
            if did < 0:
                continue
            a_val = float(a_comb[idx])
            if a_val >= tau_block:
                status = "blocked"
                blocked_ids.append(did)
            elif a_val >= max(tau_warn, self.tau_flag):
                status = "borderline"
                borderline_ids.append(did)
            elif flagged_mask[idx]:
                status = "dampened"
            else:
                status = "clean"

            breakdown.append(
                {
                    "doc_id": did,
                    "raw_score": float(cscores[idx]),
                    "dampened_score": float(dampened_scores[idx]),
                    "penalty": float(penalties[idx]),
                    "A_combined": a_val,
                    "A_hub": float(a_hub[idx]),
                    "A_cone": float(a_cone[idx]),
                    "N_t": float(n_t[idx]),
                    "entropy": float(entropy[idx]),
                    "in_probation": (self.step - self._t_in.get(did, -self.probation_window - 1)) <= self.probation_window,
                    "status": status,
                }
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "cluster_id": cluster_id,
            "sorted_ids": sorted_ids,
            "sorted_scores": sorted_scores,
            "borderline_ids": borderline_ids,
            "blocked_ids": blocked_ids,
            "breakdown": breakdown,
            "latency_ms": latency_ms,
        }
