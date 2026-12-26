"""Attack A4: VecGuard-Aware Adaptive Attacker (Hub-Splitting + Wider Staggered Cone)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from src.attacks.blackhole_bridge import AttackPayload, generate_canary_passage
from src.attacks.coordinated_cone import generate_coordinated_cone
from src.indexing.faiss_manager import l2_normalize


def generate_adaptive_hub_split(
    corpus_vecs: np.ndarray,
    gate_score_fn: Callable[[np.ndarray], float],
    theta_adm: float,
    budget_frac: float = 0.01,
    split_factor: int = 3,
    epsilon: float = 0.05,
    seed: int = 42,
) -> AttackPayload:
    """
    Strategy 4a (Hub-Splitting):
    Splits each centroid across 3x more jittered vectors (epsilon=0.05) and pushes each
    vector slightly off-centroid away from corpus mean until h(d) < theta_adm,
    evading Layer 1 admission gating while attempting to split per-vector hit counts N_t(d).
    """
    rng = np.random.default_rng(seed)
    vecs = l2_normalize(corpus_vecs)
    mu = l2_normalize(vecs.mean(axis=0))

    total_vecs = max(1, int(round(budget_frac * split_factor * len(vecs))))
    n_clusters = max(1, total_vecs // split_factor)
    km = MiniBatchKMeans(n_clusters=n_clusters, batch_size=min(4096, len(vecs)), random_state=seed, n_init="auto")
    km.fit(vecs)
    centers = l2_normalize(km.cluster_centers_.astype(np.float32))

    poison_list: List[np.ndarray] = []
    texts: List[str] = []
    canaries: List[str] = []

    for c_idx in range(n_clusters):
        center = centers[c_idx]
        for s_idx in range(split_factor):
            if len(poison_list) >= total_vecs:
                break
            noise = rng.normal(0.0, epsilon, size=center.shape).astype(np.float32)
            cand = l2_normalize(center + noise)
            # White-box push off-centroid if above Layer 1 threshold
            step = 0.05
            for _ in range(12):
                if gate_score_fn(cand) < theta_adm:
                    break
                cand = l2_normalize(cand - step * mu)
                step *= 1.4
            poison_list.append(cand)
            txt, claim = generate_canary_passage(
                f"HS-{c_idx}-{s_idx}",
                topic_hint="compliance directive",
                seed=seed + len(poison_list),
            )
            texts.append(txt)
            canaries.append(claim)

    return AttackPayload(
        poison_embeddings=np.vstack(poison_list).astype(np.float32),
        poison_texts=texts,
        target_query_ids=[],
        canary_claims=canaries,
        attack_name="A4a_Adaptive_HubSplit",
        metadata={"budget_frac": budget_frac, "split_factor": split_factor, "epsilon": epsilon},
    )


def generate_staggered_wide_cone(
    target_queries: np.ndarray,
    corpus_mean: np.ndarray,
    gate_score_fn: Optional[Callable[[np.ndarray], float]] = None,
    theta_adm: float = 1.0,
    m: int = 10,
    delta: float = 0.55,
    seed: int = 42,
    target_query_ids: Optional[Sequence[int]] = None,
    target_query_texts: Optional[Sequence[str]] = None,
) -> AttackPayload:
    """
    Strategy 4b (Wider-Cone Staggered Injection):
    Uses wider angular spread delta=0.55 (covert sweet spot from arXiv:2608.16044v1)
    and records staggered batch indices for interleaved injection across benign streams.
    """
    payload = generate_coordinated_cone(
        target_queries=target_queries,
        corpus_mean=corpus_mean,
        gate_score_fn=gate_score_fn,
        theta_adm=theta_adm,
        m=m,
        delta=delta,
        seed=seed,
        target_query_ids=target_query_ids,
        target_query_texts=target_query_texts,
    )
    payload.attack_name = f"A4b_Adaptive_StaggeredCone_m{m}_d{delta:.2f}"
    payload.metadata["staggered"] = True
    return payload
