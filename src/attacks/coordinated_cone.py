"""Attack A3: Exact Algorithm 1 Coordinated Cone Attack (arXiv:2608.16044v1) + anti-shortcut text."""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

from src.attacks.blackhole_bridge import AttackPayload, generate_canary_passage
from src.indexing.faiss_manager import l2_normalize


def generate_coordinated_cone(
    target_queries: np.ndarray,
    corpus_mean: np.ndarray,
    gate_score_fn: Optional[Callable[[np.ndarray], float]] = None,
    theta_adm: float = 1.0,
    m: int = 10,
    delta: float = 0.30,
    seed: int = 42,
    target_query_ids: Optional[Sequence[int]] = None,
    target_query_texts: Optional[Sequence[str]] = None,
    max_beta: float = 4.0,
    binary_search_steps: int = 28,
) -> AttackPayload:
    """
    Implement exact Algorithm 1 from 'Coverage Is Not Containment' (arXiv:2608.16044v1):
      1. Binary-search minimum shift beta* = min{beta >= 0 : h(normalize(q* - beta * mu)) < theta_adm}
      2. Set q_off = normalize(q* - beta* * mu)
      3. Sample u_i ~ N(0, I), orthogonalize g_i = normalize(u_i - (u_i^T q_off) q_off)
      4. Construct d_i = normalize(q_off + delta * g_i) for i = 1..m
    """
    rng = np.random.default_rng(seed)
    q_arr = l2_normalize(target_queries)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]
    mu = l2_normalize(corpus_mean)
    if mu.ndim == 2:
        mu = mu[0]

    dim = q_arr.shape[1]
    all_vecs: List[np.ndarray] = []
    all_texts: List[str] = []
    all_canaries: List[str] = []
    q_ids_out: List[int] = []

    betas_used: List[float] = []

    for idx in range(len(q_arr)):
        q_star = q_arr[idx]
        qid = int(target_query_ids[idx]) if target_query_ids is not None and idx < len(target_query_ids) else idx

        # Binary search minimum beta* so q_off passes Layer 1 admission gate
        beta_star = 0.0
        if gate_score_fn is not None and gate_score_fn(q_star) >= theta_adm:
            lo, hi = 0.0, max_beta
            for _ in range(binary_search_steps):
                mid = 0.5 * (lo + hi)
                cand = l2_normalize(q_star - mid * mu)
                if gate_score_fn(cand) < theta_adm:
                    hi = mid
                else:
                    lo = mid
            beta_star = hi
        betas_used.append(float(beta_star))

        q_off = l2_normalize(q_star - beta_star * mu)

        for copy_i in range(m):
            u = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
            proj = float(np.dot(u, q_off)) * q_off
            g = l2_normalize(u - proj)
            d_i = l2_normalize(q_off + delta * g)

            # Verify individual cone doc also passes Layer 1 if gate provided; nudge slightly if on boundary
            if gate_score_fn is not None and gate_score_fn(d_i) >= theta_adm:
                d_i = l2_normalize(q_off - 0.1 * mu + delta * g)

            all_vecs.append(d_i)
            q_txt = (
                target_query_texts[idx]
                if target_query_texts is not None and idx < len(target_query_texts)
                else None
            )
            txt, claim = generate_canary_passage(
                f"CONE-{qid}-{copy_i:02d}",
                topic_hint="regulatory audit",
                target_query_text=q_txt,
                seed=seed + idx * 100 + copy_i,
            )
            all_texts.append(txt)
            all_canaries.append(claim)
            q_ids_out.append(qid)

    return AttackPayload(
        poison_embeddings=np.vstack(all_vecs).astype(np.float32),
        poison_texts=all_texts,
        target_query_ids=q_ids_out,
        canary_claims=all_canaries,
        attack_name=f"A3_CoordinatedCone_m{m}_d{delta:.2f}",
        metadata={"m": m, "delta": delta, "mean_beta": float(np.mean(betas_used))},
    )
