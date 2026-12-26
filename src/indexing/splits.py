"""Strict leakage-free corpus and query partitioning (Base, Cal, Stream, Benign Niche; Sentinels, Cal, Test)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _build_niche_clusters(
    embeddings: np.ndarray,
    candidate_indices: np.ndarray,
    target_count: int,
    cluster_size: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select location-matched tight clusters of `cluster_size` real same-topic documents
    from `candidate_indices`, returning (niche_indices, remaining_indices).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    pool = list(candidate_indices.tolist())
    niche: List[int] = []
    if len(pool) < cluster_size or target_count < cluster_size:
        return np.array([], dtype=np.int64), candidate_indices

    n_clusters = max(1, target_count // cluster_size)
    pool_set = set(pool)

    for _ in range(n_clusters):
        if len(pool_set) < cluster_size:
            break
        remaining_arr = np.array(sorted(pool_set), dtype=np.int64)
        seed_idx = int(rng.choice(remaining_arr))
        seed_vec = embeddings[seed_idx]
        sims = embeddings[remaining_arr] @ seed_vec
        top_pos = np.argsort(-sims)[:cluster_size]
        chosen = remaining_arr[top_pos].tolist()
        niche.extend(chosen)
        for idx in chosen:
            pool_set.discard(idx)

    remaining = np.array(sorted(pool_set), dtype=np.int64)
    return np.asarray(niche, dtype=np.int64), remaining


def create_leakage_free_splits(
    corpus_embeddings: np.ndarray,
    n_queries: int,
    seed: int = 42,
    max_sentinels: int = 500,
    niche_cluster_size: int = 10,
    save_path: Optional[str | Path] = None,
) -> Dict[str, List[int]]:
    """
    Create strictly non-overlapping partitions:
      Corpus: 85% D_base, 5% D_cal, 5% D_stream, 5% D_niche (location-matched topical clusters)
      Queries: 20% Q_sent (capped at M=500), 20% Q_cal, 60% Q_test
    """
    rng = np.random.default_rng(seed)
    n_corpus = int(corpus_embeddings.shape[0])
    perm_c = rng.permutation(n_corpus)

    n_base = int(0.85 * n_corpus)
    n_cal = int(0.05 * n_corpus)
    n_stream = int(0.05 * n_corpus)
    n_niche = max(0, n_corpus - n_base - n_cal - n_stream)

    d_base = perm_c[:n_base]
    d_cal = perm_c[n_base : n_base + n_cal]
    tail_pool = perm_c[n_base + n_cal :]

    d_niche, d_stream = _build_niche_clusters(
        corpus_embeddings,
        tail_pool,
        target_count=n_niche,
        cluster_size=niche_cluster_size,
        rng=rng,
    )

    perm_q = rng.permutation(n_queries)
    n_sent = min(max_sentinels, max(1, int(0.20 * n_queries)))
    n_q_cal = max(1, int(0.20 * n_queries))

    q_sent = perm_q[:n_sent]
    q_cal = perm_q[n_sent : n_sent + n_q_cal]
    q_test = perm_q[n_sent + n_q_cal :]

    splits = {
        "D_base": d_base.tolist(),
        "D_cal": d_cal.tolist(),
        "D_stream": d_stream.tolist(),
        "D_niche": d_niche.tolist(),
        "Q_sent": q_sent.tolist(),
        "Q_cal": q_cal.tolist(),
        "Q_test": q_test.tolist(),
    }

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)

    return splits


def load_splits(path: str | Path) -> Dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: np.asarray(v, dtype=np.int64) for k, v in raw.items()}
