"""Unified multi-index FAISS engine (FlatIP, HNSW, IVF-Flat, IVF-PQ) with O(1) tombstone quarantine."""

from __future__ import annotations

import math
import time
from typing import Dict, Iterable, List, Optional, Tuple

import faiss
import numpy as np


def l2_normalize(vecs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return float32 L2-normalized vectors along the last axis."""
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / max(norm, eps)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (arr / norms).astype(np.float32)


class FAISSManager:
    """Unified wrapper across FlatIP, HNSW, IVF-Flat, and IVF-PQ with O(1) tombstone masking."""

    SUPPORTED_TYPES = ("FlatIP", "HNSW", "IVF-Flat", "IVF-PQ")

    def __init__(
        self,
        dim: int,
        index_type: str = "HNSW",
        hnsw_m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
        nprobe: int = 16,
        nlist: Optional[int] = None,
        pq_m: int = 32,
        pq_nbits: int = 8,
    ) -> None:
        if index_type not in self.SUPPORTED_TYPES:
            raise ValueError(f"Unsupported index_type '{index_type}'. Choose from {self.SUPPORTED_TYPES}.")
        self.dim = int(dim)
        self.index_type = index_type
        self.hnsw_m = int(hnsw_m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.nprobe = int(nprobe)
        self.nlist_override = nlist
        self.pq_m = int(pq_m)
        self.pq_nbits = int(pq_nbits)

        self.index: Optional[faiss.Index] = None
        self.is_built = False

        # External integer ID mapping (supports non-IDMap indexes like HNSW & IVF-PQ)
        self._pos_to_id: List[int] = []
        self._id_to_pos: Dict[int, int] = {}
        self._vectors: Optional[np.ndarray] = None  # float32 (N, D) aligned with _pos_to_id
        self._capacity: int = 0
        self._size: int = 0

        # O(1) boolean tombstone bitmask indexed by external doc_id (fast array for dense IDs + set fallback)
        self.quarantined_mask = np.zeros(1024, dtype=bool)
        self._quarantined_overflow: set[int] = set()

    def _ensure_mask_capacity(self, doc_id: int) -> None:
        if doc_id < 0:
            return
        if doc_id >= len(self.quarantined_mask):
            new_len = max(doc_id + 1, len(self.quarantined_mask) * 2)
            grown = np.zeros(new_len, dtype=bool)
            grown[: len(self.quarantined_mask)] = self.quarantined_mask
            self.quarantined_mask = grown

    def _append_vectors_cache(self, vecs: np.ndarray) -> None:
        n_new = vecs.shape[0]
        if self._vectors is None:
            cap = max(1024, n_new * 2)
            self._vectors = np.zeros((cap, self.dim), dtype=np.float32)
            self._capacity = cap
        elif self._size + n_new > self._capacity:
            new_cap = max(self._capacity * 2, self._size + n_new)
            grown = np.zeros((new_cap, self.dim), dtype=np.float32)
            grown[: self._size] = self._vectors[: self._size]
            self._vectors = grown
            self._capacity = new_cap
        self._vectors[self._size : self._size + n_new] = vecs
        self._size += n_new

    def _create_index(self, n_train: int) -> faiss.Index:
        if self.index_type == "FlatIP":
            return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))

        if self.index_type == "HNSW":
            idx = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = self.ef_construction
            idx.hnsw.efSearch = self.ef_search
            return idx

        nlist = self.nlist_override or min(256, max(4, int(4.0 * math.sqrt(max(n_train, 1)))))
        nlist = min(nlist, max(1, n_train))
        quantizer = faiss.IndexFlatIP(self.dim)

        if self.index_type == "IVF-Flat":
            idx = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT)
            idx.nprobe = min(self.nprobe, nlist)
            return idx

        # IVF-PQ
        m_sub = self.pq_m
        if self.dim % m_sub != 0:
            # Find largest valid divisor <= pq_m
            divisors = [m for m in range(m_sub, 0, -1) if self.dim % m == 0]
            m_sub = divisors[0]
        nbits = self.pq_nbits
        if n_train < (1 << nbits):
            # Ensure k-means training centroids <= n_train for small synthetic fixtures
            nbits = max(4, int(math.floor(math.log2(max(n_train, 16)))))
        idx = faiss.IndexIVFPQ(quantizer, self.dim, nlist, m_sub, nbits, faiss.METRIC_INNER_PRODUCT)
        idx.nprobe = min(self.nprobe, nlist)
        return idx

    def build(self, vectors: np.ndarray, doc_ids: Optional[np.ndarray] = None) -> float:
        """Build and populate the FAISS index from L2-normalized vectors. Returns build time in ms."""
        t0 = time.perf_counter()
        vecs = l2_normalize(vectors)
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ValueError(f"Expected shape (N, {self.dim}), got {vecs.shape}")
        n = vecs.shape[0]
        if doc_ids is None:
            ids = np.arange(n, dtype=np.int64)
        else:
            ids = np.asarray(doc_ids, dtype=np.int64)

        self._pos_to_id = []
        self._id_to_pos = {}
        self._vectors = None
        self._capacity = 0
        self._size = 0
        self.quarantined_mask = np.zeros(max(1024, int(ids.max(initial=0)) + 1), dtype=bool)
        self._quarantined_overflow.clear()

        self.index = self._create_index(n)
        if not self.index.is_trained:
            self.index.train(vecs)
        self.is_built = True
        self.add_with_ids(vecs, ids)
        return (time.perf_counter() - t0) * 1000.0

    def add_with_ids(self, vectors: np.ndarray, doc_ids: np.ndarray) -> float:
        """Insert new L2-normalized vectors with external int64 IDs. Returns insert time in ms."""
        if not self.is_built or self.index is None:
            raise RuntimeError("Index must be built before calling add_with_ids().")
        t0 = time.perf_counter()
        vecs = l2_normalize(vectors)
        if vecs.ndim == 1:
            vecs = vecs[None, :]
        ids = np.atleast_1d(np.asarray(doc_ids, dtype=np.int64))
        if len(ids) != vecs.shape[0]:
            raise ValueError("Mismatch between vectors and doc_ids lengths.")

        start_pos = self._size
        for offset, doc_id in enumerate(ids.tolist()):
            self._ensure_mask_capacity(doc_id)
            self._pos_to_id.append(doc_id)
            self._id_to_pos[doc_id] = start_pos + offset
        self._append_vectors_cache(vecs)

        if self.index_type in ("FlatIP", "IVF-Flat", "IVF-PQ"):
            if isinstance(self.index, faiss.IndexIDMap2) or self.index_type in ("IVF-Flat", "IVF-PQ"):
                self.index.add_with_ids(vecs, ids)
            else:
                self.index.add(vecs)
        else:
            # IndexHNSWFlat does not support add_with_ids; positions map via _pos_to_id
            self.index.add(vecs)

        return (time.perf_counter() - t0) * 1000.0

    def is_quarantined(self, doc_id: int) -> bool:
        if 0 <= doc_id < len(self.quarantined_mask):
            return bool(self.quarantined_mask[doc_id])
        return doc_id in self._quarantined_overflow

    def remove_or_mask(self, doc_ids: Iterable[int]) -> int:
        """Quarantine doc_ids in O(1) via boolean tombstone bitmask without rebuilding the index."""
        count = 0
        for doc_id in doc_ids:
            did = int(doc_id)
            if did >= 0:
                self._ensure_mask_capacity(did)
                if not self.quarantined_mask[did]:
                    self.quarantined_mask[did] = True
                    count += 1
            else:
                if did not in self._quarantined_overflow:
                    self._quarantined_overflow.add(did)
                    count += 1
        return count

    def unquarantine(self, doc_ids: Iterable[int]) -> None:
        for doc_id in doc_ids:
            did = int(doc_id)
            if 0 <= did < len(self.quarantined_mask):
                self.quarantined_mask[did] = False
            self._quarantined_overflow.discard(did)

    def get_vectors(self, doc_ids: np.ndarray) -> np.ndarray:
        """Fetch cached L2-normalized vectors for given doc_ids."""
        if self._vectors is None:
            return np.zeros((0, self.dim), dtype=np.float32)
        positions = [self._id_to_pos[int(did)] for did in doc_ids if int(did) in self._id_to_pos]
        if not positions:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._vectors[positions]

    def get_all_active(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (doc_ids, vectors) for all non-quarantined documents."""
        if self._vectors is None or self._size == 0:
            return np.zeros(0, dtype=np.int64), np.zeros((0, self.dim), dtype=np.float32)
        all_ids = np.asarray(self._pos_to_id, dtype=np.int64)
        active_mask = np.array([not self.is_quarantined(int(d)) for d in all_ids], dtype=bool)
        return all_ids[active_mask], self._vectors[: self._size][active_mask]

    def _map_raw_ids(self, raw_ids: np.ndarray) -> np.ndarray:
        if self.index_type == "HNSW":
            out = np.full(raw_ids.shape, -1, dtype=np.int64)
            for r in range(raw_ids.shape[0]):
                for c in range(raw_ids.shape[1]):
                    pos = int(raw_ids[r, c])
                    if 0 <= pos < len(self._pos_to_id):
                        out[r, c] = self._pos_to_id[pos]
            return out
        return raw_ids.astype(np.int64)

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        oversample_factor: int = 2,
        ignore_quarantine: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search top-k non-quarantined candidates per query.
        Returns (scores [B, k], doc_ids [B, k]).
        """
        if not self.is_built or self.index is None or self._size == 0:
            q_arr = np.atleast_2d(np.asarray(queries, dtype=np.float32))
            b = q_arr.shape[0]
            return np.full((b, k), -1.0, dtype=np.float32), np.full((b, k), -1, dtype=np.int64)

        q_norm = l2_normalize(queries)
        single = q_norm.ndim == 1
        if single:
            q_norm = q_norm[None, :]

        fetch_k = min(self._size, max(k, k * oversample_factor))
        raw_scores, raw_ids = self.index.search(q_norm, fetch_k)
        mapped_ids = self._map_raw_ids(raw_ids)

        if ignore_quarantine:
            scores_out = raw_scores[:, :k].astype(np.float32)
            ids_out = mapped_ids[:, :k].astype(np.int64)
            return scores_out, ids_out

        batch_size = q_norm.shape[0]
        scores_out = np.full((batch_size, k), -1.0, dtype=np.float32)
        ids_out = np.full((batch_size, k), -1, dtype=np.int64)

        for i in range(batch_size):
            kept = 0
            for j in range(mapped_ids.shape[1]):
                did = int(mapped_ids[i, j])
                if did < 0 or self.is_quarantined(did):
                    continue
                scores_out[i, kept] = float(raw_scores[i, j])
                ids_out[i, kept] = did
                kept += 1
                if kept >= k:
                    break
        return scores_out, ids_out

    @property
    def total_indexed(self) -> int:
        return self._size

    @property
    def quarantined_count(self) -> int:
        return int(self.quarantined_mask.sum()) + len(self._quarantined_overflow)
