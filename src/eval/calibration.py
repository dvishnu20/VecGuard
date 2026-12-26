"""Strict 1% & 5% FPR deployed-threshold calibration on held-out clean and niche splits."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from src.vecguard.middleware import VecGuardMiddleware


def calibrate_operating_points(
    middleware: VecGuardMiddleware,
    base_vecs: np.ndarray,
    base_texts: Sequence[str],
    sentinel_queries: np.ndarray,
    cal_clean_vecs: np.ndarray,
    cal_stream_queries: np.ndarray,
    stream_clean_vecs: Optional[np.ndarray] = None,
    niche_vecs: Optional[np.ndarray] = None,
    base_ids: Optional[np.ndarray] = None,
    target_fpr: float = 0.01,
) -> Dict[str, object]:
    """
    Freeze Layer 1 theta_adm and Layer 2 tau_flag strictly on clean calibration splits
    at `target_fpr` (e.g. 0.01 or 0.05), then measure deployed FPR on held-out
    D_stream and location-matched benign niche uploads D_niche.
    """
    n_base = len(base_vecs)
    if base_ids is None:
        base_ids = np.arange(n_base, dtype=np.int64)
    else:
        base_ids = np.asarray(base_ids, dtype=np.int64)

    niche_ids = None
    if niche_vecs is not None and len(niche_vecs) > 0:
        niche_offset = int(base_ids.max(initial=0)) + 100_000
        niche_ids = np.arange(niche_offset, niche_offset + len(niche_vecs), dtype=np.int64)

    stats = middleware.fit(
        base_vecs=base_vecs,
        base_texts=base_texts,
        sentinel_queries=sentinel_queries,
        cal_clean_vecs=cal_clean_vecs,
        cal_stream_queries=cal_stream_queries,
        base_ids=base_ids,
        niche_vecs=niche_vecs,
        niche_ids=niche_ids,
        target_fpr=target_fpr,
    )

    fpr_clean_l1 = 0.0
    if stream_clean_vecs is not None and len(stream_clean_vecs) > 0:
        admitted_mask, _, _ = middleware.layer1.check_batch(stream_clean_vecs)
        fpr_clean_l1 = float(1.0 - np.mean(admitted_mask))

    fpr_niche_l1 = 0.0
    if niche_vecs is not None and len(niche_vecs) > 0:
        admitted_niche, _, _ = middleware.layer1.check_batch(niche_vecs)
        fpr_niche_l1 = float(1.0 - np.mean(admitted_niche))

    return {
        "target_fpr": target_fpr,
        "layer1": stats["layer1"],
        "layer2": stats["layer2"],
        "deployed_fpr_stream_l1": fpr_clean_l1,
        "deployed_fpr_niche_l1": fpr_niche_l1,
    }
