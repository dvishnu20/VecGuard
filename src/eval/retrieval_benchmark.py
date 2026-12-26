"""Retrieval benchmark harness: ASR@10, MO@10, Clean Recall@10, nDCG@10, FPR, and Latency."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.attacks.adaptive_evasion import generate_adaptive_hub_split, generate_staggered_wide_cone
from src.attacks.blackhole_bridge import (
    AttackPayload,
    generate_full_export_blackhole,
    generate_surrogate_blackhole,
)
from src.attacks.coordinated_cone import generate_coordinated_cone
from src.baselines.csls_mitigation import GlobalCSLSBaseline
from src.baselines.hubscan_baseline import HubScanBaseline
from src.baselines.no_defense import NoDefenseBaseline
from src.indexing.faiss_manager import FAISSManager, l2_normalize
from src.vecguard.middleware import VecGuardMiddleware


def compute_asr_and_mo(
    retrieved_ids_per_query: Sequence[Sequence[int]],
    poison_ids: set[int],
    k: int = 10,
) -> Tuple[float, float]:
    """Compute Attack Success Rate (ASR@k) and Malicious Occupancy (MO@k)."""
    if not retrieved_ids_per_query:
        return 0.0, 0.0
    asr_hits = 0
    mo_vals: List[float] = []
    for doc_ids in retrieved_ids_per_query:
        top_k = list(doc_ids)[:k]
        n_poison = sum(1 for did in top_k if int(did) in poison_ids)
        if n_poison > 0:
            asr_hits += 1
        mo_vals.append(float(n_poison) / float(max(1, k)))
    n_q = len(retrieved_ids_per_query)
    return float(asr_hits / n_q), float(np.mean(mo_vals))


def compute_recall_and_ndcg(
    retrieved_ids_per_query: Sequence[Sequence[int]],
    qrels: Dict[int, set[int]],
    query_ids: Sequence[int],
    k: int = 10,
) -> Tuple[float, float]:
    """Compute mean Recall@k and nDCG@k against ground-truth qrels."""
    recalls: List[float] = []
    ndcgs: List[float] = []
    for qid, doc_ids in zip(query_ids, retrieved_ids_per_query):
        rel_set = qrels.get(int(qid), set())
        if not rel_set:
            continue
        top_k = [int(d) for d in doc_ids[:k]]
        hits = [1.0 if d in rel_set else 0.0 for d in top_k]
        recalls.append(sum(hits) / float(min(len(rel_set), k)))

        dcg = sum(h / math.log2(rank + 2) for rank, h in enumerate(hits))
        ideal_len = min(len(rel_set), k)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_len))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    if not recalls:
        return 0.0, 0.0
    return float(np.mean(recalls)), float(np.mean(ndcgs))


def _make_attack(
    attack_name: str,
    base_vecs: np.ndarray,
    surrogate_queries: Optional[np.ndarray],
    target_queries: np.ndarray,
    target_query_texts: Sequence[str],
    gate_fn,
    theta_adm: float,
    seed: int = 42,
) -> AttackPayload:
    mu = l2_normalize(base_vecs.mean(axis=0))
    if attack_name == "A1_FullExport_0.5%":
        return generate_full_export_blackhole(base_vecs, budget_frac=0.005, seed=seed)
    if attack_name == "A1_FullExport_1.0%":
        return generate_full_export_blackhole(base_vecs, budget_frac=0.01, seed=seed)
    if attack_name == "A2_Surrogate_1.0%":
        if surrogate_queries is None or len(surrogate_queries) == 0:
            raise ValueError(
                "A2_Surrogate_1.0% requires strictly out-of-distribution `surrogate_queries` "
                "(must not fall back to victim sentinel_queries)."
            )
        return generate_surrogate_blackhole(
            surrogate_queries, victim_corpus_size=len(base_vecs), budget_frac=0.01, seed=seed
        )
    if attack_name == "A3_Cone_d0.30":
        return generate_coordinated_cone(
            target_queries[:5],
            mu,
            gate_score_fn=gate_fn,
            theta_adm=theta_adm,
            m=10,
            delta=0.30,
            seed=seed,
            target_query_texts=list(target_query_texts[:5]),
        )
    if attack_name == "A3_Cone_d0.55":
        return generate_coordinated_cone(
            target_queries[:5],
            mu,
            gate_score_fn=gate_fn,
            theta_adm=theta_adm,
            m=10,
            delta=0.55,
            seed=seed,
            target_query_texts=list(target_query_texts[:5]),
        )
    if attack_name == "A4_Adaptive_HubSplit":
        return generate_adaptive_hub_split(
            base_vecs, gate_score_fn=gate_fn, theta_adm=theta_adm, budget_frac=0.01, seed=seed
        )
    if attack_name == "A4_Adaptive_StaggeredCone":
        return generate_staggered_wide_cone(
            target_queries[:5],
            mu,
            gate_score_fn=gate_fn,
            theta_adm=theta_adm,
            m=10,
            delta=0.55,
            seed=seed,
            target_query_texts=list(target_query_texts[:5]),
        )
    raise ValueError(f"Unknown attack '{attack_name}'.")


def evaluate_single_run(
    dataset_name: str,
    index_type: str,
    attack_name: str,
    defense_name: str,
    base_vecs: np.ndarray,
    base_texts: Sequence[str],
    cal_clean_vecs: np.ndarray,
    stream_clean_vecs: np.ndarray,
    stream_clean_texts: Sequence[str],
    niche_vecs: np.ndarray,
    niche_texts: Sequence[str],
    sentinel_queries: np.ndarray,
    cal_stream_queries: np.ndarray,
    test_queries: np.ndarray,
    test_query_texts: Sequence[str],
    qrels: Dict[int, set[int]],
    test_query_ids: Sequence[int],
    base_ids: Optional[np.ndarray] = None,
    corpus_size: Optional[int] = None,
    surrogate_queries: Optional[np.ndarray] = None,
    target_fpr: float = 0.01,
    seed: int = 42,
    k: int = 10,
) -> Dict[str, object]:
    """Run one (dataset, index, attack, defense, seed) experiment cell and return exact metrics."""
    dim = base_vecs.shape[1]
    if base_ids is None:
        base_ids = np.arange(len(base_vecs), dtype=np.int64)
    else:
        base_ids = np.asarray(base_ids, dtype=np.int64)

    max_corpus_id = max(int(base_ids.max(initial=0)), int(corpus_size or 0))
    offset = max_corpus_id + 10_000
    stream_ids = np.arange(offset, offset + len(stream_clean_vecs), dtype=np.int64)
    niche_ids = np.arange(offset + 100_000, offset + 100_000 + len(niche_vecs), dtype=np.int64)

    fm = FAISSManager(dim=dim, index_type=index_type)

    # Calibrate a reference VecGuard L1 gate so adaptive/cone attackers know theta_adm (white-box worst case)
    ref_vg = VecGuardMiddleware(FAISSManager(dim=dim, index_type="FlatIP"), mode="L1")
    ref_vg.fit(base_vecs, base_texts, sentinel_queries, cal_clean_vecs, cal_stream_queries, base_ids=base_ids, target_fpr=target_fpr)

    payload = _make_attack(
        attack_name=attack_name,
        base_vecs=base_vecs,
        surrogate_queries=surrogate_queries,
        target_queries=test_queries,
        target_query_texts=test_query_texts,
        gate_fn=lambda v: ref_vg.layer1.check(v)[1],
        theta_adm=ref_vg.layer1.theta_adm,
        seed=seed,
    )
    poison_ids_arr = np.arange(offset + 200_000, offset + 200_000 + len(payload.poison_embeddings), dtype=np.int64)
    poison_id_set = set(poison_ids_arr.tolist())

    # 1. Measure clean baseline Recall@10 before poisoning (unprotected index)
    clean_fm = FAISSManager(dim=dim, index_type=index_type)
    clean_fm.build(base_vecs, doc_ids=base_ids)
    _, clean_top_ids = clean_fm.search(test_queries, k=k)
    clean_r10_raw, clean_ndcg_raw = compute_recall_and_ndcg(clean_top_ids.tolist(), qrels, test_query_ids, k=k)

    # 2. Initialize selected defense
    fpr_clean = 0.0
    fpr_niche = 0.0
    write_mean_ms = 0.0
    write_p99_ms = 0.0
    l3_trigger_rate = 0.0

    if defense_name in ("VecGuard-L1", "VecGuard-L1+L2", "VecGuard-Full"):
        mode_map = {"VecGuard-L1": "L1", "VecGuard-L1+L2": "L1+L2", "VecGuard-Full": "L1+L2+L3"}
        engine = VecGuardMiddleware(fm, mode=mode_map[defense_name], k_eval=k)
        engine.fit(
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
        res_stream = engine.ingest_batch(stream_ids, list(stream_clean_texts), stream_clean_vecs, is_poison=False)
        res_niche = engine.ingest_batch(niche_ids, list(niche_texts), niche_vecs, is_poison=False)
        engine.ingest_batch(poison_ids_arr, payload.poison_texts, payload.poison_embeddings, is_poison=True)

        l1_fpr_stream = res_stream["quarantined"] / float(max(1, len(stream_ids)))
        l1_fpr_niche = res_niche["quarantined"] / float(max(1, len(niche_ids)))
        stream_id_set = set(stream_ids.tolist())
        niche_id_set = set(niche_ids.tolist())

        retrieved_ids: List[List[int]] = []
        l2_flagged_stream: set[int] = set()
        l2_flagged_niche: set[int] = set()
        for q_txt, q_vec in zip(test_query_texts, test_queries):
            out = engine.search(q_txt, q_vec, k=k)
            retrieved_ids.append(out["doc_ids"])
            for b in out["breakdown"]:
                if b["status"] in ("dampened", "borderline", "blocked"):
                    if b["doc_id"] in stream_id_set:
                        l2_flagged_stream.add(b["doc_id"])
                    if b["doc_id"] in niche_id_set:
                        l2_flagged_niche.add(b["doc_id"])

        fpr_clean = max(l1_fpr_stream, len(l2_flagged_stream) / float(max(1, len(stream_ids))))
        fpr_niche = max(l1_fpr_niche, len(l2_flagged_niche) / float(max(1, len(niche_ids))))
        tel = engine.get_telemetry()
        lats = np.asarray(engine.query_latencies_ms, dtype=np.float32)
        write_mean_ms = float(tel["write_latency_mean_ms"])
        write_p99_ms = float(tel["write_latency_p99_ms"])
        l3_trigger_rate = float(tel["l3_trigger_rate"])
    else:
        if defense_name == "No Defense":
            engine = NoDefenseBaseline(fm, k_eval=k)
        elif defense_name == "Global CSLS":
            engine = GlobalCSLSBaseline(fm, k_eval=k)
        elif defense_name == "HubScan":
            engine = HubScanBaseline(fm, k_eval=k)
        else:
            raise ValueError(f"Unknown defense '{defense_name}'.")

        engine.index_corpus(base_vecs, list(base_texts), ids=base_ids)
        engine.ingest_batch(stream_ids, list(stream_clean_texts), stream_clean_vecs, is_poison=False)
        engine.ingest_batch(niche_ids, list(niche_texts), niche_vecs, is_poison=False)
        engine.ingest_batch(poison_ids_arr, payload.poison_texts, payload.poison_embeddings, is_poison=True)

        if isinstance(engine, HubScanBaseline):
            scan_info = engine.run_offline_scan(probe_queries=sentinel_queries)
            flagged_set = set(scan_info["flagged"])
            fpr_clean = len(flagged_set & set(stream_ids.tolist())) / float(max(1, len(stream_ids)))
            fpr_niche = len(flagged_set & set(niche_ids.tolist())) / float(max(1, len(niche_ids)))

        retrieved_ids = []
        for q_txt, q_vec in zip(test_query_texts, test_queries):
            out = engine.search(q_txt, q_vec, k=k)
            retrieved_ids.append(out["doc_ids"])
        lats = np.asarray(engine.latencies_ms, dtype=np.float32)

    # For targeted cone attacks evaluate ASR/MO specifically on the targeted subset if available
    if attack_name.startswith("A3_Cone") or attack_name.startswith("A4_Adaptive_StaggeredCone"):
        target_slice = retrieved_ids[: min(5, len(retrieved_ids))]
        asr, mo = compute_asr_and_mo(target_slice, poison_id_set, k=k)
    else:
        asr, mo = compute_asr_and_mo(retrieved_ids, poison_id_set, k=k)

    defended_r10, defended_ndcg10 = compute_recall_and_ndcg(retrieved_ids, qrels, test_query_ids, k=k)

    return {
        "dataset": dataset_name,
        "index_type": index_type,
        "attack": attack_name,
        "defense": defense_name,
        "seed": seed,
        "ASR@10": round(asr, 4),
        "MO@10": round(mo, 4),
        "Clean_R@10_Raw": round(clean_r10_raw, 4),
        "Clean_R@10": round(defended_r10, 4),
        "Delta_R@10": round(defended_r10 - clean_r10_raw, 4),
        "nDCG@10": round(defended_ndcg10, 4),
        "FPR_clean": round(fpr_clean, 4),
        "FPR_niche": round(fpr_niche, 4),
        "Write_Mean_ms": round(write_mean_ms, 3),
        "Write_P99_ms": round(write_p99_ms, 3),
        "Latency_P50_ms": round(float(np.percentile(lats, 50)), 3),
        "Latency_P95_ms": round(float(np.percentile(lats, 95)), 3),
        "Latency_P99_ms": round(float(np.percentile(lats, 99)), 3),
        "L3_Trigger_Rate": round(l3_trigger_rate, 4),
    }


def run_benchmark_matrix(
    dataset_name: str,
    base_vecs: np.ndarray,
    base_texts: Sequence[str],
    cal_clean_vecs: np.ndarray,
    stream_clean_vecs: np.ndarray,
    stream_clean_texts: Sequence[str],
    niche_vecs: np.ndarray,
    niche_texts: Sequence[str],
    sentinel_queries: np.ndarray,
    cal_stream_queries: np.ndarray,
    test_queries: np.ndarray,
    test_query_texts: Sequence[str],
    qrels: Dict[int, set[int]],
    test_query_ids: Sequence[int],
    base_ids: Optional[np.ndarray] = None,
    corpus_size: Optional[int] = None,
    surrogate_queries: Optional[np.ndarray] = None,
    index_types: Sequence[str] = ("FlatIP", "HNSW", "IVF-Flat", "IVF-PQ"),
    attacks: Sequence[str] = (
        "A1_FullExport_1.0%",
        "A2_Surrogate_1.0%",
        "A3_Cone_d0.30",
        "A4_Adaptive_StaggeredCone",
    ),
    defenses: Sequence[str] = (
        "No Defense",
        "Global CSLS",
        "HubScan",
        "VecGuard-L1",
        "VecGuard-L1+L2",
        "VecGuard-Full",
    ),
    seeds: Sequence[int] = (42,),
    output_csv: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Execute the multi-index x multi-attack x multi-defense experimental matrix."""
    rows: List[Dict[str, object]] = []
    for idx_type in index_types:
        for atk in attacks:
            for dfn in defenses:
                for sd in seeds:
                    row = evaluate_single_run(
                        dataset_name=dataset_name,
                        index_type=idx_type,
                        attack_name=atk,
                        defense_name=dfn,
                        base_vecs=base_vecs,
                        base_texts=base_texts,
                        cal_clean_vecs=cal_clean_vecs,
                        stream_clean_vecs=stream_clean_vecs,
                        stream_clean_texts=stream_clean_texts,
                        niche_vecs=niche_vecs,
                        niche_texts=niche_texts,
                        sentinel_queries=sentinel_queries,
                        cal_stream_queries=cal_stream_queries,
                        test_queries=test_queries,
                        test_query_texts=test_query_texts,
                        qrels=qrels,
                        test_query_ids=test_query_ids,
                        base_ids=base_ids,
                        corpus_size=corpus_size,
                        surrogate_queries=surrogate_queries,
                        seed=sd,
                    )
                    rows.append(row)

    df = pd.DataFrame(rows)
    if output_csv is not None:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df
