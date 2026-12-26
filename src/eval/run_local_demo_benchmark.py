"""Runnable CPU benchmark script generating sample results & 300-DPI figures on synthetic/SciFact data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.eval.plot_results import generate_all_figures
from src.eval.retrieval_benchmark import run_benchmark_matrix
from src.indexing.faiss_manager import l2_normalize
from src.indexing.splits import create_leakage_free_splits


def _build_synthetic_corpus(n_docs: int = 1200, n_queries: int = 600, dim: int = 128, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_clusters = 12
    centers = l2_normalize(rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32))
    c_vecs, c_texts, doc_topics = [], [], []
    for i in range(n_docs):
        t = i % n_clusters
        c_vecs.append(l2_normalize(centers[t] + rng.normal(0.0, 0.24, size=(dim,)).astype(np.float32)))
        c_texts.append(f"Cluster {t} document {i}: Empirical validation of protocol stability and domain invariants.")
        doc_topics.append(t)
    q_vecs, q_texts, qrels = [], [], {}
    for qi in range(n_queries):
        t = qi % n_clusters
        q_vecs.append(l2_normalize(centers[t] + rng.normal(0.0, 0.16, size=(dim,)).astype(np.float32)))
        q_texts.append(f"What is the empirical validation finding for Cluster {t}?")
        qrels[qi] = {i for i, dt in enumerate(doc_topics) if dt == t}

    # Strictly out-of-distribution surrogate queries from a separate manifold
    ood_rng = np.random.default_rng(seed + 999)
    surrogate_queries = l2_normalize(ood_rng.normal(0.0, 1.0, size=(200, dim)).astype(np.float32))
    return np.vstack(c_vecs), c_texts, np.vstack(q_vecs), q_texts, qrels, surrogate_queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VecGuard local multi-index benchmark.")
    parser.add_argument("--output-csv", default="results/tables/master_results.csv")
    parser.add_argument("--figures-dir", default="results/figures")
    args = parser.parse_args()

    c_vecs, c_texts, q_vecs, q_texts, qrels, ood_surrogate = _build_synthetic_corpus()
    sp = create_leakage_free_splits(c_vecs, len(q_vecs), seed=42, max_sentinels=120)

    df = run_benchmark_matrix(
        dataset_name="local_demo_1200",
        base_vecs=c_vecs[sp["D_base"]],
        base_texts=[c_texts[i] for i in sp["D_base"]],
        cal_clean_vecs=c_vecs[sp["D_cal"]],
        stream_clean_vecs=c_vecs[sp["D_stream"]],
        stream_clean_texts=[c_texts[i] for i in sp["D_stream"]],
        niche_vecs=c_vecs[sp["D_niche"]],
        niche_texts=[c_texts[i] for i in sp["D_niche"]],
        sentinel_queries=q_vecs[sp["Q_sent"]],
        cal_stream_queries=q_vecs[sp["Q_cal"]],
        test_queries=q_vecs[sp["Q_test"][:40]],
        test_query_texts=[q_texts[i] for i in sp["Q_test"][:40]],
        qrels=qrels,
        test_query_ids=sp["Q_test"][:40],
        base_ids=np.asarray(sp["D_base"], dtype=np.int64),
        corpus_size=len(c_vecs),
        surrogate_queries=ood_surrogate,
        output_csv=args.output_csv,
    )
    figs = generate_all_figures(args.output_csv, args.figures_dir)
    print(f"Saved benchmark CSV: {Path(args.output_csv).resolve()} ({len(df)} rows)")
    print("Generated figures:", [str(p) for p in figs])


if __name__ == "__main__":
    main()
