"""CLI utility to download BEIR datasets, encode L2-normalized embeddings, and save leakage-free splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np

from src.indexing.encoder import DenseEncoder
from src.indexing.splits import create_leakage_free_splits


def prepare_dataset(
    dataset: str = "scifact",
    model_name: str = "bge",
    max_corpus: Optional[int] = None,
    max_queries: Optional[int] = None,
    seed: int = 42,
    raw_dir: str = "data/raw_beir",
    emb_dir: str = "data/embeddings",
    split_dir: str = "data/splits",
    batch_size: int = 64,
) -> Path:
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader

    raw_path = Path(raw_dir)
    emb_path = Path(emb_dir)
    sp_path = Path(split_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    emb_path.mkdir(parents=True, exist_ok=True)
    sp_path.mkdir(parents=True, exist_ok=True)

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    data_folder = util.download_and_unzip(url, str(raw_path))
    corpus, queries, qrels = GenericDataLoader(data_folder=data_folder).load(split="test")

    doc_ids = list(corpus.keys())
    if max_corpus and len(doc_ids) > max_corpus:
        qrel_docs = {d for qd in qrels.values() for d in qd.keys()}
        keep = [d for d in doc_ids if d in qrel_docs]
        rest = [d for d in doc_ids if d not in qrel_docs][: max(0, max_corpus - len(keep))]
        doc_ids = keep + rest

    q_ids = list(queries.keys())
    if max_queries and len(q_ids) > max_queries:
        q_ids = q_ids[:max_queries]

    doc_texts = [(corpus[d].get("title", "") + " " + corpus[d].get("text", "")).strip() for d in doc_ids]
    q_texts = [queries[q] for q in q_ids]

    meta_out = emb_path / f"{dataset}_meta.json"
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump({"doc_ids": doc_ids, "q_ids": q_ids, "qrels": qrels}, f)

    enc = DenseEncoder(model_name=model_name, batch_size=batch_size)
    c_vecs = enc.encode_corpus(doc_texts, show_progress=True)
    q_vecs = enc.encode_queries(q_texts, show_progress=True)

    assert np.allclose(np.linalg.norm(c_vecs, axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(q_vecs, axis=1), 1.0, atol=1e-4)

    c_out = emb_path / f"{model_name}_{dataset}_corpus.npy"
    q_out = emb_path / f"{model_name}_{dataset}_queries.npy"
    np.save(c_out, c_vecs)
    np.save(q_out, q_vecs)

    split_out = sp_path / f"{dataset}_seed{seed}.json"
    create_leakage_free_splits(c_vecs, len(q_vecs), seed=seed, save_path=split_out)
    return c_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and encode BEIR datasets for VecGuard.")
    parser.add_argument("--dataset", default="scifact", choices=["scifact", "nfcorpus", "fiqa", "hotpotqa"])
    parser.add_argument("--model", default="bge", choices=["bge", "bge-large", "contriever"])
    parser.add_argument("--max-corpus", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    out = prepare_dataset(
        dataset=args.dataset,
        model_name=args.model,
        max_corpus=args.max_corpus,
        max_queries=args.max_queries,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    print(f"Prepared embeddings at {out}")


if __name__ == "__main__":
    main()
