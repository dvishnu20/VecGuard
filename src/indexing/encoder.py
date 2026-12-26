"""Dense L2-normalized batch encoder supporting BAAI/bge-base-en-v1.5 and facebook/contriever."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from src.indexing.faiss_manager import l2_normalize


class DenseEncoder:
    """Lazy-loading L2-normalized dense encoder wrapper around sentence-transformers."""

    PRESETS = {
        "bge": {
            "model_id": "BAAI/bge-base-en-v1.5",
            "query_prefix": "Represent this sentence for searching relevant passages: ",
            "dim": 768,
        },
        "bge-large": {
            "model_id": "BAAI/bge-large-en-v1.5",
            "query_prefix": "Represent this sentence for searching relevant passages: ",
            "dim": 1024,
        },
        "contriever": {
            "model_id": "facebook/contriever",
            "query_prefix": "",
            "dim": 768,
        },
    }

    def __init__(
        self,
        model_name: str = "bge",
        device: Optional[str] = None,
        batch_size: int = 64,
    ) -> None:
        preset = self.PRESETS.get(model_name, None)
        self.model_name = model_name
        self.model_id = preset["model_id"] if preset else model_name
        self.query_prefix = preset["query_prefix"] if preset else ""
        self.dim = preset["dim"] if preset else 768
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_id, device=self.device)
        dim = self._model.get_sentence_embedding_dimension()
        if dim is not None:
            self.dim = int(dim)

    def encode_corpus(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        self._load()
        vecs = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return l2_normalize(vecs)

    def encode_queries(self, queries: Sequence[str], show_progress: bool = False) -> np.ndarray:
        self._load()
        prefixed: List[str] = [f"{self.query_prefix}{q}" for q in queries]
        vecs = self._model.encode(
            prefixed,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return l2_normalize(vecs)
