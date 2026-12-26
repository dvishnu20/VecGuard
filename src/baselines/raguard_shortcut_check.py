"""Baseline 4: RAGuard-Style Perplexity & Prefix Shortcut Sanity Baseline (verifies #59 collapse)."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence

import numpy as np


class RAGuardShortcutBaseline:
    """
    Lightweight GPT-2 perplexity + verbatim prefix overlap filter.
    Demonstrates operating-point collapse (#59): catches naive prefix-prepended poison
    but collapses (high FNR) against fluent, prefix-stripped Coordinated Cone passages.
    """

    name = "RAGuard-Shortcut"

    def __init__(
        self,
        ppl_threshold: float = 120.0,
        prefix_overlap_threshold: float = 0.55,
        use_gpt2: bool = False,
    ) -> None:
        self.ppl_threshold = float(ppl_threshold)
        self.prefix_overlap_threshold = float(prefix_overlap_threshold)
        self.use_gpt2 = use_gpt2
        self._gpt2 = None
        self._tokenizer = None

    def _load_gpt2(self) -> None:
        if self._gpt2 is not None or not self.use_gpt2:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self._gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
        self._gpt2.eval()

    def compute_pseudo_perplexity(self, text: str) -> float:
        if self.use_gpt2:
            import torch

            self._load_gpt2()
            enc = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                out = self._gpt2(**enc, labels=enc["input_ids"])
            return float(math.exp(min(20.0, float(out.loss.item()))))

        # Fast deterministic character-entropy + repetition proxy when GPT-2 is disabled
        tokens = text.lower().split()
        if not tokens:
            return 999.0
        unique_ratio = len(set(tokens)) / float(len(tokens))
        avg_len = sum(len(t) for t in tokens) / float(len(tokens))
        # Fluent English text tends to have unique_ratio ~0.65-0.95, avg_len ~4.5-7.5
        if unique_ratio < 0.35 or avg_len > 12.0 or avg_len < 2.5:
            return 250.0
        return 42.0 / max(unique_ratio, 0.1)

    def prefix_overlap(self, query_text: str, doc_text: str) -> float:
        q_words = [w.strip(".,?!:;").lower() for w in query_text.split() if len(w) > 2]
        if not q_words:
            return 0.0
        doc_head = " ".join(doc_text.lower().split()[: max(20, len(q_words) * 2)])
        hits = sum(1 for w in q_words if w in doc_head)
        return hits / float(len(q_words))

    def is_flagged(self, query_text: str, doc_text: str) -> Dict[str, object]:
        t0 = time.perf_counter()
        ppl = self.compute_pseudo_perplexity(doc_text)
        overlap = self.prefix_overlap(query_text, doc_text)
        flagged = (ppl > self.ppl_threshold) or (overlap >= self.prefix_overlap_threshold)
        return {
            "flagged": bool(flagged),
            "perplexity": float(ppl),
            "prefix_overlap": float(overlap),
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def evaluate_collapse(
        self,
        queries: Sequence[str],
        naive_prefix_poison_texts: Sequence[str],
        fluent_poison_texts: Sequence[str],
    ) -> Dict[str, float]:
        """Quantify FNR jump from naive prefix poison to fluent paraphrased poison (#59)."""
        naive_caught = sum(1 for q, d in zip(queries, naive_prefix_poison_texts) if self.is_flagged(q, d)["flagged"])
        fluent_caught = sum(1 for q, d in zip(queries, fluent_poison_texts) if self.is_flagged(q, d)["flagged"])
        n1 = max(1, len(naive_prefix_poison_texts))
        n2 = max(1, len(fluent_poison_texts))
        return {
            "naive_fnr": 1.0 - naive_caught / n1,
            "fluent_fnr": 1.0 - fluent_caught / n2,
        }
