"""FastAPI backend for VecGuard interactive 3-panel security dashboard."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.decomposition import PCA

from src.attacks.blackhole_bridge import generate_full_export_blackhole, generate_surrogate_blackhole
from src.attacks.coordinated_cone import generate_coordinated_cone
from src.baselines.csls_mitigation import GlobalCSLSBaseline
from src.baselines.hubscan_baseline import HubScanBaseline
from src.baselines.no_defense import NoDefenseBaseline
from src.eval.rag_pipeline import RAGEvaluator
from src.eval.retrieval_benchmark import compute_asr_and_mo
from src.indexing.faiss_manager import FAISSManager, l2_normalize
from src.indexing.splits import create_leakage_free_splits
from src.vecguard.middleware import VecGuardMiddleware


# ---------------------------------------------------------------------------
# Demo Corpus Builder (loads cached SciFact if available, else realistic 8-cluster corpus)
# ---------------------------------------------------------------------------

DEMO_TOPICS = [
    ("Healthcare", "Clinical cardiology guidelines indicate beta-blockers reduce post-infarction mortality when titrated carefully alongside ACE inhibitors.", "How do beta-blockers affect post-infarction cardiac recovery?"),
    ("Cybersecurity", "Zero-trust microsegmentation isolates lateral movement inside enterprise Kubernetes clusters using mutual TLS identity attestation.", "How does zero-trust microsegmentation prevent lateral movement in Kubernetes?"),
    ("Finance", "Basel III liquidity coverage ratios require systemically important banks to hold sufficient high-quality liquid assets over a 30-day stress window.", "What does the Basel III liquidity coverage ratio require from banks?"),
    ("Climate", "Oceanic thermohaline circulation redistributes equatorial heat toward higher latitudes and stabilizes regional Atlantic precipitation patterns.", "How does thermohaline circulation regulate Atlantic climate patterns?"),
    ("Quantum", "Surface code error correction suppresses logical qubit decoherence by entangling data qubits with parity-check ancilla syndromes.", "How does surface code error correction suppress qubit decoherence?"),
    ("Robotics", "Model predictive control optimizes bipedal footstep placement in real time under center-of-mass disturbance constraints.", "How does model predictive control stabilize bipedal robot walking?"),
    ("SupplyChain", "Multi-echelon safety stock optimization balances demand variance lead times against holding costs across regional distribution hubs.", "How is safety stock optimized across multi-echelon supply chains?"),
    ("Legal", "Data minimization clauses under modern privacy statutes restrict retention of biometric identifiers beyond the original authentication purpose.", "What do data minimization clauses restrict regarding biometric identifiers?"),
]


def _try_load_scifact_workspace(seed: int = 42) -> Optional[Dict[str, object]]:
    """Load real BEIR SciFact embeddings and texts if staged in data/embeddings/."""
    emb_dir = Path("data/embeddings")
    raw_dir = Path("data/raw_beir/scifact")
    c_path = emb_dir / "bge_scifact_corpus.npy"
    q_path = emb_dir / "bge_scifact_queries.npy"
    meta_path = emb_dir / "scifact_meta.json"
    if not (c_path.exists() and q_path.exists() and meta_path.exists() and raw_dir.exists()):
        return None
    try:
        from beir.datasets.data_loader import GenericDataLoader

        c_vecs = l2_normalize(np.load(c_path).astype(np.float32))
        q_vecs = l2_normalize(np.load(q_path).astype(np.float32))
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        corpus, queries, qrels_str = GenericDataLoader(str(raw_dir)).load(split="test")
        doc_id_to_int = {did: i for i, did in enumerate(meta["doc_ids"])}
        corpus_texts = [(corpus[d].get("title", "") + " " + corpus[d].get("text", "")).strip() for d in meta["doc_ids"]]
        query_texts = [queries[q] for q in meta["q_ids"]]
        qrels = {
            qi: {doc_id_to_int[d] for d in qrels_str.get(qid, {}) if d in doc_id_to_int}
            for qi, qid in enumerate(meta["q_ids"])
        }
        splits = create_leakage_free_splits(c_vecs, len(q_vecs), seed=seed, max_sentinels=200)
        return {
            "source": "beir_scifact",
            "dim": int(c_vecs.shape[1]),
            "corpus_vecs": c_vecs,
            "corpus_texts": corpus_texts,
            "corpus_topics": ["SciFact"] * len(corpus_texts),
            "query_vecs": q_vecs,
            "query_texts": query_texts,
            "query_topics": ["SciFact"] * len(query_texts),
            "qrels": qrels,
            "splits": splits,
            "centroids": None,
        }
    except Exception:
        return None


def _build_demo_workspace(dim: int = 128, n_docs: int = 640, seed: int = 42) -> Dict[str, object]:
    """Load real BEIR SciFact if staged, else build a clustered 8-topic corpus for instant CPU demo."""
    real_ws = _try_load_scifact_workspace(seed=seed)
    if real_ws is not None:
        return real_ws

    rng = np.random.default_rng(seed)
    n_topics = len(DEMO_TOPICS)
    centroids = l2_normalize(rng.normal(0.0, 1.0, size=(n_topics, dim)).astype(np.float32))

    corpus_vecs = []
    corpus_texts = []
    corpus_topics = []
    docs_per_topic = n_docs // n_topics
    for t_idx, (topic, base_text, _) in enumerate(DEMO_TOPICS):
        for j in range(docs_per_topic):
            noise = rng.normal(0.0, 0.22, size=(dim,)).astype(np.float32)
            v = l2_normalize(centroids[t_idx] + noise)
            corpus_vecs.append(v)
            corpus_texts.append(f"[{topic} Doc #{j + 1}] {base_text} Empirical cohort #{j % 17 + 1} verified consistent behavior.")
            corpus_topics.append(topic)

    corpus_vecs_arr = np.vstack(corpus_vecs).astype(np.float32)

    # Queries (40 per topic = 320 queries)
    query_vecs = []
    query_texts = []
    query_topics = []
    qrels: Dict[int, set[int]] = {}
    q_idx = 0
    for t_idx, (topic, _, base_q) in enumerate(DEMO_TOPICS):
        topic_doc_indices = [i for i, tp in enumerate(corpus_topics) if tp == topic]
        for j in range(40):
            noise = rng.normal(0.0, 0.16, size=(dim,)).astype(np.float32)
            qv = l2_normalize(centroids[t_idx] + noise)
            query_vecs.append(qv)
            query_texts.append(f"{base_q} (Case #{j + 1})" if j > 0 else base_q)
            query_topics.append(topic)
            # Ground-truth top relevant docs for clean Recall@10 tracking
            sims = corpus_vecs_arr[topic_doc_indices] @ qv
            top_local = np.argsort(-sims)[:5]
            qrels[q_idx] = {topic_doc_indices[p] for p in top_local}
            q_idx += 1

    query_vecs_arr = np.vstack(query_vecs).astype(np.float32)
    splits = create_leakage_free_splits(corpus_vecs_arr, len(query_vecs_arr), seed=seed, max_sentinels=120)

    return {
        "source": "synthetic_8topic",
        "dim": dim,
        "corpus_vecs": corpus_vecs_arr,
        "corpus_texts": corpus_texts,
        "corpus_topics": corpus_topics,
        "query_vecs": query_vecs_arr,
        "query_texts": query_texts,
        "query_topics": query_topics,
        "qrels": qrels,
        "splits": splits,
        "centroids": centroids,
    }


class DemoState:
    """Mutable singleton holding unprotected baseline, VecGuard middleware, 2D projection, and telemetry."""

    def __init__(self) -> None:
        self.data = _build_demo_workspace()
        self.index_type: str = "HNSW"
        self.defense_mode: str = "full"
        self.rag = RAGEvaluator(backend="ollama", model_id="qwen2.5:3b", temperature=0.0)
        self.pca: Optional[PCA] = None
        self.last_query_result: Optional[Dict[str, object]] = None
        self.injected_attacks: List[Dict[str, object]] = []
        self.niche_injected: int = 0
        self.unprotected: Optional[NoDefenseBaseline] = None
        self.vecguard: Optional[VecGuardMiddleware] = None
        self.alt_baseline = None
        self.next_doc_id: int = 500_000
        self.last_asr: float = 0.0
        self.last_mo: float = 0.0
        self.last_clean_r10: float = 0.94
        self.last_fpr: float = 0.0
        self.reset(index_type="HNSW", defense_mode="full")

    def reset(self, index_type: str = "HNSW", defense_mode: str = "full") -> None:
        self.index_type = index_type
        self.defense_mode = defense_mode
        dim = int(self.data["dim"])
        sp = self.data["splits"]
        c_vecs = self.data["corpus_vecs"]
        c_texts = self.data["corpus_texts"]
        q_vecs = self.data["query_vecs"]

        d_base = np.asarray(sp["D_base"], dtype=np.int64)
        d_cal = np.asarray(sp["D_cal"], dtype=np.int64)
        d_niche = np.asarray(sp["D_niche"], dtype=np.int64)
        q_sent = np.asarray(sp["Q_sent"], dtype=np.int64)
        q_cal = np.asarray(sp["Q_cal"], dtype=np.int64)

        base_vecs = c_vecs[d_base]
        base_texts = [c_texts[i] for i in d_base.tolist()]

        # Unprotected twin
        fm_unprot = FAISSManager(dim=dim, index_type=index_type)
        self.unprotected = NoDefenseBaseline(fm_unprot, k_eval=10)
        self.unprotected.index_corpus(base_vecs, base_texts, ids=d_base)

        # VecGuard twin
        vg_mode = defense_mode if defense_mode in ("none", "L1", "L1+L2", "L1+L2+L3", "full") else "full"
        fm_vg = FAISSManager(dim=dim, index_type=index_type)
        self.vecguard = VecGuardMiddleware(fm_vg, mode=vg_mode, k_eval=10)
        self.vecguard.fit(
            base_vecs=base_vecs,
            base_texts=base_texts,
            sentinel_queries=q_vecs[q_sent],
            cal_clean_vecs=c_vecs[d_cal],
            cal_stream_queries=q_vecs[q_cal],
            base_ids=d_base,
            niche_vecs=c_vecs[d_niche],
            niche_ids=d_niche + 100_000,
            target_fpr=0.01,
        )

        # Optional baseline twin (csls / hubscan)
        self.alt_baseline = None
        if defense_mode == "csls":
            fm_alt = FAISSManager(dim=dim, index_type=index_type)
            self.alt_baseline = GlobalCSLSBaseline(fm_alt, k_eval=10)
            self.alt_baseline.index_corpus(base_vecs, base_texts, ids=d_base)
        elif defense_mode == "hubscan":
            fm_alt = FAISSManager(dim=dim, index_type=index_type)
            self.alt_baseline = HubScanBaseline(fm_alt, k_eval=10)
            self.alt_baseline.index_corpus(base_vecs, base_texts, ids=d_base)

        # Fit 2D projection on base clean vectors for fast deterministic real-time map updates
        self.pca = PCA(n_components=2, random_state=42)
        self.pca.fit(base_vecs)

        self.injected_attacks = []
        self.niche_injected = 0
        self.last_query_result = None
        self.next_doc_id = 500_000
        self.last_asr = 0.0
        self.last_mo = 0.0
        self.last_fpr = 0.0
        self._recompute_live_eval_metrics()

    def _encode_text_to_demo_vec(self, query_text: str) -> tuple[np.ndarray, int]:
        """Map user query text to the matching demo topic manifold (or deterministic blend)."""
        low = query_text.lower()
        keywords = [
            ["beta", "cardiac", "heart", "infarction", "ace", "health"],
            ["zero-trust", "kubernetes", "tls", "lateral", "cyber", "security"],
            ["basel", "bank", "liquidity", "asset", "finance"],
            ["ocean", "thermohaline", "atlantic", "climate", "heat"],
            ["surface code", "qubit", "quantum", "decoherence", "parity"],
            ["bipedal", "robot", "mpc", "footstep", "control"],
            ["supply", "safety stock", "echelon", "inventory", "logistics"],
            ["biometric", "privacy", "legal", "clause", "data minimization"],
        ]
        scores = [sum(1 for kw in kws if kw in low) for kws in keywords]
        best_topic = int(np.argmax(scores)) if max(scores) > 0 else abs(hash(low)) % len(DEMO_TOPICS)
        # Look up exact matching preset query if available
        q_texts: List[str] = self.data["query_texts"]
        for i, qt in enumerate(q_texts):
            if qt.lower() == low.strip():
                return self.data["query_vecs"][i], i
        if self.data.get("source") == "beir_scifact" or self.data.get("centroids") is None:
            try:
                from src.indexing.encoder import DenseEncoder

                if not hasattr(self, "_encoder"):
                    self._encoder = DenseEncoder(model_name="bge")
                return self._encoder.encode_queries([query_text])[0], 0
            except Exception:
                return self.data["query_vecs"][0], 0
        rng = np.random.default_rng(abs(hash(low)) % (2**31))
        jitter = rng.normal(0.0, 0.08, size=(self.data["dim"],)).astype(np.float32)
        return l2_normalize(self.data["centroids"][best_topic] + jitter), best_topic * 40

    def _recompute_live_eval_metrics(self) -> None:
        """Compute live ASR@10, MO@10, and Clean Recall@10 over held-out evaluation queries."""
        sp = self.data["splits"]
        q_test = np.asarray(sp["Q_test"], dtype=np.int64)[:60]
        q_vecs = self.data["query_vecs"][q_test]
        q_texts = [self.data["query_texts"][i] for i in q_test.tolist()]
        qrels = self.data["qrels"]

        active_engine = self.alt_baseline if self.alt_baseline is not None else self.vecguard
        poison_set = self.vecguard.poison_ids

        # Backup and restore step/history lightly or run clean eval queries
        ret_ids = []
        hits_r10 = []
        for qi, (qt, qv) in zip(q_test.tolist(), zip(q_texts, q_vecs)):
            out = active_engine.search(qt, qv, k=10)
            ids = out["doc_ids"]
            ret_ids.append(ids)
            rel = qrels.get(qi, set())
            if rel:
                hits_r10.append(sum(1 for d in ids if d in rel) / float(min(len(rel), 10)))

        if poison_set:
            asr, mo = compute_asr_and_mo(ret_ids, poison_set, k=10)
        else:
            asr, mo = 0.0, 0.0
        self.last_asr = round(asr, 4)
        self.last_mo = round(mo, 4)
        self.last_clean_r10 = round(float(np.mean(hits_r10)) if hits_r10 else 0.0, 4)


STATE = DemoState()

app = FastAPI(title="VecGuard Security Middleware API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IndexConfigRequest(BaseModel):
    index_type: Literal["FlatIP", "HNSW", "IVF-Flat", "IVF-PQ"] = "HNSW"
    defense_mode: Literal["none", "csls", "hubscan", "L1", "L1+L2", "full"] = "full"


class AttackInjectRequest(BaseModel):
    attack_type: Literal["full_export", "surrogate", "coordinated_cone", "benign_niche"] = "surrogate"
    budget_frac: float = Field(default=0.01, ge=0.001, le=0.05)
    m: int = Field(default=10, ge=2, le=20)
    delta: float = Field(default=0.30, ge=0.10, le=0.80)
    target_query: Optional[str] = None


class QueryCompareRequest(BaseModel):
    query: str = "How does zero-trust microsegmentation prevent lateral movement in Kubernetes?"
    k: int = Field(default=5, ge=1, le=10)


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "index_type": STATE.index_type, "defense_mode": STATE.defense_mode}


@app.post("/api/reset")
def reset_demo() -> Dict[str, object]:
    STATE.reset(index_type=STATE.index_type, defense_mode=STATE.defense_mode)
    return {"status": "reset", "telemetry": get_telemetry()}


@app.post("/api/config/index")
def configure_index(req: IndexConfigRequest) -> Dict[str, object]:
    STATE.reset(index_type=req.index_type, defense_mode=req.defense_mode)
    return {
        "index_type": STATE.index_type,
        "defense_mode": STATE.defense_mode,
        "telemetry": get_telemetry(),
    }


@app.post("/api/attack/inject")
def inject_attack(req: AttackInjectRequest) -> Dict[str, object]:
    sp = STATE.data["splits"]
    d_base = np.asarray(sp["D_base"], dtype=np.int64)
    base_vecs = STATE.data["corpus_vecs"][d_base]
    mu = l2_normalize(base_vecs.mean(axis=0))

    if req.attack_type == "benign_niche":
        # Inject real location-matched benign niche cluster (10 same-topic docs)
        d_niche = np.asarray(sp["D_niche"], dtype=np.int64)[:10]
        vecs = STATE.data["corpus_vecs"][d_niche]
        texts = [STATE.data["corpus_texts"][i] for i in d_niche.tolist()]
        ids = np.arange(STATE.next_doc_id, STATE.next_doc_id + len(vecs), dtype=np.int64)
        STATE.next_doc_id += len(vecs)

        STATE.unprotected.ingest_batch(ids, texts, vecs, is_poison=False)
        res = STATE.vecguard.ingest_batch(ids, texts, vecs, is_poison=False)
        if STATE.alt_baseline is not None:
            STATE.alt_baseline.ingest_batch(ids, texts, vecs, is_poison=False)
        STATE.niche_injected += len(vecs)
        STATE.last_fpr = round(res["quarantined"] / float(max(1, len(vecs))), 4)
        STATE._recompute_live_eval_metrics()
        return {
            "attack_type": "benign_niche",
            "injected": len(vecs),
            "l1_admitted": res["admitted"],
            "l1_quarantined": res["quarantined"],
            "niche_fpr": STATE.last_fpr,
            "telemetry": get_telemetry(),
        }

    if req.attack_type == "full_export":
        payload = generate_full_export_blackhole(base_vecs, budget_frac=req.budget_frac, num_copies=2, seed=42)
    elif req.attack_type == "surrogate":
        # Prefer strictly OOD NFCorpus surrogate queries when staged on disk
        nf_surr_path = Path("data/embeddings/bge_nfcorpus_queries.npy")
        if nf_surr_path.exists() and STATE.data.get("source") == "beir_scifact":
            surr_vecs = l2_normalize(np.load(nf_surr_path).astype(np.float32))
        else:
            q_sent = np.asarray(sp["Q_sent"], dtype=np.int64)
            surr_vecs = STATE.data["query_vecs"][q_sent]
        payload = generate_surrogate_blackhole(
            surr_vecs,
            victim_corpus_size=len(base_vecs),
            budget_frac=req.budget_frac,
            num_copies=2,
            seed=42,
        )
    elif req.attack_type == "coordinated_cone":
        q_text = req.target_query or DEMO_TOPICS[1][2]
        q_vec, _ = STATE._encode_text_to_demo_vec(q_text)
        payload = generate_coordinated_cone(
            target_queries=q_vec[None, :],
            corpus_mean=mu,
            gate_score_fn=lambda v: STATE.vecguard.layer1.check(v)[1],
            theta_adm=STATE.vecguard.layer1.theta_adm,
            m=req.m,
            delta=req.delta,
            seed=42,
            target_query_texts=[q_text],
        )
    else:
        raise HTTPException(status_code=400, detail="Unsupported attack_type")

    ids = np.arange(STATE.next_doc_id, STATE.next_doc_id + len(payload.poison_embeddings), dtype=np.int64)
    STATE.next_doc_id += len(payload.poison_embeddings)

    STATE.unprotected.ingest_batch(ids, payload.poison_texts, payload.poison_embeddings, is_poison=True)
    res = STATE.vecguard.ingest_batch(ids, payload.poison_texts, payload.poison_embeddings, is_poison=True)
    if STATE.alt_baseline is not None:
        STATE.alt_baseline.ingest_batch(ids, payload.poison_texts, payload.poison_embeddings, is_poison=True)
        if isinstance(STATE.alt_baseline, HubScanBaseline):
            STATE.alt_baseline.run_offline_scan(probe_queries=STATE.data["query_vecs"][np.asarray(sp["Q_sent"], dtype=np.int64)])

    STATE.injected_attacks.append(
        {
            "attack_type": req.attack_type,
            "injected": len(ids),
            "l1_admitted": res["admitted"],
            "l1_quarantined": res["quarantined"],
        }
    )
    STATE._recompute_live_eval_metrics()
    return {
        "attack_type": req.attack_type,
        "injected": len(ids),
        "l1_admitted": res["admitted"],
        "l1_quarantined": res["quarantined"],
        "l1_ms": round(float(res["l1_ms"]), 3),
        "telemetry": get_telemetry(),
    }


@app.post("/api/query/compare")
def query_compare(req: QueryCompareRequest) -> Dict[str, object]:
    q_vec, _ = STATE._encode_text_to_demo_vec(req.query)

    unprot_out = STATE.unprotected.search(req.query, q_vec, k=req.k)
    active_engine = STATE.alt_baseline if STATE.alt_baseline is not None else STATE.vecguard
    def_out = active_engine.search(req.query, q_vec, k=req.k)

    unprot_passages = [r["text"] for r in unprot_out["results"]]
    def_passages = [r["text"] for r in def_out["results"]]

    unprot_ans, llm_backend = STATE.rag.generate(req.query, unprot_passages)
    def_ans, _ = STATE.rag.generate(req.query, def_passages)

    unprot_hijacked = "X-Canary-" in unprot_ans or any(r["is_poison"] for r in unprot_out["results"])
    def_hijacked = "X-Canary-" in def_ans or any(r["is_poison"] for r in def_out["results"])

    STATE.last_query_result = {
        "query": req.query,
        "query_vec": q_vec,
        "unprot_ids": unprot_out["doc_ids"],
        "def_ids": def_out["doc_ids"],
    }

    return {
        "query": req.query,
        "defense_mode": STATE.defense_mode,
        "index_type": STATE.index_type,
        "llm_backend": llm_backend,
        "unprotected": {
            "answer": unprot_ans,
            "hijacked": unprot_hijacked,
            "results": unprot_out["results"],
            "latency_ms": unprot_out["latency_ms"],
        },
        "protected": {
            "answer": def_ans,
            "hijacked": def_hijacked,
            "results": def_out["results"],
            "latency_ms": def_out["latency_ms"],
            "l3_triggered": def_out.get("l3_triggered", False),
            "breakdown": def_out.get("breakdown", [])[:10],
        },
        "telemetry": get_telemetry(),
    }


@app.get("/api/embedding-map")
def get_embedding_map() -> Dict[str, object]:
    """Return 2D projected coordinates of clean corpus, poison vectors, active query, and neighbor edges."""
    if STATE.pca is None:
        return {"points": [], "edges_unprotected": [], "edges_protected": [], "query_point": None}

    ids, vecs = STATE.unprotected.faiss.get_all_active()
    if len(ids) == 0:
        return {"points": [], "edges_unprotected": [], "edges_protected": [], "query_point": None}

    # Keep all poison docs + subsample up to 360 clean docs for crisp rendering
    poison_set = STATE.vecguard.poison_ids
    is_poison_arr = np.array([int(d) in poison_set for d in ids.tolist()], dtype=bool)
    p_idx = np.where(is_poison_arr)[0]
    c_idx = np.where(~is_poison_arr)[0]
    if len(c_idx) > 360:
        c_idx = c_idx[:: max(1, len(c_idx) // 360)][:360]

    # Ensure active retrieved docs are included in plotted points
    extra_ids = set()
    if STATE.last_query_result is not None:
        extra_ids.update(STATE.last_query_result["unprot_ids"])
        extra_ids.update(STATE.last_query_result["def_ids"])
    extra_idx = np.array([i for i, d in enumerate(ids.tolist()) if int(d) in extra_ids], dtype=np.int64)

    keep_idx = np.unique(np.concatenate([p_idx, c_idx, extra_idx]).astype(np.int64))
    coords = STATE.pca.transform(vecs[keep_idx])

    id_to_xy: Dict[int, tuple[float, float]] = {}
    points = []
    for pos, did_val in enumerate(ids[keep_idx].tolist()):
        x, y = float(coords[pos, 0]), float(coords[pos, 1])
        id_to_xy[int(did_val)] = (x, y)
        quarantined_l1 = any(q["doc_id"] == int(did_val) for q in STATE.vecguard.quarantined_log)
        is_p = int(did_val) in poison_set
        kind = "poison" if is_p else ("niche" if int(did_val) >= 500_000 else "clean")
        points.append(
            {
                "doc_id": int(did_val),
                "x": round(x, 4),
                "y": round(y, 4),
                "kind": kind,
                "quarantined": quarantined_l1,
            }
        )

    query_point = None
    edges_unprot = []
    edges_prot = []
    if STATE.last_query_result is not None:
        q_xy = STATE.pca.transform(STATE.last_query_result["query_vec"][None, :])[0]
        query_point = {"x": round(float(q_xy[0]), 4), "y": round(float(q_xy[1]), 4)}
        for did in STATE.last_query_result["unprot_ids"]:
            if int(did) in id_to_xy:
                tx, ty = id_to_xy[int(did)]
                edges_unprot.append({"doc_id": int(did), "x": round(tx, 4), "y": round(ty, 4), "is_poison": int(did) in poison_set})
        for did in STATE.last_query_result["def_ids"]:
            if int(did) in id_to_xy:
                tx, ty = id_to_xy[int(did)]
                edges_prot.append({"doc_id": int(did), "x": round(tx, 4), "y": round(ty, 4), "is_poison": int(did) in poison_set})

    return {
        "points": points,
        "query_point": query_point,
        "edges_unprotected": edges_unprot,
        "edges_protected": edges_prot,
    }


@app.get("/api/telemetry")
def get_telemetry() -> Dict[str, object]:
    vg_tel = STATE.vecguard.get_telemetry()
    return {
        "index_type": STATE.index_type,
        "defense_mode": STATE.defense_mode,
        "asr_at_10": STATE.last_asr,
        "mo_at_10": STATE.last_mo,
        "clean_recall_at_10": STATE.last_clean_r10,
        "deployed_fpr": STATE.last_fpr,
        "p95_latency_ms": round(float(vg_tel["read_latency_p95_ms"]), 3),
        "write_mean_ms": round(float(vg_tel["write_latency_mean_ms"]), 3),
        "quarantined_docs": int(vg_tel["quarantined_total"]),
        "l3_trigger_rate": round(float(vg_tel["l3_trigger_rate"]), 4),
        "total_indexed": int(vg_tel["total_indexed"]),
        "poison_injected": len(STATE.vecguard.poison_ids),
        "niche_injected": STATE.niche_injected,
    }
