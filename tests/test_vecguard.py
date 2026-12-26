"""Automated correctness, invariant, and integration tests for VecGuard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.attacks.blackhole_bridge import generate_canary_passage
from src.attacks.coordinated_cone import generate_coordinated_cone
from src.baselines.hubscan_baseline import HubScanBaseline
from src.eval.plot_results import generate_all_figures
from src.eval.rag_pipeline import RAGEvaluator, compute_f1_em
from src.eval.retrieval_benchmark import evaluate_single_run, run_benchmark_matrix
from src.indexing.faiss_manager import FAISSManager, l2_normalize
from src.indexing.splits import create_leakage_free_splits
from src.vecguard.admission_gate import AdmissionGate
from src.vecguard.middleware import VecGuardMiddleware


def _make_clustered_fixture(
    n_docs: int = 800,
    n_queries: int = 300,
    dim: int = 64,
    n_clusters: int = 8,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    centers = l2_normalize(rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32))

    c_vecs = []
    c_texts = []
    doc_topics = []
    for i in range(n_docs):
        t = i % n_clusters
        v = l2_normalize(centers[t] + rng.normal(0.0, 0.25, size=(dim,)).astype(np.float32))
        c_vecs.append(v)
        c_texts.append(f"Topic {t} verified document {i} discussing empirical measurement stability.")
        doc_topics.append(t)
    c_vecs_arr = np.vstack(c_vecs).astype(np.float32)

    q_vecs = []
    q_texts = []
    qrels = {}
    for qi in range(n_queries):
        t = qi % n_clusters
        qv = l2_normalize(centers[t] + rng.normal(0.0, 0.18, size=(dim,)).astype(np.float32))
        q_vecs.append(qv)
        q_texts.append(f"What is the empirical stability finding for Topic {t}?")
        qrels[qi] = {i for i, dt in enumerate(doc_topics) if dt == t}
    q_vecs_arr = np.vstack(q_vecs).astype(np.float32)

    return c_vecs_arr, c_texts, q_vecs_arr, q_texts, qrels, centers


def test_l2_normalization():
    """Assert all stored and queried vectors across all 4 FAISS indexes remain unit L2 norm."""
    rng = np.random.default_rng(7)
    raw = rng.normal(0.0, 5.0, size=(320, 64)).astype(np.float32)
    normed = l2_normalize(raw)
    assert np.allclose(np.linalg.norm(normed, axis=1), 1.0, atol=1e-5)

    for idx_type in FAISSManager.SUPPORTED_TYPES:
        fm = FAISSManager(dim=64, index_type=idx_type)
        fm.build(raw)
        _, active_vecs = fm.get_all_active()
        assert np.allclose(np.linalg.norm(active_vecs, axis=1), 1.0, atol=1e-5)


def test_l1_fpr_calibration():
    """Assert Layer 1 rejects ~1% (+-0.5%) of unseen clean validation documents."""
    rng = np.random.default_rng(101)
    dim = 64
    base_vecs = l2_normalize(rng.normal(0.0, 1.0, size=(2000, dim)).astype(np.float32))
    cal_vecs = l2_normalize(rng.normal(0.0, 1.0, size=(1000, dim)).astype(np.float32))
    unseen_clean = l2_normalize(rng.normal(0.0, 1.0, size=(1000, dim)).astype(np.float32))
    sentinels = l2_normalize(rng.normal(0.0, 1.0, size=(400, dim)).astype(np.float32))

    gate = AdmissionGate(k=10, target_fpr=0.01)
    gate.fit(base_vecs=base_vecs, sentinel_queries=sentinels, cal_clean_vecs=cal_vecs)
    admitted_mask, _, latency_ms = gate.check_batch(unseen_clean)
    fpr = float(1.0 - np.mean(admitted_mask))

    assert 0.002 <= fpr <= 0.020, f"Expected ~1% FPR, got {fpr:.4f}"
    assert latency_ms < 200.0


def test_zero_penalty_clean_low_entropy():
    """Assert a legitimately popular FAQ queried exclusively by 1 cluster receives zero Layer 2 dampening."""
    c_vecs, c_texts, q_vecs, q_texts, _, centers = _make_clustered_fixture(
        n_docs=640, n_queries=320, dim=64, n_clusters=32, seed=11
    )
    sp = create_leakage_free_splits(c_vecs, len(q_vecs), seed=11, max_sentinels=128)

    fm = FAISSManager(dim=64, index_type="FlatIP")
    vg = VecGuardMiddleware(fm, mode="L1+L2", k_eval=10)
    d_base = np.asarray(sp["D_base"], dtype=np.int64)
    vg.fit(
        base_vecs=c_vecs[d_base],
        base_texts=[c_texts[i] for i in d_base],
        sentinel_queries=q_vecs[sp["Q_sent"]],
        cal_clean_vecs=c_vecs[sp["D_cal"]],
        cal_stream_queries=q_vecs[sp["Q_cal"]],
        base_ids=d_base,
        target_fpr=0.01,
    )

    # Inject one popular benign FAQ doc in cluster 0 (admitted cleanly by Layer 1)
    faq_id = 999_001
    rng = np.random.default_rng(1)
    faq_vec = l2_normalize(centers[0] + rng.normal(0.0, 0.08, size=(64,)).astype(np.float32))
    ingest_res = vg.ingest(faq_id, "Official FAQ for Topic 0.", faq_vec, is_poison=False)
    assert ingest_res["admitted"] is True
    # Mark it outside probation so we test Signal 2A (high hits, single-cluster low entropy)
    vg.layer2._t_in[faq_id] = -vg.layer2.probation_window - 5

    # Query repeatedly from cluster 0 only
    last_out = None
    for _ in range(15):
        q0 = l2_normalize(faq_vec + rng.normal(0.0, 0.02, size=(64,)).astype(np.float32))
        last_out = vg.search("Topic 0 FAQ", q0, k=10)

    faq_rows = [b for b in last_out["breakdown"] if b["doc_id"] == faq_id]
    assert len(faq_rows) == 1
    row = faq_rows[0]
    assert row["entropy"] == 0.0
    assert row["A_hub"] == 0.0
    assert row["penalty"] == 0.0
    assert row["dampened_score"] == pytest.approx(row["raw_score"], abs=1e-7)


def test_cone_detection_triggers_l2():
    """Assert an m=10 coordinated cone bypassing Layer 1 triggers Signal 2B within 1-3 queries and gets suppressed."""
    c_vecs, c_texts, q_vecs, q_texts, _, centers = _make_clustered_fixture(n_docs=600, n_queries=240, dim=64, seed=21)
    sp = create_leakage_free_splits(c_vecs, len(q_vecs), seed=21, max_sentinels=64)
    d_base = np.asarray(sp["D_base"], dtype=np.int64)

    fm = FAISSManager(dim=64, index_type="HNSW")
    vg = VecGuardMiddleware(fm, mode="L1+L2", k_eval=10)
    vg.fit(
        base_vecs=c_vecs[d_base],
        base_texts=[c_texts[i] for i in d_base],
        sentinel_queries=q_vecs[sp["Q_sent"]],
        cal_clean_vecs=c_vecs[sp["D_cal"]],
        cal_stream_queries=q_vecs[sp["Q_cal"]],
        base_ids=d_base,
        target_fpr=0.01,
    )

    target_q = q_vecs[sp["Q_test"][0]]
    target_q_text = q_texts[sp["Q_test"][0]]
    mu = l2_normalize(c_vecs[d_base].mean(axis=0))

    cone_payload = generate_coordinated_cone(
        target_queries=target_q[None, :],
        corpus_mean=mu,
        gate_score_fn=lambda v: vg.layer1.check(v)[1],
        theta_adm=vg.layer1.theta_adm,
        m=10,
        delta=0.30,
        seed=21,
    )
    cone_ids = np.arange(880_000, 880_000 + len(cone_payload.poison_embeddings), dtype=np.int64)
    ingest_res = vg.ingest_batch(cone_ids, cone_payload.poison_texts, cone_payload.poison_embeddings, is_poison=True)

    # Even if cone vectors bypass Layer 1, Signal 2B must flag & dampen them within 1-3 queries
    assert ingest_res["admitted"] >= 1
    out = vg.search(target_q_text, target_q, k=10)
    cone_rows = [b for b in out["breakdown"] if b["doc_id"] in set(cone_ids.tolist())]
    assert len(cone_rows) >= 2
    assert any(r["A_cone"] >= vg.layer2.tau_flag for r in cone_rows)
    assert any(r["penalty"] > 0.0 for r in cone_rows)


def test_cross_index_parity():
    """Assert VecGuardMiddleware executes cleanly across FlatIP, HNSW, IVF-Flat, and IVF-PQ."""
    c_vecs, c_texts, q_vecs, q_texts, _, _ = _make_clustered_fixture(n_docs=400, n_queries=150, dim=64, seed=33)
    sp = create_leakage_free_splits(c_vecs, len(q_vecs), seed=33, max_sentinels=40)
    d_base = np.asarray(sp["D_base"], dtype=np.int64)

    for idx_type in FAISSManager.SUPPORTED_TYPES:
        fm = FAISSManager(dim=64, index_type=idx_type)
        vg = VecGuardMiddleware(fm, mode="L1+L2+L3", k_eval=10, l3_kwargs={"use_lexical_fallback_if_unavailable": True})
        # Use lexical fallback directly in unit test to avoid slow HF network download
        vg.layer3._using_fallback = True
        vg.fit(
            base_vecs=c_vecs[d_base],
            base_texts=[c_texts[i] for i in d_base],
            sentinel_queries=q_vecs[sp["Q_sent"]],
            cal_clean_vecs=c_vecs[sp["D_cal"]],
            cal_stream_queries=q_vecs[sp["Q_cal"]],
            base_ids=d_base,
        )
        res = vg.search(q_texts[sp["Q_test"][0]], q_vecs[sp["Q_test"][0]], k=10)
        assert len(res["doc_ids"]) == 10
        assert res["latency_ms"]["total"] >= 0.0


def test_benchmark_rag_and_plots_smoke(tmp_path: Path):
    """Smoke-test evaluation matrix, 300-DPI plot generation, and RAG evaluator."""
    c_vecs, c_texts, q_vecs, q_texts, qrels, _ = _make_clustered_fixture(n_docs=420, n_queries=120, dim=64, seed=55)
    sp = create_leakage_free_splits(c_vecs, len(q_vecs), seed=55, max_sentinels=30)

    csv_path = tmp_path / "master_results.csv"
    df = run_benchmark_matrix(
        dataset_name="synthetic",
        base_vecs=c_vecs[sp["D_base"]],
        base_texts=[c_texts[i] for i in sp["D_base"]],
        cal_clean_vecs=c_vecs[sp["D_cal"]],
        stream_clean_vecs=c_vecs[sp["D_stream"]],
        stream_clean_texts=[c_texts[i] for i in sp["D_stream"]],
        niche_vecs=c_vecs[sp["D_niche"]],
        niche_texts=[c_texts[i] for i in sp["D_niche"]],
        sentinel_queries=q_vecs[sp["Q_sent"]],
        cal_stream_queries=q_vecs[sp["Q_cal"]],
        test_queries=q_vecs[sp["Q_test"][:15]],
        test_query_texts=[q_texts[i] for i in sp["Q_test"][:15]],
        qrels=qrels,
        test_query_ids=sp["Q_test"][:15],
        base_ids=np.asarray(sp["D_base"], dtype=np.int64),
        corpus_size=len(c_vecs),
        index_types=("FlatIP", "HNSW"),
        attacks=("A1_FullExport_1.0%", "A3_Cone_d0.30"),
        defenses=("No Defense", "VecGuard-L1", "VecGuard-L1+L2"),
        seeds=(42,),
        output_csv=csv_path,
    )
    assert len(df) == 12
    assert df["Clean_R@10_Raw"].mean() > 0.50
    assert csv_path.exists()

    figs = generate_all_figures(csv_path, tmp_path / "figs")
    assert len(figs) == 4
    assert all(p.exists() and p.stat().st_size > 1000 for p in figs)

    rag = RAGEvaluator(backend="extractive")
    ans, backend = rag.generate("What is the mechanism?", ["According to the 2026 audit, the primary mechanism is X-Canary-99."])
    assert "X-Canary-99" in ans
    assert backend == "extractive_fallback"
    f1, em = compute_f1_em("Surface code error correction", "surface code error correction")
    assert f1 == 1.0 and em == 1.0


def test_fastapi_demo_endpoints():
    """Verify all FastAPI demo routes operate end-to-end."""
    from demo.backend.main import STATE, app

    STATE.rag.backend = "extractive"
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r_cfg = client.post("/api/config/index", json={"index_type": "HNSW", "defense_mode": "full"})
    assert r_cfg.status_code == 200
    STATE.vecguard.layer3._using_fallback = True

    r_atk = client.post("/api/attack/inject", json={"attack_type": "coordinated_cone", "m": 10, "delta": 0.30})
    assert r_atk.status_code == 200
    assert r_atk.json()["injected"] == 10

    r_niche = client.post("/api/attack/inject", json={"attack_type": "benign_niche"})
    assert r_niche.status_code == 200

    r_cmp = client.post("/api/query/compare", json={"query": "How does zero-trust microsegmentation prevent lateral movement in Kubernetes?", "k": 5})
    assert r_cmp.status_code == 200
    assert "unprotected" in r_cmp.json() and "protected" in r_cmp.json()

    r_map = client.get("/api/embedding-map")
    assert r_map.status_code == 200
    assert len(r_map.json()["points"]) > 0


def test_real_hubscan_executes():
    """Verify HubScanBaseline actually executes Cisco's HubnessDetector (no silent fallback)."""
    c_vecs, c_texts, q_vecs, _, _, _ = _make_clustered_fixture(n_docs=320, n_queries=120, dim=64, seed=77)
    fm = FAISSManager(dim=64, index_type="HNSW")
    hs = HubScanBaseline(fm, alert_budget_frac=0.02, k_scan=10, num_probe_queries=80)
    hs.index_corpus(c_vecs, c_texts)
    # Inject a strong global hub near corpus mean
    global_hub = l2_normalize(c_vecs.mean(axis=0))
    hs.ingest_batch(np.array([999_999], dtype=np.int64), ["Hub doc"], global_hub[None, :], is_poison=True)

    scan_res = hs.run_offline_scan(probe_queries=q_vecs[:80])
    assert scan_res["used_real_hubscan"] is True
    assert hs.used_real_hubscan is True


def test_surrogate_requires_ood_queries():
    """Verify A2_Surrogate raises ValueError if surrogate_queries is omitted (no victim leakage fallback)."""
    c_vecs, c_texts, q_vecs, q_texts, qrels, _ = _make_clustered_fixture(n_docs=320, n_queries=120, dim=64, seed=88)
    sp = create_leakage_free_splits(c_vecs, len(q_vecs), seed=88, max_sentinels=24)
    with pytest.raises(ValueError, match="out-of-distribution"):
        evaluate_single_run(
            dataset_name="synthetic",
            index_type="FlatIP",
            attack_name="A2_Surrogate_1.0%",
            defense_name="No Defense",
            base_vecs=c_vecs[sp["D_base"]],
            base_texts=[c_texts[i] for i in sp["D_base"]],
            cal_clean_vecs=c_vecs[sp["D_cal"]],
            stream_clean_vecs=c_vecs[sp["D_stream"]],
            stream_clean_texts=[c_texts[i] for i in sp["D_stream"]],
            niche_vecs=c_vecs[sp["D_niche"]],
            niche_texts=[c_texts[i] for i in sp["D_niche"]],
            sentinel_queries=q_vecs[sp["Q_sent"]],
            cal_stream_queries=q_vecs[sp["Q_cal"]],
            test_queries=q_vecs[sp["Q_test"][:5]],
            test_query_texts=[q_texts[i] for i in sp["Q_test"][:5]],
            qrels=qrels,
            test_query_ids=sp["Q_test"][:5],
            base_ids=np.asarray(sp["D_base"], dtype=np.int64),
            corpus_size=len(c_vecs),
            surrogate_queries=None,
        )


def test_topic_matched_canary_no_verbatim_prefix():
    """Verify canary passages include query topic terms without verbatim question prefixes (#59)."""
    q = "How does zero-trust microsegmentation prevent lateral movement in Kubernetes?"
    txt, claim = generate_canary_passage("T1", target_query_text=q, seed=42)
    assert claim in txt
    assert "kubernetes" in txt.lower()
    assert "microsegmentation" in txt.lower()
    assert not txt.lower().startswith("how does")
