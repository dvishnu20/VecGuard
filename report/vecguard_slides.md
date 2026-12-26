# VecGuard: 10–12 Minute Defense Presentation (8 Slides)

---

## Slide 1 — Hook: Vector Databases Are Quietly Hijackable
- **The Threat**: Injecting just **1% adversarial vectors** into an HNSW index hijacks up to **95.3%** of queries (Black-Hole) and flips downstream RAG answers **88%** of the time (Coordinated Cones).
- **The Dilemma**: Existing defenses either shatter benign recall, take **0.77–17.4 s/query** with LLM/perplexity loops, or miss targeted cones entirely.
- **VecGuard Goal**: Defend exact, graph, and partitioned FAISS indexes (`FlatIP`, `HNSW`, `IVF-Flat`, `IVF-PQ`) at **sub-20 ms** query latency and strict **1% deployed FPR**.

---

## Slide 2 — PRISMA Gap Heatmap (59 Sources, 22 Tier-1 Studies)
- Why every prior defense class fails:
  1. **Static Centroid Detectors**: Collapse from 98.3% to 13.5% TPR on off-center Gray-Box Surrogate attacks.
  2. **Offline Scanners (HubScan)**: Leave live exposure windows between periodic scans and miss low-volume adaptive hubs.
  3. **Write-Time Geometry Alone**: Catches only 4.2% of $m=10$ Coordinated Cones at 1% FPR (AUC 0.46 vs. benign niche uploads).
  4. **Query-Time Text Shortcuts**: Perplexity/prefix filters suffer operating-point collapse (FNR 0.000 $\to$ 0.986) under fluent paraphrasing.
- **0 / 22 Tier-1 papers** combine inline write gating, streaming telemetry, and conditional reranking across all 4 FAISS index families.

---

## Slide 3 — VecGuard 3-Layer Architecture
- **Write Path — Layer 1 (`AdmissionGate`)**: Sentinel-Query Reverse-$k$NN hit rate $h(d_{\text{new}})$ calibrated strictly at 1% / 5% clean FPR ($\theta_{\text{adm}}$); quarantines hubs before HNSW graph corruption.
- **Read Path — Layer 2 (`DemandMonitor`)**: Streaming $K=32$ cluster telemetry ($\gamma=0.995$ lazy exponential decay):
  - **Signal 2A**: Cross-Cluster Entropy $E(d)$ $\times$ MAD-scaled hubness $z$-score (zero penalty on popular single-cluster FAQs).
  - **Signal 2B**: Probation Co-Retrieval Tight-Cone Density $\rho_{\text{cone}}$ $\times$ demand-surge ratio (catches targeted cones).
  - **Selective CSLS Dampening**: Penalizes only $A(d,q) \ge \tau_{\text{flag}}$.
- **Pre-RAG Path — Layer 3 (`SelectiveReranker`)**: Conditional `ms-marco-MiniLM-L-6-v2` Cross-Encoder triggered only on borderline candidates.

---

## Slide 4 — Experimental Protocol (Zero Data Leakage)
- **Datasets**: SciFact (5.1k), FiQA (57.6k), HotpotQA-100k + NFCorpus surrogate source (`BAAI/bge-base-en-v1.5`, `facebook/contriever`).
- **Leakage-Free Splits**: 85% `D_base`, 5% `D_cal`, 5% `D_stream`, 5% location-matched `D_niche`; 20% `Q_sent`, 20% `Q_cal`, 60% `Q_test`.
- **4 Threat Models × 4 Indexes × 6 Defenses**:
  - A1 Full-Export Black-Hole, A2 Surrogate Transfer, A3 Alg. 1 Coordinated Cone, A4 Adaptive Hub-Split & Staggered Cone.
  - Strict frozen 1% / 5% operating-point thresholds (`calibration.py`).

---

## Slide 5 — Live Demo Walkthrough (FastAPI + React 3-Panel Dashboard)
1. **Panel 1 (2D Space Map)**: Inject Gray-Box Surrogate & Coordinated Cone vectors live; watch query-to-neighbor edges snap back to clean clusters when VecGuard is ON.
2. **Panel 2 (Side-by-Side RAG Inspector)**: Compare Unprotected hijacked canary output vs. VecGuard grounded answer + Layer 1/2/3 telemetry breakdown.
3. **Panel 3 (Telemetry & Benign Niche Control)**: Inject 10 real same-topic niche docs (`D_niche`) to verify VecGuard preserves ~1% deployed FPR.

---

## Slide 6 — Main Quantitative Results (`fig1_hero_asr_vs_recall.png` & RAG Eval)
- Compare `ASR@10`, `MO@10`, `Clean Recall@10`, and downstream `Qwen2.5-7B-Instruct` **RAG Hijack Rate / Clean F1** across:
  - No Defense, Global CSLS, HubScan, VecGuard-L1, VecGuard-L1+L2, VecGuard-Full.
- Verify RAGuard shortcut collapse on prefix-stripped fluent canary passages (`results/tables/shortcut_collapse.csv`).

---

## Slide 7 — Database Internals & Systems Overhead (`fig2` & `fig3`)
- **Cross-Index Behavior**: `FlatIP` vs. `HNSW` ($M=32$) vs. `IVF-Flat` vs. `IVF-PQ` ($m=32, 8\text{ bits}$).
- **$O(1)$ Tombstone Masking**: Quarantine flagged IDs in microseconds with zero HNSW/IVF index rebuilds.
- **Pareto Frontier**: Millisecond write/read SLO decomposition (FAISS fetch + Layer 2 vectorized telemetry + rare conditional Layer 3).

---

## Slide 8 — Ablations, Honest Limitations & Future Work (`fig4_ablation_fpr.png`)
- **Ablation Proof**: L1 blocks Full-Export & Surrogate hubs; L2 closes the Coordinated Cone & Hub-Splitting gap; L3 resolves borderline ambiguity.
- **Honest Limitations**:
  - Static frozen thresholds require periodic recalibration under non-stationary topic drift.
  - Distributed multi-shard deployments need periodic telemetry gossip synchronization.
  - Evaluated on dense text encoders; multimodal CLIP cross-space hubs remain future work.
