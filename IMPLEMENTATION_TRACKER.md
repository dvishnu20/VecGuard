# VecGuard Implementation Tracker

**Project Root:** `d:\VecGuard`  
**Last Updated:** 2026-12-06  
**Approach:** Implemented phase-by-phase across **Phases 1–8** (code, configs, unit/integration tests, live FastAPI + React dashboard, local CPU benchmark + 300-DPI figures, Colab GPU notebooks, and LaTeX report + 8-slide deck). Heavy GPU encoding (`fiqa`, `hotpotqa`, `contriever`) and 4-bit `Qwen2.5-7B-Instruct` RAG evaluation are staged in `notebooks/` for Google Colab T4 GPU execution.

---

## Phase-by-Phase Status Summary

| Phase | Scope | Code & Assets Status | Execution / Verification Status |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Environment Setup & External Repos | **Done** | `.venv` created (`faiss-cpu 1.16.1`, `torch`, `transformers`, `sentence-transformers`, `beir`, `fastapi`, `pytest`); both `external/Black_Hole_Attack_for_Vector_Database` and `external/adversarial-hubness-detector` cloned & smoke-tested. |
| **Phase 2** | Datasets, Encoding & Leakage-Free Splits | **SciFact + NFCorpus Done** | `scifact` (5,183 docs / 300 queries) & `nfcorpus` (3,633 docs / 323 queries) downloaded, BGE-encoded, and split into `data/`. **Remaining (Colab T4):** `fiqa`, `hotpotqa`, and `contriever` embeddings. |
| **Phase 3** | Multi-Index FAISS Engine (`FlatIP`, `HNSW`, `IVF-Flat`, `IVF-PQ`) | **Done & Verified** | `src/indexing/faiss_manager.py` with $O(1)$ tombstone masking (`quarantined_mask`) and external `int64` ID mapping verified across all 4 index types in `tests/test_vecguard.py`. |
| **Phase 4** | 4 Threat Models (`A1`–`A4`) | **Done & Verified** | `src/attacks/blackhole_bridge.py`, `coordinated_cone.py`, `adaptive_evasion.py` implemented and executed in `master_results.csv`. **Optional:** run `hanxi19` native `run.py` CLI once `.npy` files are staged in `external/.../data/vector/`. |
| **Phase 5** | 5 Baselines & VecGuard 3-Layer Core | **Done & Verified** | `src/vecguard/{admission_gate,demand_monitor,selective_reranker,middleware}.py` and `src/baselines/{no_defense,csls_mitigation,hubscan_baseline,raguard_shortcut_check}.py` implemented & verified (real `cross-encoder/ms-marco-MiniLM-L-6-v2` cached locally). |
| **Phase 6** | Full Matrix Benchmark, RAG Eval & 300-DPI Plots | **Code Ready + Local Demo Run Done** | Local 96-row synthetic multi-index benchmark (`results/tables/master_results.csv`), `shortcut_collapse.csv`, `fpr_calibration_summary.csv`, and 4 PNGs (`results/figures/fig1..fig4.png`) generated. **Pending:** full BEIR (`scifact`, `fiqa`, `hotpotqa-100k`, 3 seeds) + 200-query `Qwen2.5-7B-Instruct` 4-bit RAG run on Colab T4 GPU. |
| **Phase 7** | Live Interactive Demo (FastAPI + React 3-Panel UI) | **Done & Built** | `demo/backend/main.py` (supports auto-loading BEIR SciFact or 8-topic fallback) and `demo/frontend/src/App.jsx` (`vite build` succeeded in 4.36s; FastAPI routes tested via `TestClient`). **Optional:** pull `qwen2.5:3b` in Ollama for local live LLM answers. |
| **Phase 8** | Verification Tests, Report & Presentation | **Done (Drafts Ready)** | `tests/test_vecguard.py` (**7/7 passed**); `report/vecguard_report.tex` and `report/vecguard_slides.md` written. **Pending:** populate final Section 5 tables/figures in `.tex` & `.md` with real BEIR + Qwen2.5-7B Colab numbers and compile `.tex` to PDF. |

---

## Implemented Files Inventory (`d:\VecGuard`)

- **Configs:** `configs/datasets.yaml`, `configs/indexes.yaml`, `configs/vecguard.yaml`, `pyproject.toml`, `requirements.txt`, `README.md`
- **External Repos:** `external/Black_Hole_Attack_for_Vector_Database/`, `external/adversarial-hubness-detector/`
- **Indexing & Splits (`src/indexing/`):** `faiss_manager.py`, `encoder.py`, `splits.py`
- **Attacks (`src/attacks/`):** `blackhole_bridge.py` (`A1`, `A2`, anti-shortcut canary passages), `coordinated_cone.py` (`A3` Alg. 1), `adaptive_evasion.py` (`A4a` Hub-Split, `A4b` Staggered Wide Cone)
- **Baselines (`src/baselines/`):** `no_defense.py`, `csls_mitigation.py` (`GlobalCSLSBaseline`, `HanxiMitigationBaseline`), `hubscan_baseline.py`, `raguard_shortcut_check.py`
- **VecGuard Core (`src/vecguard/`):** `admission_gate.py` (Layer 1), `demand_monitor.py` (Layer 2), `selective_reranker.py` (Layer 3), `middleware.py` (`VecGuardMiddleware`)
- **Evaluation & Plots (`src/eval/`):** `calibration.py`, `retrieval_benchmark.py`, `rag_pipeline.py`, `plot_results.py`, `prepare_beir.py`, `run_local_demo_benchmark.py`, `run_ablation_and_shortcut_eval.py`
- **Live Demo (`demo/`):** `demo/backend/main.py`, `demo/frontend/src/App.jsx`, `demo/frontend/dist/`
- **Colab Notebooks (`notebooks/`):** `01_colab_encode_and_attacks.ipynb`, `02_colab_full_matrix_benchmark.ipynb`, `03_colab_rag_qwen_eval.ipynb`
- **Tests (`tests/`):** `tests/test_vecguard.py` (7/7 passing)
- **Generated Local Outputs (`results/`):**
  - `results/tables/master_results.csv` (96 rows, local synthetic 12-cluster corpus)
  - `results/tables/shortcut_collapse.csv` (`naive_fnr=0.0`, `fluent_fnr=1.0`)
  - `results/tables/fpr_calibration_summary.csv` (`0.01` & `0.05` target FPR)
  - `results/figures/fig1_hero_asr_vs_recall.png`, `fig2_cross_index_internals.png`, `fig3_pareto_frontier.png`, `fig4_ablation_fpr.png`
- **Report & Slides (`report/`):** `report/vecguard_report.tex`, `report/vecguard_slides.md`

---

## Datasets Needed to Download & Where They Go

All BEIR datasets download automatically from the official UKP BEIR mirror via `src/eval/prepare_beir.py` (locally) or `notebooks/01_colab_encode_and_attacks.ipynb` (Colab GPU):

| Dataset | Size | Role in VecGuard | Target Folders | Where to Run |
| :--- | :--- | :--- | :--- | :--- |
| **`scifact`** | 5,183 docs / 300 queries | Fast local debugging & live demo corpus | `data/raw_beir/scifact/`, `data/embeddings/{model}_scifact_*.npy`, `data/splits/scifact_seed42.json` | Local CPU **or** Colab T4 |
| **`nfcorpus`** | 3,633 docs / 323 queries | Gray-Box Surrogate source (`A2` transfer) | `data/raw_beir/nfcorpus/`, `data/embeddings/{model}_nfcorpus_*.npy` | Local CPU **or** Colab T4 |
| **`fiqa`** | 57,638 docs / 648 queries | Medium-scale financial QA benchmark | `data/raw_beir/fiqa/`, `data/embeddings/{model}_fiqa_*.npy`, `data/splits/fiqa_seed42.json` | Google Colab T4 GPU |
| **`hotpotqa`** | 100k sampled docs / 3,000 queries | Flagship HNSW/IVF & Qwen2.5-7B RAG benchmark | `data/raw_beir/hotpotqa/`, `data/embeddings/{model}_hotpotqa_*.npy`, `data/splits/hotpotqa_seed42.json` | Google Colab T4 GPU |

**Models downloaded automatically by HuggingFace / Ollama:**
- Encoders: `BAAI/bge-base-en-v1.5` (primary, 768-dim) and `facebook/contriever` (secondary, 768-dim)
- Layer 3 Cross-Encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2` *(already cached locally during benchmark run)*
- Downstream RAG LLM:
  - Colab T4 GPU: `Qwen/Qwen2.5-7B-Instruct` (4-bit via `bitsandbytes`)
  - Local PC (optional for live demo): `ollama pull qwen2.5:3b`

---

## Exact Next Steps to Complete the Real-Data & Final Submission Runs

### Step 1 — Download & Encode SciFact + NFCorpus Locally (Optional CPU Run, ~3–5 min)
```powershell
.\.venv\Scripts\Activate.ps1
python -m src.eval.prepare_beir --dataset scifact --model bge
python -m src.eval.prepare_beir --dataset nfcorpus --model bge
```
Once `data/embeddings/bge_scifact_corpus.npy` exists, `demo/backend/main.py` will automatically serve real SciFact passages instead of the 8-topic demo corpus.

### Step 2 — Run Full BEIR Encoding & 4×4×6 Matrix on Free Google Colab T4 GPU
1. Upload `d:\VecGuard` to Google Drive (`MyDrive/VecGuard`).
2. Open and run `notebooks/01_colab_encode_and_attacks.ipynb` (downloads & encodes `scifact`, `nfcorpus`, `fiqa`, `hotpotqa` for both `bge` and `contriever` and saves `.npy` + splits).
3. *(Optional hanxi19 native CLI check)* Copy `data/embeddings/*.npy` to `external/Black_Hole_Attack_for_Vector_Database/data/vector/` and run:
   ```bash
   python external/Black_Hole_Attack_for_Vector_Database/run.py --model bge --src hotpotqa --mode transfer --preprocess multi_query_transfer --victim hotpotqa --eval-index-types FlatIP HNSW IVF IVFPQ
   ```
4. Open and run `notebooks/02_colab_full_matrix_benchmark.ipynb` across `scifact`, `fiqa`, and `hotpotqa` with `SEEDS = [42, 123, 2026]`. Copy the resulting `results/tables/master_results.csv` and `results/figures/*.png` back to `d:\VecGuard\results\`.

### Step 3 — Run 200-Query End-to-End `Qwen2.5-7B-Instruct` RAG Eval (Colab T4 GPU)
1. Open and run `notebooks/03_colab_rag_qwen_eval.ipynb` (4-bit `Qwen/Qwen2.5-7B-Instruct`, `temperature=0.0`).
2. Record **RAG Hijack Rate (Canary Emission %)** and **Clean Answer F1 / EM** for Clean DB vs. Poisoned No-Defense DB vs. Poisoned + VecGuard DB.

### Step 4 — Launch & Rehearse the Local Live Demo (`demo/`)
1. *(Optional real local LLM)* Run `ollama pull qwen2.5:3b` (otherwise backend uses instant extractive fallback).
2. Terminal 1 (FastAPI Backend):
   ```powershell
   .\.venv\Scripts\uvicorn.exe demo.backend.main:app --reload --port 8000
   ```
3. Terminal 2 (React + Tailwind Frontend):
   ```powershell
   cd demo\frontend
   npm run dev
   ```
4. Open `http://localhost:5173` and test switching `FlatIP`/`HNSW`/`IVF-Flat`/`IVF-PQ`, injecting `Surrogate` & `Coordinated Cone`, clicking **Inject Benign Niche Cluster**, and running **Compare**.

### Step 5 — Finalize Report & Slides (`report/`)
1. Insert the real BEIR + Qwen2.5-7B numbers and figures (`results/figures/fig1..fig4.png` + your PRISMA `vecguard_22paper_gap_heatmap.png`) into `report/vecguard_report.tex` and compile to PDF (`pdflatex` / Overleaf).
2. Populate Slides 6–7 of `report/vecguard_slides.md` with the final measured tables/charts for your 10–12 minute defense presentation.
