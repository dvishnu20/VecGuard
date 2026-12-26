# VecGuard: Autonomous, Workload-Aware Security Middleware for Vector DBMS

VecGuard defends Approximate Nearest Neighbor (ANN) retrieval and downstream RAG pipelines against **Full-Export Black-Hole**, **Gray-Box Surrogate Dataset**, **Adaptive Coordinated Cone**, and **VecGuard-Aware Evasion** attacks—across `FlatIP`, `HNSW`, `IVF-Flat`, and `IVF-PQ`—while preserving benign recall, sub-20 ms query latency, and strict deployed 1% / 5% FPR guarantees.

## Architecture

- **Layer 1 (`src/vecguard/admission_gate.py`)**: Sentinel-Query Reverse-$k$NN Admission Gate on the write path, calibrated at strict 1% clean FPR.
- **Layer 2 (`src/vecguard/demand_monitor.py`)**: Dual-signal streaming workload telemetry combining Cross-Cluster Entropy + MAD-scaled Hubness (Signal 2A) with Probation Co-Retrieval Tight-Cone Density & Demand-Surge monitoring (Signal 2B) and selective CSLS-style dampening.
- **Layer 3 (`src/vecguard/selective_reranker.py`)**: Conditional Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) triggered strictly on borderline candidates.
- **Unified Proxy (`src/vecguard/middleware.py`)**: Drop-in `ingest()`, `search()`, `quarantine()`, `get_telemetry()`, and `export_umap_state()` across all 4 FAISS index types with $O(1)$ tombstone masking.

## Quickstart

### 1. Python Setup & Tests
```powershell
.\.venv\Scripts\Activate.ps1
pytest -v
```

### 2. Live Interactive Demo (FastAPI + React)
Terminal 1 (Backend):
```powershell
.\.venv\Scripts\uvicorn.exe demo.backend.main:app --reload --port 8000
```
Terminal 2 (Frontend):
```powershell
cd demo\frontend
npm install
npm run dev
```
Open `http://localhost:5173`.
