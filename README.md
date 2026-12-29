# Offline SOP & Manual Assistant (Edge RAG)

Offline RAG assistant built with **OpenVINO GenAI** for English PDF and `.txt` manuals. Answers include document name, page number, and latency (`retrieval`, `generation`, `total` in ms).

## Setup & Constraints
- **OS / Hardware:** Windows, AMD Ryzen 5 7535HS, 15 GB RAM, Python 3.15, `.venv`
- **Smart App Control (SAC):** Kept enabled. `torch` (blocked by SAC `WinError 4551`) and `gradio` (blocked by `meteorjson` DLL) are not used; UI runs on Python's built-in `http.server`.
- **Models (local):**
  - LLM: `models/qwen` (`OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov`)
  - Embeddings: `models/bge` (`OpenVINO/bge-base-en-v1.5-int8-ov`)

## Project Structure
- `ingest.py` — Reads `.pdf`/`.txt` from `sample_docs/`, chunks (120 words, 30 overlap), embeds with `TextEmbeddingPipeline` (CLS + normalize), writes `index/chunks.json` and `index/vectors.npy`.
- `rag_engine.py` — Retrieval + grounded generation + citations + latency.
- `app.py` — Local web UI on `http://127.0.0.1:7860`.
- `tests/test_smoke.py` — Index, shape, citation, and latency smoke tests.
- `benchmark.py` — Latency benchmark across sample SOP queries.

## Run
```powershell
.venv\Scripts\Activate.ps1
python ingest.py
python rag_engine.py
python app.py
python benchmark.py
