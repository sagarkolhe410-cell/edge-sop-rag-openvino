# Offline SOP & Manual Assistant (Edge RAG with OpenVINO)

A **100% offline Retrieval-Augmented Generation (RAG) assistant** built to answer questions from internal SOPs and technical manuals (`.pdf` and `.txt`) locally on CPU — **zero cloud APIs, zero external data sharing, and Windows Smart App Control (SAC) friendly.**

---

## Preview

![Offline SOP & Manual Assistant UI](screenshots/ui-demo.png)

> *Add your local `127.0.0.1:7860` screenshot as `screenshots/ui-demo.png` showing the Manuals panel, chat history, source citations, and latency pills.*

---

## Problem It Solves

In factories, workshops, and enterprise teams, searching through long technical manuals or SOPs takes time—and uploading confidential documents to cloud LLMs isn't always allowed or possible due to privacy and connectivity limits. This project runs the entire document-search and answer-generation pipeline locally on a standard laptop CPU.

---

## Features

- **100% Offline Local Pipeline:** Runs embedding, vector retrieval, and LLM generation completely on your machine.
- **ChatGPT/Gemini-Style Chat UI:** Persistent in-session conversation feed where previous questions and answers remain visible.
- **Grounded Citations:** Displays exact source file name, page number, and cosine similarity score for every answer.
- **Live Latency Metrics:** Tracks Retrieval, Generation, and Total response time (in ms) per query.
- **Built-in Document Manager:** Drag-and-drop or browse to upload `.pdf`/`.txt` manuals, delete old files, and auto re-index without restarting the server.
- **Zero Heavy Dependencies:** Uses Python's built-in `http.server`, `numpy`, and `pypdf` alongside OpenVINO GenAI (avoids `torch`/`gradio` DLL issues).

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3 |
| **Inference Runtime** | OpenVINO GenAI (CPU) |
| **LLM (Generation)** | `OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov` |
| **Embeddings (Retrieval)** | `OpenVINO/bge-base-en-v1.5-int8-ov` |
| **Backend & UI** | Python `http.server` + Vanilla HTML/CSS/JS |
| **PDF Parsing & Math** | `pypdf`, `numpy` |

---
## Setup & Constraints
- **OS / Hardware:** Windows, AMD Ryzen 5 7535HS, 15 GB RAM, Python 3.15, `.venv`
- **Smart App Control (SAC):** Kept enabled. `torch` (blocked by SAC `WinError 4551`) and `gradio` (blocked by `meteorjson` DLL) are not used; UI runs on Python's built-in `http.server`.
- **Models (local):**
  - LLM: `models/qwen` (`OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov`)
  - Embeddings: `models/bge` (`OpenVINO/bge-base-en-v1.5-int8-ov`)

---

## Project Structure

```text
edge-sop-rag-openvino/
├── app.py              # Local HTTP server, API routes, and chat web UI
├── ingest.py           # Reads PDF/TXT manuals, chunks text, builds vector index
├── rag_engine.py       # Semantic retrieval + OpenVINO GenAI answer generation
├── sample_docs/        # Sample SOPs/manuals (keep private/real SOPs out of Git!)
├── screenshots/        # UI screenshots for README
├── models/             # Local OpenVINO models (ignored in Git)
├── index/              # Generated chunks.json & vectors.npy (ignored in Git)
└── README.md

---
## Run
```powershell
.venv\Scripts\Activate.ps1
python ingest.py
python rag_engine.py
python app.py
python benchmark.py