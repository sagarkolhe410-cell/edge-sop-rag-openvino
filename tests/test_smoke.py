import json
from pathlib import Path
import numpy as np
from rag_engine import EdgeRagEngine

ROOT = Path(__file__).resolve().parent.parent


def test_index_files_exist():
    assert (ROOT / "index" / "chunks.json").exists()
    assert (ROOT / "index" / "vectors.npy").exists()


def test_vector_shape_matches_chunks():
    chunks = json.loads((ROOT / "index" / "chunks.json").read_text(encoding="utf-8"))
    vectors = np.load(ROOT / "index" / "vectors.npy")
    assert len(chunks) > 0
    assert vectors.ndim == 2
    assert vectors.shape[0] == len(chunks)


def test_rag_engine_ask_returns_citations_and_latency():
    engine = EdgeRagEngine(top_k=2)
    out = engine.ask("What should I check before restarting the pump?", max_new_tokens=128)
    assert isinstance(out["answer"], str) and len(out["answer"]) > 0
    assert len(out["sources"]) > 0
    assert "doc" in out["sources"][0] and "page" in out["sources"][0]
    assert out["latency_ms"]["total"] >= 0
