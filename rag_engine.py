import json
from pathlib import Path
import time
import numpy as np
import openvino_genai as ov_genai

PROJECT_ROOT = Path(__file__).resolve().parent
INDEX_DIR = PROJECT_ROOT / "index"
EMBED_MODEL_DIR = PROJECT_ROOT / "models" / "bge"
LLM_MODEL_DIR = PROJECT_ROOT / "models" / "qwen"

SYSTEM_PROMPT = (
    "You are an offline SOP and technical manual assistant. "
    "Answer ONLY using the provided context excerpts. "
    "If the context does not contain the answer, say you do not know based on the provided manuals. "
    "Cite the document name and page number inline where helpful, and keep the answer clear and concise."
)


class EdgeRagEngine:
    def __init__(self, top_k: int = 3) -> None:
        self.top_k = top_k
        self.chunks_path = INDEX_DIR / "chunks.json"
        self.vectors_path = INDEX_DIR / "vectors.npy"

        if not self.chunks_path.exists() or not self.vectors_path.exists():
            raise FileNotFoundError("Index files not found. Run ingest.py first.")

        self.chunks: list[dict] = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        vectors = np.load(self.vectors_path).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
        self.vectors = vectors / norms

        embed_config = ov_genai.TextEmbeddingPipeline.Config()
        embed_config.pooling_type = ov_genai.TextEmbeddingPipeline.PoolingType.CLS
        embed_config.normalize = True
        self.embed_pipe = ov_genai.TextEmbeddingPipeline(str(EMBED_MODEL_DIR), "CPU", embed_config)

        self.llm_pipe = ov_genai.LLMPipeline(str(LLM_MODEL_DIR), "CPU")

    def retrieve(self, query: str) -> list[dict]:
        q_emb = np.asarray(self.embed_pipe.embed_query(query), dtype=np.float32).reshape(-1)
        q_norm = np.linalg.norm(q_emb) + 1e-12
        q_emb = q_emb / q_norm

        scores = self.vectors @ q_emb
        k = min(self.top_k, len(self.chunks))
        top_idx = np.argsort(-scores)[:k]

        results = []
        for idx in top_idx:
            item = dict(self.chunks[int(idx)])
            item["score"] = float(scores[int(idx)])
            results.append(item)
        return results

    def ask(self, question: str, max_new_tokens: int = 256) -> dict:
        t0 = time.perf_counter()
        retrieved = self.retrieve(question)
        t_ret = time.perf_counter()

        context_blocks = [
            f"[Doc: {c['doc']} | Page: {c['page']}]\n{c['text']}" for c in retrieved
        ]
        context_text = "\n\n".join(context_blocks)

        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\nContext:\n{context_text}\n\nQuestion: {question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        config = ov_genai.GenerationConfig()
        config.max_new_tokens = max_new_tokens
        config.do_sample = False

        answer = self.llm_pipe.generate(prompt, config).strip()
        t_end = time.perf_counter()

        sources = [
            {"doc": c["doc"], "page": c["page"], "score": round(c["score"], 4)}
            for c in retrieved
        ]

        return {
            "answer": answer,
            "sources": sources,
            "latency_ms": {
                "retrieval": round((t_ret - t0) * 1000, 1),
                "generation": round((t_end - t_ret) * 1000, 1),
                "total": round((t_end - t0) * 1000, 1),
            },
        }


if __name__ == "__main__":
    engine = EdgeRagEngine(top_k=2)
    q = "What should I check before restarting the pump after cleaning?"
    out = engine.ask(q)
    print("ANSWER:\n", out["answer"])
    print("\nSOURCES:", out["sources"])
    print("\nLATENCY (ms):", out["latency_ms"])
