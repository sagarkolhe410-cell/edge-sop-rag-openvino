import json
from pathlib import Path
import numpy as np
import openvino_genai as ov_genai
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_ROOT / "sample_docs"
INDEX_DIR = PROJECT_ROOT / "index"
EMBED_MODEL_DIR = PROJECT_ROOT / "models" / "bge"

CHUNK_WORDS = 120
OVERLAP_WORDS = 30


def load_pages(file_path: Path) -> list[tuple[int, str]]:
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        return [(1, text)] if text else []
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages
    return []


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        part = words[start : start + size]
        if not part:
            break
        chunks.append(" ".join(part))
        if start + size >= len(words):
            break
    return chunks


def build_embedding_pipeline() -> ov_genai.TextEmbeddingPipeline:
    config = ov_genai.TextEmbeddingPipeline.Config()
    config.pooling_type = ov_genai.TextEmbeddingPipeline.PoolingType.CLS
    config.normalize = True
    return ov_genai.TextEmbeddingPipeline(str(EMBED_MODEL_DIR), "CPU", config)


def main() -> None:
    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"Docs folder not found: {DOCS_DIR}")

    files = sorted(
        p for p in DOCS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt"}
    )
    if not files:
        raise FileNotFoundError(f"No .pdf or .txt files found in: {DOCS_DIR}")

    records = []
    for file_path in files:
        for page_num, page_text in load_pages(file_path):
            for chunk in chunk_words(page_text):
                records.append(
                    {
                        "doc": file_path.name,
                        "page": page_num,
                        "text": chunk,
                    }
                )

    if not records:
        raise RuntimeError("No text chunks generated from input documents.")

    pipe = build_embedding_pipeline()
    texts = [r["text"] for r in records]
    embeddings = pipe.embed_documents(texts)
    vectors = np.asarray(embeddings, dtype=np.float32)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.save(INDEX_DIR / "vectors.npy", vectors)

    print(f"Files processed: {len(files)}")
    print(f"Chunks saved: {len(records)} -> {INDEX_DIR / 'chunks.json'}")
    print(f"Vectors shape: {vectors.shape}, dtype: {vectors.dtype} -> {INDEX_DIR / 'vectors.npy'}")


if __name__ == "__main__":
    main()
