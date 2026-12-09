"""RAG engine: load -> chunk -> embed -> index (FAISS) -> retrieve -> generate.

Embedding backends
  * "tfidf"                : scikit-learn TF-IDF. Runs fully offline, no downloads.
  * "sentence-transformers": dense semantic embeddings (better quality, needs model download).

Generation backends
  * Anthropic Claude (if ANTHROPIC_API_KEY is set)
  * Extractive fallback (returns the best matching passages) so the project always runs.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

KB_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge_base"
MODEL_NAME = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")


@dataclass
class Chunk:
    text: str
    source: str
    section: str


# --------------------------------------------------------------------------- loading + chunking
def load_and_chunk(kb_dir: Path = KB_DIR, max_chars: int = 700) -> list[Chunk]:
    """Split each markdown file by '## ' headings, then by size if a section is long."""
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title = raw.splitlines()[0].lstrip("# ").strip()
        for block in re.split(r"\n(?=## )", raw):
            block = block.strip()
            if not block or block.startswith("# ") and "\n" not in block:
                continue
            heading = block.splitlines()[0].lstrip("# ").strip()
            body = block
            for i in range(0, len(body), max_chars):
                piece = body[i:i + max_chars].strip()
                if len(piece) > 40:
                    # prepend the doc title so each chunk is self-describing
                    chunks.append(Chunk(f"{title} - {piece}", path.name, heading))
    return chunks


# --------------------------------------------------------------------------- embedders
class TfidfEmbedder:
    """Sparse TF-IDF turned into dense, L2-normalised vectors (fine for small knowledge bases)."""
    name = "tfidf"

    def __init__(self):
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
                                   token_pattern=r"(?u)\b\w+\b")

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self._norm(self.vec.fit_transform(texts).toarray())

    def transform(self, texts: list[str]) -> np.ndarray:
        return self._norm(self.vec.transform(texts).toarray())

    @staticmethod
    def _norm(a: np.ndarray) -> np.ndarray:
        a = a.astype("float32")
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(model)

    def fit_transform(self, texts):
        return self.transform(texts)

    def transform(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).astype("float32")


# --------------------------------------------------------------------------- RAG pipeline
class RAGEngine:
    def __init__(self, embedder: str = "tfidf", kb_dir: Path = KB_DIR):
        self.chunks = load_and_chunk(kb_dir)
        self.embedder = TfidfEmbedder() if embedder == "tfidf" else SentenceTransformerEmbedder()
        vectors = self.embedder.fit_transform([c.text for c in self.chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # inner product == cosine (vectors normalised)
        self.index.add(vectors)

    def retrieve(self, query: str, k: int = 3, min_score: float = 0.05) -> list[dict]:
        q = self.embedder.transform([query])
        scores, ids = self.index.search(q, k)
        out = []
        for s, i in zip(scores[0], ids[0]):
            if i >= 0 and s >= min_score:
                c = self.chunks[i]
                out.append({"score": float(s), "source": c.source, "section": c.section, "text": c.text})
        return out

    # ---- generation
    def answer(self, question: str, k: int = 3) -> dict:
        hits = self.retrieve(question, k)
        if not hits:
            return {"answer": "I could not find this in the knowledge base.", "sources": [], "mode": "none"}
        context = "\n\n".join(f"[{i+1}] ({h['source']}) {h['text']}" for i, h in enumerate(hits))
        if os.getenv("ANTHROPIC_API_KEY"):
            return {"answer": self._llm_answer(question, context), "sources": hits, "mode": "llm"}
        best = hits[0]
        return {
            "answer": f"(extractive mode, no LLM key set) Most relevant passage from {best['source']}:\n{best['text']}",
            "sources": hits, "mode": "extractive",
        }

    @staticmethod
    def _llm_answer(question: str, context: str) -> str:
        import anthropic
        client = anthropic.Anthropic()
        system = ("You are a service-desk assistant. Answer ONLY using the numbered context passages. "
                  "Cite passages like [1]. If the answer is not in the context, say you do not know.")
        msg = client.messages.create(
            model=MODEL_NAME, max_tokens=600, system=system,
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        )
        return msg.content[0].text
