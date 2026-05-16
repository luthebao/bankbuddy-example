"""FAISS-backed retriever over the markdown policies in `data/policies/`.

We build the index once per process (memoized). For a real bank you'd
persist this to disk and rebuild on a schedule — but for a learning project
in-memory is fine and starts cold in <2 seconds.

We use a simple bag-of-words embedding fallback so the project runs even
without an OpenAI/Anthropic embedding endpoint configured.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool
from langchain_text_splitters import MarkdownHeaderTextSplitter

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


# ── Embeddings ────────────────────────────────────────────────────────────────

class _HashingEmbeddings(Embeddings):
    """Deterministic hash-based embeddings.

    Not as good as real embeddings, but lets the demo run with zero external
    embedding calls — useful when you have no embedding API key, when running
    in CI, or when you want each query to cost $0. Swap for OpenAIEmbeddings
    or VoyageAI for production-quality retrieval.
    """

    DIM = 256

    def _embed_one(self, text: str) -> list[float]:
        import hashlib

        vec = [0.0] * self.DIM
        for token in text.lower().split():
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self.DIM] += 1.0
        # L2 normalize so cosine sim ~ dot product
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def _embeddings() -> Embeddings:
    """Use real embeddings when an API key is configured, else fall back."""
    if os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(model="text-embedding-3-small")
        except Exception:
            pass
    return _HashingEmbeddings()


# ── Index build ───────────────────────────────────────────────────────────────

def _load_policy_docs() -> list[Document]:
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2")]
    )
    docs: list[Document] = []
    for md in sorted(POLICIES_DIR.glob("*.md")):
        raw = md.read_text(encoding="utf-8")
        for chunk in splitter.split_text(raw):
            chunk.metadata["source"] = md.name
            docs.append(chunk)
    return docs


@lru_cache(maxsize=1)
def _vectorstore() -> FAISS:
    docs = _load_policy_docs()
    return FAISS.from_documents(docs, _embeddings())


# ── Public tool the Compliance agent will call ───────────────────────────────

@tool
def search_bank_policy(query: str, k: int = 4) -> list[dict]:
    """Search the bank's internal policy and procedure documents.

    Use this for questions about loan eligibility, fraud handling, AML/KYC,
    account limits, or anything procedural the bank publishes internally.

    Args:
        query: The natural-language question or keyword phrase.
        k: How many policy excerpts to return.
    """
    hits = _vectorstore().similarity_search(query, k=k)
    return [
        {
            "source": d.metadata.get("source", "unknown"),
            "section": d.metadata.get("h2") or d.metadata.get("h1", ""),
            "content": d.page_content,
        }
        for d in hits
    ]


COMPLIANCE_TOOLS = [search_bank_policy]
