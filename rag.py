"""Local RAG index over personal documents for the digital twin.

Documents live in the ``knowledge/`` folder as ``.md``/``.txt`` files. Running
this module (``uv run rag.py``) chunks and embeds them into a local index made
of two files: ``data/rag_index.npy`` (embeddings) and ``data/rag_index.json``
(chunk text + source). No database is used.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv(override=True)

KNOWLEDGE_DIR = Path(os.getenv("TWIN_KNOWLEDGE_DIR", "knowledge"))
INDEX_DIR = Path(os.getenv("TWIN_INDEX_DIR", "data"))
EMBEDDINGS_PATH = INDEX_DIR / "rag_index.npy"
METADATA_PATH = INDEX_DIR / "rag_index.json"

EMBEDDING_MODEL = "text-embedding-3-small"
# Documents are split at "## " headings. A section longer than CHUNK_SIZE
# words is split further at paragraph and bullet boundaries, and every piece
# keeps its heading. Keep this above the longest section: in the eval, splitting
# a section let its pieces fill the top results and push other jobs out.
CHUNK_SIZE = 300
TOP_K = 3

_client: OpenAI | None = None


def _openai() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def _split_blocks(text: str) -> list[str]:
    """Group paragraphs and bullets into pieces of at most CHUNK_SIZE words.

    A block is never cut, so one block longer than CHUNK_SIZE stays whole.
    """
    # A blank line or a bullet starts a new block; any other line continues
    # the current one (a wrapped paragraph or bullet).
    blocks: list[str] = []
    new_block = True
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            new_block = True
            continue
        if new_block or stripped.startswith(("- ", "* ")):
            blocks.append(stripped)
        else:
            blocks[-1] += " " + stripped
        new_block = False
    pieces: list[list[str]] = [[]]
    for block in blocks:
        size = sum(len(b.split()) for b in pieces[-1])
        if pieces[-1] and size + len(block.split()) > CHUNK_SIZE:
            pieces.append([])
        pieces[-1].append(block)
    return ["\n".join(piece) for piece in pieces if piece]


def _sections(text: str) -> list[tuple[str, str]]:
    """Split markdown at "## " headings into (heading, body) pairs.

    Text before the first "## " heading becomes a section with an empty
    heading. The "# " document title is returned separately by _chunk.
    """
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line.startswith("# "):
            continue
        else:
            sections[-1][1].append(line)
    return [(heading, "\n".join(body).strip()) for heading, body in sections]


def _chunk(text: str) -> list[str]:
    """Split a document into one chunk per "## " section.

    Each chunk starts with the document title and its section heading, so a
    fact such as a number keeps the job or project it belongs to.
    """
    title = next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")), "")
    chunks: list[str] = []
    for heading, body in _sections(text):
        if not body:
            continue
        label = " > ".join(part for part in (title, heading) if part)
        for piece in _split_blocks(body) if len(body.split()) > CHUNK_SIZE else [body]:
            chunks.append(f"{label}\n\n{piece}" if label else piece)
    return chunks


def _embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalized embeddings so a dot product equals cosine similarity."""
    response = _openai().embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = np.array([item.embedding for item in response.data], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-8, None)


def _iter_sources() -> list[Path]:
    """Collect every knowledge document that should be indexed."""
    if not KNOWLEDGE_DIR.is_dir():
        return []
    sources = sorted(KNOWLEDGE_DIR.glob("**/*.md")) + sorted(
        KNOWLEDGE_DIR.glob("**/*.txt")
    )
    return [path for path in sources if path.name != "README.md"]


def ingest() -> dict[str, int]:
    """(Re)build the RAG index from all knowledge documents."""
    documents: list[dict[str, str]] = []
    for path in _iter_sources():
        for chunk in _chunk(path.read_text(encoding="utf-8")):
            documents.append({"source": str(path), "content": chunk})

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if documents:
        embeddings = _embed([doc["content"] for doc in documents])
    else:
        embeddings = np.empty((0, 0), dtype=np.float32)

    np.save(EMBEDDINGS_PATH, embeddings)
    METADATA_PATH.write_text(json.dumps(documents, indent=2), encoding="utf-8")
    return {"chunks": len(documents), "sources": len(_iter_sources())}


_index_cache: tuple[np.ndarray, list[dict[str, str]]] | None = None
_index_mtimes: tuple[float, float] | None = None


def _load_index() -> tuple[np.ndarray, list[dict[str, str]]]:
    """Return the embeddings matrix and chunk metadata, cached in memory.

    The files are read from disk only when they change (checked by modification
    time), so rebuilding the index with ``uv run rag.py`` is picked up without
    restarting the app.
    """
    global _index_cache, _index_mtimes
    try:
        mtimes = (EMBEDDINGS_PATH.stat().st_mtime, METADATA_PATH.stat().st_mtime)
    except FileNotFoundError:
        return np.empty((0, 0), dtype=np.float32), []

    if _index_cache is None or mtimes != _index_mtimes:
        embeddings = np.load(EMBEDDINGS_PATH)
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        _index_cache, _index_mtimes = (embeddings, metadata), mtimes
    return _index_cache


def search_profile(query: str, top_k: int = TOP_K) -> list[dict[str, str]]:
    """Return the most relevant document chunks for a query."""
    clean_query = query.strip()
    if not clean_query:
        return []

    embeddings, metadata = _load_index()
    if embeddings.size == 0 or not metadata:
        return []

    query_vector = _embed([clean_query])[0]
    scores = embeddings @ query_vector
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "source": metadata[i]["source"],
            "content": metadata[i]["content"],
            "score": round(float(scores[i]), 4),
        }
        for i in top_indices
    ]


if __name__ == "__main__":
    print(ingest())
