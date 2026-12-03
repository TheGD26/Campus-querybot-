"""Retrieval for the campus bot: load documents, chunk them, index them, search them.

Search is hybrid:
  * BM25 keyword search — always available, great for exact terms ("BCNF", "A*").
  * OpenAI embeddings  — semantic search ("when do I write my finals?" ~ "exam
    schedule"); used when an API key is configured.
The two rankings are merged with reciprocal-rank fusion.

The index lives in ``index/`` as plain files (chunks.json + embeddings.npy). Each
source file is fingerprinted, so re-indexing only processes new or changed files
and only those are sent to the embeddings API.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EMBED_MODEL = "text-embedding-3-small"
SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}
CHUNK_CHARS = 1200  # ~300 tokens
CHUNK_OVERLAP = 200
EMBED_BATCH = 100
RRF_K = 60

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\*|\+)?")
_STOPWORDS = set(
    "a an and are as at be by for from has have how i in is it its of on or that the "
    "this to was were what when where which who why will with do does can my me you "
    "your we our explain define describe".split()
)


def explain_openai_error(exc: Exception) -> str:
    """Turn an OpenAI exception into a short, actionable message (no secrets)."""
    name = type(exc).__name__
    code = getattr(exc, "code", None) or ""
    if name == "AuthenticationError":
        return ("OpenAI rejected the API key. Check OPENAI_API_KEY in "
                ".streamlit/secrets.toml (no extra spaces/quotes) and restart the app.")
    if name == "RateLimitError" and code == "insufficient_quota":
        return ("Your OpenAI account has no credit left (or billing isn't set up). "
                "Add credit at platform.openai.com → Settings → Billing.")
    if name == "RateLimitError":
        return "OpenAI rate limit reached. Wait a minute and try again."
    if name in ("PermissionDeniedError", "NotFoundError"):
        return ("This API key can't use the required model. In platform.openai.com → "
                "API keys, allow the key (or its project) to use gpt-4o-mini and "
                "text-embedding-3-small.")
    if name in ("APIConnectionError", "APITimeoutError"):
        return "Couldn't connect to OpenAI. Check your internet connection."
    return f"OpenAI error ({name}). See the terminal running the app for details."


# --------------------------------------------------------------------------- #
# Loading and chunking
# --------------------------------------------------------------------------- #
def file_fingerprint(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean_text(text: str) -> str:
    # PDF extraction often puts every word on its own line; collapse whitespace.
    return re.sub(r"\s+", " ", text).strip()


def read_pages(path: Path) -> list[tuple[int | None, str]]:
    """Return [(page_number, text)] for a document. Page is None for text files."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(i + 1, clean_text(page.extract_text() or "")) for i, page in enumerate(reader.pages)]
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".md":
        # One section per heading so each topic is retrieved on its own.
        sections = re.split(r"\n(?=#{1,6} )", raw)
        return [(None, clean_text(s)) for s in sections if clean_text(s)]
    return [(None, clean_text(raw))]


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split into ~size-char chunks on word boundaries, overlapping by ~overlap chars."""
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            end = space if space != -1 else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        next_start = end - overlap
        space = text.find(" ", next_start)
        start = space + 1 if 0 <= space < end else end
    return [c for c in chunks if c]


def display_name(path: Path) -> str:
    """Strip upload prefixes like '15bffa16-' and tidy up for citations."""
    name = re.sub(r"^[0-9a-f]{8}-", "", path.name)
    return name


def chunk_file(path: Path, fingerprint: str) -> list[dict]:
    chunks = []
    for section, (page, text) in enumerate(read_pages(path)):
        for i, piece in enumerate(split_text(text)):
            if len(piece) < 40:  # skip near-empty fragments (page numbers, headers)
                continue
            chunks.append(
                {
                    "id": f"{fingerprint[:12]}-{section}-{i}",
                    "file": path.name,
                    "source": display_name(path),
                    "page": page,
                    "fingerprint": fingerprint,
                    "text": piece,
                    "embedded": False,
                }
            )
    return chunks


# --------------------------------------------------------------------------- #
# Keyword search (BM25)
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        terms = set(tokenize(query))
        out = np.zeros(len(self.tfs), dtype=np.float32)
        if not terms or not self.avg_len:
            return out
        for i, (tf, length) in enumerate(zip(self.tfs, self.lens)):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            for term in terms:
                f = tf.get(term)
                if f:
                    s += self.idf[term] * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    embedded_chunks: int = 0
    embedded_tokens_est: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.removed or self.embedded_chunks)


class DocumentIndex:
    def __init__(self, data_dir: Path, index_dir: Path):
        self.data_dir = Path(data_dir)
        self.index_dir = Path(index_dir)
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None  # rows aligned with self.chunks
        self._bm25: BM25 | None = None
        self.load()

    # ---- persistence ------------------------------------------------------ #
    @property
    def _chunks_path(self) -> Path:
        return self.index_dir / "chunks.json"

    @property
    def _emb_path(self) -> Path:
        return self.index_dir / "embeddings.npy"

    def load(self) -> None:
        if self._chunks_path.exists():
            self.chunks = json.loads(self._chunks_path.read_text(encoding="utf-8"))
            if self._emb_path.exists():
                emb = np.load(self._emb_path)
                self.embeddings = emb if len(emb) == len(self.chunks) else None
            if self.embeddings is None:
                for c in self.chunks:
                    c["embedded"] = False
        self._bm25 = None

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._chunks_path.write_text(json.dumps(self.chunks), encoding="utf-8")
        if self.embeddings is not None:
            np.save(self._emb_path, self.embeddings)
        elif self._emb_path.exists():
            self._emb_path.unlink()

    # ---- building --------------------------------------------------------- #
    def source_files(self) -> list[Path]:
        if not self.data_dir.exists():
            return []
        return sorted(
            p for p in self.data_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")
        )

    def sync(self, client=None, progress=None) -> SyncReport:
        """Bring the index in line with data_dir. Embeds only chunks that lack embeddings."""
        report = SyncReport()
        files = {p.name: p for p in self.source_files()}
        known = {c["file"]: c["fingerprint"] for c in self.chunks}

        current = {}
        for name, path in files.items():
            try:
                current[name] = file_fingerprint(path)
            except OSError as exc:
                report.errors.append(f"{name}: {exc}")

        stale = {name for name, fp in known.items() if current.get(name) != fp}
        keep = [i for i, c in enumerate(self.chunks) if c["file"] not in stale]
        report.removed = sorted(stale - set(current))
        self.chunks = [self.chunks[i] for i in keep]
        if self.embeddings is not None:
            self.embeddings = self.embeddings[keep]

        new_files = [name for name in current if name not in known or name in stale]
        for n, name in enumerate(sorted(new_files), 1):
            if progress:
                progress(f"Reading {display_name(files[name])} ({n}/{len(new_files)})")
            try:
                new_chunks = chunk_file(files[name], current[name])
            except Exception as exc:  # corrupt / encrypted PDF etc.
                report.errors.append(f"{display_name(files[name])}: {exc}")
                continue
            if not new_chunks:
                report.errors.append(
                    f"{display_name(files[name])}: no text found (scanned PDF? it needs OCR first)"
                )
                continue
            self.chunks.extend(new_chunks)
            if self.embeddings is not None:
                pad = np.zeros((len(new_chunks), self.embeddings.shape[1]), dtype=np.float32)
                self.embeddings = np.vstack([self.embeddings, pad])
            report.added.append(display_name(files[name]))

        if client is not None:
            self._embed_missing(client, report, progress)

        self._bm25 = None
        if report.changed or report.errors:
            self.save()
        return report

    def _embed_missing(self, client, report: SyncReport, progress=None) -> None:
        todo = [i for i, c in enumerate(self.chunks) if not c.get("embedded")]
        for start in range(0, len(todo), EMBED_BATCH):
            batch = todo[start:start + EMBED_BATCH]
            if progress:
                progress(f"Embedding chunks {start + 1}–{start + len(batch)} of {len(todo)}")
            texts = [self.chunks[i]["text"] for i in batch]
            try:
                resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
            except Exception as exc:
                print(f"[campus-bot] embedding error: {exc!r}")
                report.errors.append(
                    f"Semantic search is off (keyword search still works): {explain_openai_error(exc)}"
                )
                return
            vectors = np.array([d.embedding for d in resp.data], dtype=np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
            if self.embeddings is None:
                self.embeddings = np.zeros((len(self.chunks), vectors.shape[1]), dtype=np.float32)
            self.embeddings[batch] = vectors
            for i in batch:
                self.chunks[i]["embedded"] = True
            report.embedded_chunks += len(batch)
            report.embedded_tokens_est += sum(len(t) for t in texts) // 4
            self.save()  # checkpoint so an interrupted run does not pay twice

    # ---- searching -------------------------------------------------------- #
    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([f"{c['source']} {c['text']}" for c in self.chunks])
        return self._bm25

    @property
    def has_embeddings(self) -> bool:
        return self.embeddings is not None and any(c.get("embedded") for c in self.chunks)

    def search(self, query: str, k: int = 5, client=None) -> list[dict]:
        """Return the top-k chunks (dicts with an added 'score') for the query."""
        if not self.chunks or not query.strip():
            return []

        rankings = []
        keyword_ranking = []
        keyword = self.bm25.scores(query)
        if keyword.max() > 0:
            order = np.argsort(-keyword)
            keyword_ranking = [int(i) for i in order[: k * 4] if keyword[i] > 0]
            rankings.append(keyword_ranking)

        if client is not None and self.has_embeddings:
            try:
                resp = client.embeddings.create(model=EMBED_MODEL, input=[query])
                q = np.array(resp.data[0].embedding, dtype=np.float32)
                q /= np.linalg.norm(q) + 1e-12
                sims = self.embeddings @ q
                mask = np.array([c.get("embedded", False) for c in self.chunks])
                sims[~mask] = -1
                rankings.append([int(i) for i in np.argsort(-sims)[: k * 4]])
                # Chunks not embedded yet (e.g. embedding failed) can't appear in the
                # semantic ranking; let their keyword rank stand in for it so they
                # are not buried.
                rankings.append([i for i in keyword_ranking if not self.chunks[i].get("embedded")])
            except Exception as exc:
                print(f"[campus-bot] query embedding failed, keyword search only: {exc!r}")

        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [
            {**self.chunks[i], "score": fused[i], "keyword_score": float(keyword[i])}
            for i in best
        ]

    # ---- stats ------------------------------------------------------------ #
    def stats(self) -> dict:
        sources = Counter(c["source"] for c in self.chunks)
        pages = {(c["source"], c["page"]) for c in self.chunks}
        return {
            "documents": len(sources),
            "pages": len(pages),
            "chunks": len(self.chunks),
            "embedded": sum(1 for c in self.chunks if c.get("embedded")),
            "by_source": dict(sorted(sources.items())),
        }
